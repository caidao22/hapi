#!/bin/bash --login
#PBS -N hapi
#PBS -A generative_hydrology
#PBS -l select=2:ngpus=8
# Explicit, though the site default is already scatter:excl. Placement is what
# decides whether the two chunks land on two nodes (16 ranks, ~44 epoch/h) or
# one (8 ranks, ~15 epoch/h) -- the launcher derives nnodes from the nodefile,
# so packing silently halves throughput for the same GPU charge. Pinned here so
# a change to the site default cannot quietly do that.
#PBS -l place=scatter
#PBS -j oe
#PBS -l walltime=4:00:00
#PBS -q backfill
#
# Unified training script. Pass VARIANT via qsub -v:
#
#   qsub -v VARIANT=small scripts/run_lcrc.sh
#   qsub -v VARIANT=small_multistepfinetune scripts/run_lcrc.sh
#   qsub -l select=1:ngpus=8:vnode=gpu5 -v VARIANT=large scripts/run_lcrc.sh
#
# If you override the PBS job name with `qsub -N ...`, keep it <= 16 chars.
# Use the derived JOB_TAG below instead of the raw VARIANT for long names.
#
# Convention:
#   config  = config/conus_5km_24hr_12var_${VARIANT}.yaml
#   log dir = job_logs_${VARIANT}/

make_job_tag() {
    case "$1" in
        small) echo "sf-sm" ;;
        small_v2) echo "sf-sm-v2" ;;
        medium) echo "sf-md" ;;
        large) echo "sf-lg" ;;
        tiny) echo "sf-tn" ;;
        sweep) echo "sf-swp" ;;
        small_forcing) echo "sf-sm-frc" ;;
        small_roleaware) echo "sf-sm-ra" ;;
        small_multistepfinetune) echo "sf-sm-ft" ;;
        small_roleaware_multistepfinetune) echo "sf-sm-raft" ;;
        small_fixedweightloss) echo "sf-sm-fw" ;;
        *)
            local sanitized
            local hash
            sanitized=$(echo "$1" | tr -cs '[:alnum:]' '-' | tr '[:upper:]' '[:lower:]')
            hash=$(printf "%s" "$1" | cksum | awk '{print $1}' | tail -c 5)
            sanitized=${sanitized:0:10}
            sanitized=${sanitized%-}
            echo "${sanitized}-${hash}"
            ;;
    esac
}

if [[ -z "${VARIANT}" ]]; then
    echo "Usage: qsub -v VARIANT=<variant> scripts/run_lcrc.sh"
    echo "  e.g. VARIANT=small, large, tiny, medium, small_multistepfinetune"
    exit 1
fi

cd ${PBS_O_WORKDIR:-.}

CONFIG="config/conus_5km_24hr_12var_${VARIANT}.yaml"
LOG_DIR="job_logs_${VARIANT}"
JOB_TAG=$(make_job_tag "$VARIANT")

if [[ ! -f "$CONFIG" ]]; then
    echo "Error: config file not found: $CONFIG"
    exit 1
fi

mkdir -p "$LOG_DIR"
exec > "${LOG_DIR}/${PBS_JOBID:-local}.log" 2>&1

echo "VARIANT=$VARIANT"
echo "JOB_TAG=$JOB_TAG"
echo "CONFIG=$CONFIG"
echo "LOG_DIR=$LOG_DIR"

if [[ -n "${PBS_NODEFILE}" ]]; then
    MASTER_NODE=$(head -n 1 $PBS_NODEFILE)
    ALL_NODES=$(tr '\n' ' ' < $PBS_NODEFILE)
    echo $ALL_NODES
    echo $MASTER_NODE
else
    MASTER_NODE=$HOSTNAME
    ALL_NODES=$HOSTNAME
fi

export OMP_NUM_THREADS=1
export NUM_TRAINERS=${NUM_TRAINERS:-8} # GPUs per node; override with qsub -v NUM_TRAINERS=1

NNODES=$(wc -w <<< "$ALL_NODES")
if [[ $NNODES == 1 ]]; then
    TORCHRUN_OPT="--standalone"
else
    TORCHRUN_OPT="--rdzv-id=$PBS_JOBID --rdzv-backend=c10d --rdzv-endpoint=$MASTER_NODE"
fi
# Off on any node count: DDPOptimizer's bucket-aligned graph split feeds
# inductor's min-cut partitioner a subgraph it rejects ("Node ... was invalid,
# but is output"). Seen on 1 node x 4 GPUs, so the split is not valid within a
# node either.
export HAPI_OPTIMIZE_DDP=0

CMD="torchrun --nnodes=$NNODES --nproc_per_node=$NUM_TRAINERS $TORCHRUN_OPT ./train.py --yaml_config $CONFIG"
echo $CMD
# Launch on every node, use ssh for remote nodes
for NODE in $ALL_NODES; do
    if [[ "$NODE" == "$MASTER_NODE" ]]; then
	 echo "Launching on local node"
	 eval $CMD &
    else
	 echo "Launching on remote node"
	 # Use the SYSTEM ssh, not the flood conda env's ssh. Conda's ssh reads its
	 # own config (HostbasedAuthentication no) and ships a non-setuid
	 # ssh-keysign, so it cannot do the hostbased auth LCRC uses for
	 # node-to-node. `env -u LD_LIBRARY_PATH` stops the conda libssl from
	 # breaking /usr/bin/ssh (OpenSSL version mismatch). This restores the
	 # pre-2026-06-09 launch path (before `conda install openssh`).
	 env -u LD_LIBRARY_PATH /usr/bin/ssh $NODE "export OMP_NUM_THREADS=1 HAPI_OPTIMIZE_DDP=$HAPI_OPTIMIZE_DDP; echo $PWD; cd $PWD; $CMD" &
    fi
done

wait
