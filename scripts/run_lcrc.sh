#!/bin/bash --login
#PBS -N swin-flood
#PBS -A generative_hydrology
#PBS -l select=1:ngpus=8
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
#   config  = config/singlestep_5km_24hr_12var_${VARIANT}.yaml
#   log dir = job_logs_${VARIANT}/

make_job_tag() {
    case "$1" in
        small) echo "sf-sm" ;;
        medium) echo "sf-md" ;;
        large) echo "sf-lg" ;;
        tiny) echo "sf-tn" ;;
        sweep) echo "sf-swp" ;;
        small_forcing) echo "sf-sm-frc" ;;
        small_delayedmerge) echo "sf-sm-dm" ;;
        small_multistepfinetune) echo "sf-sm-ft" ;;
        small_delayedmerge_multistepfinetune) echo "sf-sm-dmft" ;;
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

CONFIG="config/singlestep_5km_24hr_12var_${VARIANT}.yaml"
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
export NUM_TRAINERS=8 #number of GPUs on each node

NNODES=$(wc -w <<< "$ALL_NODES")
if [[ $NNODES == 1 ]]; then
    TORCHRUN_OPT="--standalone"
else
    TORCHRUN_OPT="--rdzv-id=$PBS_JOBID --rdzv-backend=c10d --rdzv-endpoint=$MASTER_NODE"
fi

CMD="torchrun --nnodes=$NNODES --nproc_per_node=$NUM_TRAINERS $TORCHRUN_OPT ./train.py --yaml_config $CONFIG"
echo $CMD
# Launch on every node, use ssh for remote nodes
for NODE in $ALL_NODES; do
    if [[ "$NODE" == "$MASTER_NODE" ]]; then
	 echo "Launching on local node"
	 eval $CMD &
    else
	 echo "Launching on remote node"
	 ssh $NODE "export OMP_NUM_THREADS=1; echo $PWD; cd $PWD; $CMD" &
    fi
done

wait
