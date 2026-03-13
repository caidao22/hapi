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
# Convention:
#   config  = config/singlestep_5km_24hr_12var_${VARIANT}.yaml
#   log dir = job_logs_${VARIANT}/

if [[ -z "${VARIANT}" ]]; then
    echo "Usage: qsub -v VARIANT=<variant> scripts/run_lcrc.sh"
    echo "  e.g. VARIANT=small, large, tiny, medium, small_multistepfinetune"
    exit 1
fi

cd ${PBS_O_WORKDIR:-.}

CONFIG="config/singlestep_5km_24hr_12var_${VARIANT}.yaml"
LOG_DIR="job_logs_${VARIANT}"

if [[ ! -f "$CONFIG" ]]; then
    echo "Error: config file not found: $CONFIG"
    exit 1
fi

mkdir -p "$LOG_DIR"
exec > "${LOG_DIR}/${PBS_JOBID:-local}.log" 2>&1

echo "VARIANT=$VARIANT"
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
