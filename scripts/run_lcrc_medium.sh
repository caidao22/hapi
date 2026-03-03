#!/bin/bash --login
#PBS -N swin-flood-medium
#PBS -A generative_hydrology
#PBS -l select=1:ngpus=8
#PBS -j oe
#PBS -o job_logs_medium_forcing/
#PBS -l walltime=4:00:00
#PBS -q backfill

cd $PBS_O_WORKDIR

if [[ -n "${PBS_NODEFILE}" ]]; then
    MASTER_NODE=$(head -n 1 $PBS_NODEFILE)
    ALL_NODES=$(tr '\n' ' ' < $PBS_NODEFILE)
    echo $ALL_NODES
    echo $MASTER_NODE
else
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

CMD="torchrun --nnodes=$NNODES --nproc_per_node=$NUM_TRAINERS $TORCHRUN_OPT ./train.py --yaml_config config/singlestep_5km_24hr_12var_medium.yaml"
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
