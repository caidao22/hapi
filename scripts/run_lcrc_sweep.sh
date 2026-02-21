#!/bin/bash --login
#PBS -N swin-flood-sweep
#PBS -A generative_hydrology
#PBS -l select=1:ngpus=8
#PBS -j oe
#PBS -o job_logs_sweep/
#PBS -l walltime=4:00:00
#PBS -q backfill

cd $PBS_O_WORKDIR

NUM_GPUS=8
CONFIG="./config/singlestep_5km_24hr_12var_small_newnorm.yaml"

# Resume an existing sweep by setting SWEEP_ID before submitting, e.g.:
#   SWEEP_ID=abc123 qsub scripts/run_lcrc_sweep.sh
# Otherwise a new sweep is created.
if [[ -z "$SWEEP_ID" ]]; then
    SWEEP_ID=$(python train_sweep.py --create_sweep 2>&1 | grep "SWEEP_ID=" | cut -d= -f2)
    echo "Created sweep: $SWEEP_ID"
else
    echo "Resuming sweep: $SWEEP_ID"
fi

# Launch one wandb agent per GPU
for GPU in $(seq 0 $((NUM_GPUS - 1))); do
    echo "Launching agent on GPU $GPU"
    python train_sweep.py --yaml_config $CONFIG --sweep_id $SWEEP_ID --gpu $GPU &
done

wait
echo "All agents finished"
