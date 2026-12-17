#!/bin/bash --login
#PBS -N hapi-hist
#PBS -A generative_hydrology
#PBS -l select=1:ngpus=8
#PBS -j oe
#PBS -o job_logs_sweep/
#PBS -l walltime=4:00:00
#PBS -q backfill

cd $PBS_O_WORKDIR

NUM_GPUS=8
CONFIG="./config/singlestep_5km_24hr_12var_sweep.yaml"
# The history sweep uses the 1-year set, not the YAML's 3-month inputdir.
INPUTDIR="/lcrc/project/generative_hydrology/hongzh/5km_1yr"
FILE_LABEL="2023-2023"

# Resume an existing sweep by setting SWEEP_ID before submitting, e.g.:
#   SWEEP_ID=abc123 qsub scripts/run_lcrc_sweep_history.sh
# Otherwise a new sweep is created.
if [[ -z "$SWEEP_ID" ]]; then
    SWEEP_ID=$(python train_sweep_history.py --create_sweep 2>&1 | grep "SWEEP_ID=" | cut -d= -f2)
    echo "Created sweep: $SWEEP_ID"
else
    echo "Resuming sweep: $SWEEP_ID"
fi

# Per-node, per-GPU log files (avoids interleaved output)
LOG_DIR="job_logs_sweep/${PBS_JOBID%%.*}"
mkdir -p "$LOG_DIR"

NODES=($(sort -u "$PBS_NODEFILE"))
echo "Nodes: ${NODES[*]}"

launch_agents_on_node() {
    local NODE=$1
    for GPU in $(seq 0 $((NUM_GPUS - 1))); do
        ssh "$NODE" "cd $PBS_O_WORKDIR && \
            while true; do
                echo \"\$(date): Launching agent on $NODE GPU $GPU\"
                python train_sweep_history.py --yaml_config $CONFIG --inputdir $INPUTDIR --file_label $FILE_LABEL --sweep_id $SWEEP_ID --gpu $GPU
                EXIT_CODE=\$?
                if [ \$EXIT_CODE -eq 0 ]; then
                    echo \"\$(date): $NODE GPU $GPU agent finished normally.\"
                    break
                fi
                echo \"\$(date): $NODE GPU $GPU agent exited (\$EXIT_CODE), restarting...\"
                sleep 5
            done" > "$LOG_DIR/${NODE}_gpu${GPU}.log" 2>&1 &
    done
}

for NODE in "${NODES[@]}"; do
    launch_agents_on_node "$NODE"
done

wait
echo "All agents finished"
