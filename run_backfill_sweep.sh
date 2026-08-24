#!/bin/bash

# Auto-resubmit sweep jobs on the backfill queue.
# Usage:
#   bash run_backfill_sweep.sh <SWEEP_ID> &   # resume existing sweep
#   bash run_backfill_sweep.sh &               # create a new sweep

USERNAME="hongzhang"
JOB_SCRIPT="scripts/run_lcrc_sweep_history.sh"
JOB_NAME="hapi-hist"

SWEEP_ID="${1:-}"
if [ -z "$SWEEP_ID" ]; then
    SWEEP_ID=$(python train_sweep_history.py --create_sweep 2>&1 | grep "SWEEP_ID=" | cut -d= -f2)
    echo "$(date): Created new sweep: $SWEEP_ID"
fi

while true; do
    JOB_LINE=$(qstat -w -u "$USERNAME" | grep "$JOB_NAME")

    if [ -z "$JOB_LINE" ]; then
        # No job in queue — submit one
        echo "$(date): Submitting $JOB_SCRIPT (sweep $SWEEP_ID)..."
        SWEEP_ID="$SWEEP_ID" qsub "$JOB_SCRIPT"
    else
        JOB_STATUS=$(echo "$JOB_LINE" | awk '{print $10}')
        if [ "$JOB_STATUS" == "H" ]; then
            # Job is held — cancel and resubmit
            HELD_JOB=$(echo "$JOB_LINE" | awk '{print $1}')
            echo "$(date): Job $HELD_JOB is held. Cancelling and resubmitting..."
            qdel "$HELD_JOB"
            sleep 30
            SWEEP_ID="$SWEEP_ID" qsub "$JOB_SCRIPT"
        fi
    fi

    # Poll every 30s until the job is running (or held/gone)
    while true; do
        sleep 30
        JOB_LINE=$(qstat -w -u "$USERNAME" | grep "$JOB_NAME")
        [ -z "$JOB_LINE" ] && break
        JOB_STATUS=$(echo "$JOB_LINE" | awk '{print $10}')
        [ "$JOB_STATUS" == "R" ] && break
        # If held, break back to outer loop which will cancel and resubmit
        [ "$JOB_STATUS" == "H" ] && break
    done
    # If job is held, skip the long sleep and go straight to resubmit
    if [ "$JOB_STATUS" == "H" ]; then
        continue
    fi
    # Job is running (or already finished) — wait for walltime + buffer
    sleep 14700
done
