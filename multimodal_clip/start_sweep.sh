#!/bin/bash


SWEEP_ID=$1
echo "Sweep ID: $SWEEP_ID"
gpus=(0 1 6 7)

# Start sweep agents in tmux sessions
for gpu in "${gpus[@]}"; do
    session_name="hl-sweep-gpu-${gpu}"
    
    # We construct the command the agent should run
    agent_cmd="source ~/anaconda3/etc/profile.d/conda.sh && conda activate stenosis && \
export PYTHONPATH='/home/nikolac/multimodal-otis' && \
export HF_TOKEN='YOUR_HF_TOKEN_HERE' && \
export CUBLAS_WORKSPACE_CONFIG=:4096:8 && \
CUDA_VISIBLE_DEVICES=${gpu} wandb agent $SWEEP_ID"

    # Start a tmux session detached
    tmux new-session -d -s "$session_name" "bash -c \"$agent_cmd\""
    echo "Launched tmux session: $session_name for GPU $gpu"
done

echo ""
echo "All sweep agents launched! They will pull configuration combinations from the W&B server."
echo "Use 'tmux ls' to view active sessions."
echo "Use 'tmux attach -t hl-sweep-gpu-<GPU_ID>' to view logs for a specific GPU."
echo "You can view the progress of the sweep in your browser using the URL provided above."