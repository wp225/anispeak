#!/bin/bash
# Run one pipeline stage as a Slurm job on a single GPU.
#
# Submit from the repo root, with the project environment already active
# (sbatch passes the current environment to the job):
#
#   mkdir -p logs
#   sbatch --export=ALL,STAGE=claims deployment/slurm/pipeline_stage.sbatch
#   squeue -u $USER                 # job state
#   tail -f logs/pipeline-<jobid>.out
#
# Slurm sets CUDA_VISIBLE_DEVICES to the allocated GPU, so vLLM only sees that one and
# never touches GPUs other users are running on.
# Add --partition / --account lines below if your cluster requires them (check `sinfo`).

#SBATCH --job-name=anispeak-pipeline
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/pipeline-%j.out

set -euo pipefail
STAGE="${STAGE:-claims}"
echo "host=$(hostname)  gpu=${CUDA_VISIBLE_DEVICES:-none}  stage=${STAGE}  python=$(command -v python)"
nvidia-smi || true
python -u pipeline.py --stage "${STAGE}"
