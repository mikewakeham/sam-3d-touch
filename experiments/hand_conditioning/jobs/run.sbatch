#!/bin/bash
#SBATCH --job-name=mano_v1_hc
#SBATCH --partition=kempner_h200
#SBATCH --account=kempner_qianqian_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00
#SBATCH --output=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/experiments/hand_conditioning/logs/%x-%j.out
#SBATCH --error=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/experiments/hand_conditioning/logs/%x-%j.err

set -e
cd /n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export WANDB_RUN_GROUP=hand_conditioning

# sbatch experiments/hand_conditioning/jobs/run.sbatch none
# sbatch experiments/hand_conditioning/jobs/run.sbatch contact
conditioner=${1:?Specify a conditioner: none or contact}
shift

/n/holylabs/qianqian_lab/Lab/mwakeham/.conda/envs/sam3d-objects/bin/torchrun --standalone --nproc_per_node=4 experiments/hand_conditioning/run.py \
  --conditioner "$conditioner" \
  --output-dir "experiments/hand_conditioning/outputs/mano_v1_hc_$conditioner" \
  --init outputs/objaverse_oa_mano_v1/mano_v1_pointmap/last.pt \
  --pipeline-config checkpoints/hf/pipeline.yaml \
  --data-config configs/objaverse_oa_mano_v1/data_contact_hand.yaml \
  --batch-size 4 \
  --workers 8 \
  --val-workers 2 \
  --max-steps 10000 \
  --val-every 500 "$@"
