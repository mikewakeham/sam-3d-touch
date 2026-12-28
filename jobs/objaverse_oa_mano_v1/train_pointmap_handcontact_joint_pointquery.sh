#!/bin/bash
#SBATCH --job-name=mano_v1_pointmap_handcontact_joint_pointquery
#SBATCH --partition=kempner_h200
#SBATCH --account=kempner_qianqian_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/logs/objaverse_oa_mano_v1/%x-%j.out
#SBATCH --error=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/logs/objaverse_oa_mano_v1/%x-%j.err

set -e
cd /n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export WANDB_RUN_GROUP=objaverse_oa_mano_v1

/n/holylabs/qianqian_lab/Lab/mwakeham/.conda/envs/sam3d-objects/bin/torchrun --standalone --nproc_per_node=4 train.py \
  --pipeline-config checkpoints/hf/pipeline.yaml \
  --data-config configs/objaverse_oa_mano_v1/data_contact_hand.yaml \
  --output-dir outputs/objaverse_oa_mano_v1/mano_v1_pointmap_handcontact_joint_pointquery \
  --batch-size 4 \
  --workers 8 \
  --val-workers 2 \
  --cross-attention-learning-rate 1e-4 \
  --max-steps 50000 \
  --val-every 2500 \
  --train-scope shape_cross_attention \
  --joint-pointmap \
  --touch-query point "$@"
