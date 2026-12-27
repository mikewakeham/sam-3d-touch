#!/bin/bash
#SBATCH --job-name=mano_v1_evaluate
#SBATCH --partition=kempner_h200
#SBATCH --account=kempner_qianqian_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/logs/objaverse_oa_mano_v1/%x-%j.out
#SBATCH --error=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/logs/objaverse_oa_mano_v1/%x-%j.err

set -e
cd /n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

/n/holylabs/qianqian_lab/Lab/mwakeham/.conda/envs/sam3d-objects/bin/torchrun --standalone --nproc_per_node=4 -m evaluation.evaluate \
  --run-dirs \
  outputs/objaverse_oa_mano_v1/mano_v1_pointmap \
  outputs/objaverse_oa_mano_v1/mano_v1_pointmap_contact_joint \
  outputs/objaverse_oa_mano_v1/mano_v1_pointmap_handcontact_joint \
  outputs/objaverse_oa_mano_v1/mano_v1_pointmap_surface \
  --data-root /n/lab_storage/qianqian_lab/Lab/mwakeham/datasets/objaverse_oa/sam3d_32views_grasp_mano \
  --pipeline-config checkpoints/hf/pipeline.yaml \
  --selection-data-config configs/objaverse_oa_mano_v1/data_contact.yaml \
  --output-dir outputs/objaverse_oa_mano_v1/mano_v1_evaluation \
  --max-samples 100 \
  --split val \
  --selection random \
  --selection-seed 29 \
  --seed 29 \
  --workers 4 \
  --inference-steps 25 \
  --stage2-inference-steps 25 "$@"
