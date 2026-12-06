#!/bin/bash
#SBATCH --job-name=hand_contact_stage1
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_qianqian_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/experiments/hand_contact/logs/%x-%j.out
#SBATCH --error=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/experiments/hand_contact/logs/%x-%j.err

set -e
cd /n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

name=${1:?Specify an output name}
shift
if [ "$#" -eq 0 ]; then echo "Provide run dirs to evaluate" >&2; exit 1; fi
/n/holylabs/qianqian_lab/Lab/mwakeham/.conda/envs/sam3d-objects/bin/torchrun --standalone --nproc_per_node=4 -m evaluation.evaluate \
  --run-dirs "$@" \
  --data-root /n/lab_storage/qianqian_lab/Lab/mwakeham/datasets/objaverse_oa/sam3d_32views_grasp \
  --pipeline-config checkpoints/hf/pipeline.yaml \
  --selection-data-config configs/data_objaverse_oa_32views_grasp_contact_camframe.yaml \
  --output-dir "/n/lab_storage/qianqian_lab/Lab/mwakeham/experiments/hand_contact/$name" \
  --max-samples 0 \
  --views-per-object 16 \
  --stage1-only \
  --split val \
  --selection random \
  --selection-seed 29 \
  --seed 29 \
  --workers 4 \
  --inference-steps 25
