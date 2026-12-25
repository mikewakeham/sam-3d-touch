#!/bin/bash
#SBATCH --job-name=oa-grasp-views-mano
#SBATCH --partition=kempner_rtx
#SBATCH --account=kempner_qianqian_lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:4
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/data_generation/general/logs/oa-grasp-views-mano-%j.out
#SBATCH --error=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/data_generation/general/logs/oa-grasp-views-mano-%j.err

set -euo pipefail
cd /n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1

OA=/n/lab_storage/qianqian_lab/Lab/mwakeham/datasets/objaverse_oa

/n/holylabs/qianqian_lab/Lab/mwakeham/.conda/envs/grasp-generation/bin/python -u data_generation/general/select_grasp_views.py \
    --grasp-dir "$OA/grasp_pipeline/grasp_generation_mano" \
    --objects-root "$OA/meshes" \
    --data-root "$OA/sam3d_32views_grasp_mano" \
    --num-views 32 \
    --seed 29 \
    --workers "$SLURM_CPUS_PER_TASK" \
    --hand mano \
    "$@"
