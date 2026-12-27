#!/bin/bash
#SBATCH --job-name=toys4k-grasp-views-mano
#SBATCH --partition=kempner_rtx
#SBATCH --account=kempner_qianqian_lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:4
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/data_generation/general/logs/toys4k-grasp-views-mano-%j.out
#SBATCH --error=/n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/data_generation/general/logs/toys4k-grasp-views-mano-%j.err

set -euo pipefail
cd /n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1

toys4k_assets=/n/netscratch/qianqian_lab/Lab/mwakeham/toys4k/raw/extracted
if [[ -d "$toys4k_assets/toys4k_blend_files" ]]; then
    toys4k_assets="$toys4k_assets/toys4k_blend_files"
fi
GRASP=/n/lab_storage/qianqian_lab/Lab/mwakeham/toys4k_100_grasp_pipeline
DATA=/n/lab_storage/qianqian_lab/Lab/mwakeham/toys4k_100_sam3d_grasp_mano

/n/holylabs/qianqian_lab/Lab/mwakeham/.conda/envs/grasp-generation/bin/python -u data_generation/general/select_grasp_views.py \
    --grasp-dir "$GRASP/grasp_generation_mano" \
    --objects-root "$toys4k_assets" \
    --data-root "$DATA" \
    --num-views 32 \
    --seed 29 \
    --hand mano \
    --workers "$SLURM_CPUS_PER_TASK" \
    "$@"
