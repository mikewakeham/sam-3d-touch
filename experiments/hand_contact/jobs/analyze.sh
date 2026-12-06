#!/bin/bash
#SBATCH --job-name=hand_contact_analyze
#SBATCH --partition=kempner_rtx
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
cd /n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch/experiments/hand_contact
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

name=${1:?Specify the evaluate_stage1.sh output name}
shift
python=/n/holylabs/qianqian_lab/Lab/mwakeham/.conda/envs/sam3d-objects/bin/python
data_root=/n/lab_storage/qianqian_lab/Lab/mwakeham/datasets/objaverse_oa/sam3d_32views_grasp
eval_dir=/n/lab_storage/qianqian_lab/Lab/mwakeham/experiments/hand_contact/$name
$python test_experiment.py --data-root "$data_root" --eval-dir "$eval_dir"
$python analyze.py --data-root "$data_root" --eval-dir "$eval_dir" --output-dir "outputs/$name" --workers "$SLURM_CPUS_PER_TASK" "$@"
for results in outputs/"$name"/radius*; do
  $python figures.py --data-root "$data_root" --results "$results"
done
