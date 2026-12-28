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
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -e
cd /n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export WANDB_RUN_GROUP=hand_conditioning

# sbatch experiments/hand_conditioning/jobs/run.sbatch none --no-visual
# sbatch experiments/hand_conditioning/jobs/run.sbatch contact --token-scale 4.7 --learning-rate 3e-4
conditioner=${1:?Specify a conditioner}
shift
# The run's name is the conditioner plus any extra flags: mano_v1_hc_contact_scale4.7_lr3e-4
# Keep legacy visual runs on the pointmap checkpoint. No-visual controls start from SAM 3D.
init=(--init outputs/objaverse_oa_mano_v1/mano_v1_pointmap/last.pt)
name_args=()
for arg in "$@"; do
  case "$arg" in
    --resume) continue ;;
    --no-visual) init=() ;;
  esac
  name_args+=("$arg")
done
flags=$(printf '%s' "${name_args[*]}" | sed 's/ --/_/g; s/^--//; s/ //g')
flags=$(printf '%s' "$flags" | sed 's/learning-rate/lr/; s/token-scale/scale/')
name=mano_v1_hc_$conditioner${flags:+_$flags}
logs=experiments/hand_conditioning/logs/$name-$SLURM_JOB_ID
mkdir -p experiments/hand_conditioning/logs
exec > "$logs.out" 2> "$logs.err"
scontrol update JobId="$SLURM_JOB_ID" JobName="$name"

/n/holylabs/qianqian_lab/Lab/mwakeham/.conda/envs/sam3d-objects/bin/torchrun --standalone --nproc_per_node=4 experiments/hand_conditioning/run.py \
  --conditioner "$conditioner" \
  --output-dir "experiments/hand_conditioning/outputs/$name" \
  "${init[@]}" \
  --pipeline-config checkpoints/hf/pipeline.yaml \
  --data-config configs/objaverse_oa_mano_v1/data_contact_hand.yaml \
  --batch-size 4 \
  --workers 8 \
  --val-workers 2 \
  --max-steps 10000 \
  --val-every 1000 "$@"
