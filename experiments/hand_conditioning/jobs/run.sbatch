#!/bin/bash
#SBATCH --job-name=mano_v1_hc
#SBATCH --partition=kempner_h200
#SBATCH --account=kempner_qianqian_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --gres=gpu:4
#SBATCH --time=16:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -e
cd /n/holylabs/qianqian_lab/Lab/mwakeham/visuotactile-objects/sam-3d-touch
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export WANDB_RUN_GROUP=hand_conditioning

# sbatch experiments/hand_conditioning/jobs/run.sbatch joints_pointmap
# sbatch experiments/hand_conditioning/jobs/run.sbatch joints_pointmap_decoupled
# sbatch experiments/hand_conditioning/jobs/run.sbatch joints_pointmap_self
# sbatch experiments/hand_conditioning/jobs/run.sbatch joints_pointmap_self_decoupled
# sbatch experiments/hand_conditioning/jobs/run.sbatch joints_pointmap_self_decoupled_gated
# sbatch experiments/hand_conditioning/jobs/run.sbatch joints_pointmap_self_decoupled_swiglu
# sbatch experiments/hand_conditioning/jobs/run.sbatch joints_pointmap_cross
# sbatch experiments/hand_conditioning/jobs/run.sbatch joints_pointmap_both
# sbatch experiments/hand_conditioning/jobs/run.sbatch joints_vecsetx
# Start from pretrained SAM 3D unless --init-pointmap is requested.
conditioner=${1:?Specify a conditioner}
shift
train_args=()
name_args=()
for arg in "$@"; do
  if [[ "$arg" == --init-pointmap ]]; then
    train_args+=(--init outputs/objaverse_oa_mano_v1/mano_v1_pointmap/last.pt)
  else
    train_args+=("$arg")
  fi
  if [[ "$arg" != --resume ]]; then
    name_args+=("$arg")
  fi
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
  --pipeline-config checkpoints/hf/pipeline.yaml \
  --data-config configs/objaverse_oa_mano_v1/data_contact_hand.yaml \
  --batch-size 4 \
  --workers 8 \
  --val-workers 2 \
  "${train_args[@]}"
