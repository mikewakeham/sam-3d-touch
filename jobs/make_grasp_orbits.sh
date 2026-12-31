#!/bin/bash
#SBATCH --partition=kempner_rtx
#SBATCH --account=kempner_qianqian_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00

set -euo pipefail

# Launch with bash; choose the Slurm name and logs before submitting this script.
# --render is passed internally to distinguish the submitted worker from the launcher.
if [[ "${1:-}" != --render ]]; then
  orbit_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  cd "$orbit_script_dir/.."
  data_root=""
  orbit_args=("$@")
  for ((i=0; i<${#orbit_args[@]}; i++)); do
    case "${orbit_args[i]}" in
      --data-root) data_root="${orbit_args[i+1]:-}" ;;
      --data-root=*) data_root="${orbit_args[i]#*=}" ;;
    esac
  done
  if [[ -z "$data_root" || ! -d "$data_root" ]]; then
    echo "Usage: bash jobs/make_grasp_orbits.sh --data-root EXISTING_DIR [render options]" >&2
    exit 1
  fi
  data_root="$(cd -- "$data_root" && pwd)"
  orbit_job_name="$(basename -- "$(dirname -- "$data_root")")-$(basename -- "$data_root")"
  orbit_job_name="$(printf '%s' "$orbit_job_name" | tr -c 'A-Za-z0-9_.-' '_')"
  mkdir -p logs/orbits
  exec sbatch --job-name="$orbit_job_name" \
    --chdir="$PWD" \
    --output="$PWD/logs/orbits/%x-%j.out" \
    --error="$PWD/logs/orbits/%x-%j.err" \
    "$orbit_script_dir/make_grasp_orbits.sh" --render "$@"
fi
shift

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

/n/holylabs/qianqian_lab/Lab/mwakeham/.conda/envs/sam3d-objects/bin/python -m data_generation.general.make_grasp_orbit \
  --all-samples \
  --max-samples 10 \
  --blender /n/holylabs/qianqian_lab/Lab/mwakeham/blender/blender-4.5.9-linux-x64/blender "$@"
