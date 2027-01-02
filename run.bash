#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ "${CONDA_DEFAULT_ENV:-}" != physical_rsi_gym ]]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate physical_rsi_gym
fi
experiment_file=
method=aspire
services_file=configs/services.yaml
execution=
transfer=false
forwarded=()
while (( $# )); do
    case "$1" in
        --transfer) transfer=true; shift ;;
        --method)
            if (( $# < 2 )); then echo "Missing value for $1" >&2; exit 2; fi
            method=$2; forwarded+=("$1" "$2"); shift 2 ;;
        --method=*) method=${1#*=}; forwarded+=("$1"); shift ;;
        --config|--services-config|--execution)
            if (( $# < 2 )); then echo "Missing value for $1" >&2; exit 2; fi
            case "$1" in
                --config) experiment_file=$2 ;;
                --services-config) services_file=$2 ;;
                --execution) execution=$2 ;;
            esac
            shift 2 ;;
        --config=*) experiment_file=${1#*=}; shift ;;
        --services-config=*) services_file=${1#*=}; shift ;;
        --execution=*) execution=${1#*=}; shift ;;
        --help|-h) forwarded+=("$1"); shift ;;
        *) forwarded+=("$1"); shift ;;
    esac
done
experiment_file=${experiment_file:-configs/$method.yaml}
# Read existing deployment choices only; do not install dependencies or build images here.
settings=$(python - "$experiment_file" "$services_file" "$execution" <<'PY'
import sys
from services.common.config import load_config, experiment_config
experiment, deployment = load_config(sys.argv[1]), load_config(sys.argv[2])
config = experiment_config(experiment, deployment, execution=sys.argv[3] or None)
print(deployment.get("sandbox", {}).get("runner_python", "python")
      if config["sandbox"]["backend"] == "harbor" else "python")
PY
)
mapfile -t settings <<< "$settings"
runner_python=${settings[0]}
if [[ -n "$execution" ]]; then forwarded+=(--execution "$execution"); fi

# Shared services are started and stopped only by services.bash.
if [[ -z "${PHYSICAL_RSI_SERVICE_LOG_DIR:-}" && -d runs/launcher/latest ]]; then
    export PHYSICAL_RSI_SERVICE_LOG_DIR="$PWD/runs/launcher/latest"
fi

if $transfer; then
    exec "$runner_python" -u -c 'import run_transfer; raise SystemExit(run_transfer.main())' \
        --config "$experiment_file" --services-config "$services_file" "${forwarded[@]}"
else
    exec "$runner_python" -u -m main --config "$experiment_file" --services-config "$services_file" "${forwarded[@]}"
fi
