#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

services_file=configs/services.yaml
method=aspire
benchmark=libero-pro
while (( $# )); do
    case "$1" in
        --method)
            if (( $# < 2 )); then echo "Missing value for $1" >&2; exit 2; fi
            method=$2; shift 2 ;;
        --method=*) method=${1#*=}; shift ;;
        --benchmark)
            if (( $# < 2 )) || [[ "$2" == --* ]]; then
                benchmark=libero-pro; shift
            else
                benchmark=$2; shift 2
            fi ;;
        --benchmark=*) benchmark=${1#*=}; shift ;;
        --services-config)
            if (( $# < 2 )); then echo "Missing value for $1" >&2; exit 2; fi
            services_file=$2; shift 2 ;;
        --services-config=*) services_file=${1#*=}; shift ;;
        --help|-h)
            echo "Usage: bash services.bash [--method aspire|harnesspai|rpent|esi|embodiedevo|zetta|reweave] [--benchmark libero-pro|robodojo|all] [--services-config configs/services.yaml]"
            echo "Default: aspire. --benchmark selects Robot Server benchmarks and method services (default: libero-pro)."
            echo "Keep this terminal open; Ctrl+C stops the shared services."
            exit ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$method" in
    aspire|harnesspai|rpent|esi|embodiedevo|zetta|reweave) ;;
    *) echo "Unknown method: $method (choose aspire, harnesspai, rpent, esi, embodiedevo, zetta or reweave)" >&2; exit 2 ;;
esac
benchmark=${benchmark:-libero-pro}
case "$benchmark" in
    libero-pro|robodojo|all) ;;
    *) echo "Unknown benchmark: $benchmark (choose libero-pro, robodojo or all)" >&2; exit 2 ;;
esac
if [[ "${CONDA_DEFAULT_ENV:-}" != physical_rsi_gym ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate physical_rsi_gym
fi
settings=$(python - "$services_file" "$method" "$benchmark" <<'PYCONFIG'
from contextlib import ExitStack
from os.path import expanduser
from pathlib import Path
from shutil import which
import socket
import sys
from urllib.parse import urlsplit

from services.common.config import experiment_config, load_config

deployment = load_config(sys.argv[1])
config = experiment_config({}, deployment, execution="local")
method, benchmark = sys.argv[2:4]
cap_services = ("sam3", "graspnet") if benchmark == "robodojo" else ("sam3", "graspnet", "curobo")
names = {"harnesspai": cap_services, "aspire": ("sam3", "graspnet", "curobo"), "rpent": ("sam3",),
         "esi": ("train_server",), "embodiedevo": (), "zetta": ("pi05_libero_rlinf",),
         "reweave": ("sam3",)}[method]
if method not in {"zetta", "reweave"} and benchmark in {"libero-pro", "all"}:
    names += ("pyroki",)
if method in {"rpent", "reweave"}:
    if benchmark in {"libero-pro", "all"}:
        names += ("pi05_libero_rlinf",)
    if benchmark in {"robodojo", "all"}:
        names += ("vpp2" if method == "rpent" else "pi05_robodojo_rlinf",)
asset_fields = {"sam3": "checkpoint", "pyroki": "urdf", "graspnet": "checkpoint_dir",
                "curobo": "robot_config", "pi05_libero_rlinf": "checkpoint",
                "pi05_robodojo_rlinf": "checkpoint", "vpp2": "checkpoint"}
providers = []
# Check every local service port before starting any process.
with ExitStack() as stack:
    def reserve(host, port):
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = stack.enter_context(socket.socket(family))
        sock.bind((host, port))

    for name, port in (("robot", 8500), ("llm", 8400)):
        section = deployment.get(name, {})
        reserve(section.get("host", "127.0.0.1"), section.get("port", port))
    for name in names:
        if name == "train_server":
            port = deployment["train"].get("port", 8300)
            reserve("127.0.0.1", port)
            providers.append((name, port, f"http://127.0.0.1:{port}", "-", "-", "-", "-"))
            continue
        section = deployment["provider"][name]
        url = section["url"].rstrip("/")
        parsed = urlsplit(url)
        schemes = ("socket",) if name in {"vpp2", "pi05_robodojo_rlinf"} else ("http", "https")
        if parsed.scheme not in schemes or not parsed.hostname:
            raise ValueError(f"invalid provider URL for {name}: {url}")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        reserve("0.0.0.0" if name == "pi05_libero_rlinf" else "127.0.0.1", port)

        executable = which(expanduser(section["python"]))
        if not executable:
            raise FileNotFoundError(f"provider.{name}.python is not executable: {section['python']}")
        asset = Path(section[asset_fields[name]]).expanduser().absolute()
        launch_asset, norm_stats = asset, "-"
        required_files = (asset,)
        if name == "graspnet":
            layout = Path("contact_graspnet_pytorch/checkpoints/contact_graspnet")
            if asset.parts[-len(layout.parts):] != layout.parts:
                raise ValueError(f"provider.graspnet.checkpoint_dir must end in {layout}")
            launch_asset = asset.parents[len(layout.parts) - 1]
            required_files = (asset / "config.yaml", asset / "checkpoints/model.pt")
        elif name == "pi05_libero_rlinf":
            norm_stats = asset / "physical-intelligence/libero/norm_stats.json"
            required_files = (asset / "model.safetensors", norm_stats)
        elif name == "vpp2":
            bundle = asset / "checkpoints/joint2b_s100000"
            required_files = (bundle / "action.pt", bundle / "video.pt", bundle / "dataset_stats.json",
                              asset / "policy/src/vpp2/policy.py")
        elif name == "pi05_robodojo_rlinf":
            if not asset.is_dir():
                raise FileNotFoundError(f"missing converted RLinf checkpoint: {asset}")
            required_files = ()
        for path in required_files:
            if not path.is_file():
                raise FileNotFoundError(f"provider.{name} asset is missing: {path}")
        providers.append((name, port, url, section["gpu"], Path(executable).absolute(), launch_asset, norm_stats))
print(config["services"]["robot"].rstrip("/") + "/health")
print(config["services"]["llm"].rstrip("/").removesuffix("/v1") + "/health")
for provider in providers:
    fields = tuple(map(str, provider))
    if any(not field or any(char in field for char in "\t\r\n") for field in fields):
        raise ValueError(f"invalid launcher field for {provider[0]}")
    print("\t".join(fields))
PYCONFIG
)
mapfile -t settings <<< "$settings"

pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true; wait "${pids[@]}" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_service() {
    local name=$1
    shift
    supervise_service "$name" "$@" > "$PHYSICAL_RSI_SERVICE_LOG_DIR/$name.log" 2>&1 &
    pids+=("$!")
}

supervise_service() {
    local name=$1 child= status
    shift
    # Stop both the supervisor and its current service (or restart delay).
    trap 'trap - TERM INT; kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 0' TERM INT
    while true; do
        "$@" &
        child=$!
        if wait "$child"; then status=0; else status=$?; fi
        echo "[supervisor] $(date -Is) $name exited with status $status; restarting in 2s"
        sleep 2 &
        child=$!
        wait "$child" || true
    done
}

service_ready() {
    if [[ "${2:-}" == rpc ]]; then
        curl --noproxy '*' -fs --max-time 2 -H 'Content-Type: application/json' \
            -d '{"method":"healthz","args":[],"kwargs":{}}' "$1" |
            python -c 'import json,sys; r=json.load(sys.stdin); sys.exit(not (r.get("ok") is True and r.get("result", {}).get("status") == "ok"))'
    elif [[ "${2:-}" == socket_rpc ]]; then
        PYTHONPATH="$PWD/physical-rsi/RPent" timeout 5s "$3" - "$1" <<'PYREADY'
import sys
from contextlib import closing
from rpent.utils.rpc import make_rpc_client

with closing(make_rpc_client(sys.argv[1])) as client:
    client.call("healthz", timeout_s=2.0)
PYREADY
    else
        curl --noproxy '*' -fs --max-time 2 -o /dev/null "$1"
    fi
}

wait_ready() {
    local timeout=$1 endpoint=$2 pid
    local deadline=$((SECONDS + timeout))
    shift
    echo "[startup] 等待 $endpoint"
    until service_ready "$@" 2>/dev/null; do
        for pid in "${pids[@]}"; do
            if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
                echo "[startup] ERROR: 服务退出或等待 $endpoint 就绪超时"
                cat "$PHYSICAL_RSI_SERVICE_LOG_DIR/"*.log
                exit 1
            fi
        done
        sleep 1
    done
}

mkdir -p runs/launcher
export PHYSICAL_RSI_SERVICE_LOG_DIR="$(mktemp -d runs/launcher/XXXXXX)"
ln -sfn "$PWD/$PHYSICAL_RSI_SERVICE_LOG_DIR" runs/launcher/latest
echo "[startup] method=$method；服务原始日志: $PHYSICAL_RSI_SERVICE_LOG_DIR"

start_service robot_server python -u -m services.robot_server.main --config "$services_file" --benchmark "$benchmark"
start_service llm_server python -u -m services.llm_server.main --config "$services_file"
for provider in "${settings[@]:2}"; do
    IFS=$'\t' read -r name port url gpu provider_python asset norm_stats <<< "$provider"
    echo "[startup] $name: GPU $gpu, $url"
    variables=(CUDA_DEVICE_ORDER=PCI_BUS_ID "CUDA_VISIBLE_DEVICES=$gpu")
    command=("$provider_python" -u -m "cap_harness.providers.$name.service" --port "$port")
    case "$name" in
    train_server)
        start_service "$name" python -u -m services.train_server.main --config "$services_file"
        continue ;;
    sam3) command+=(--checkpoint "$asset") ;;
    pyroki) command+=(--urdf "$asset") ;;
    graspnet)
        variables+=(PYOPENGL_PLATFORM=egl PYGLET_HEADLESS=true "CAP_HARNESS_VENDOR_ROOT=$asset") ;;
    curobo)
        # WSL's real GPU driver must precede any Linux libcuda stub.
        variables+=("CAP_HARNESS_CUROBO_PANDA_CONFIG=$asset"
                    "LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}") ;;
    pi05_libero_rlinf|pi05_robodojo_rlinf)
        variables+=("PYTHONPATH=$PWD/physical-rsi/RPent${PYTHONPATH:+:$PYTHONPATH}" JAX_PLATFORMS=cpu
                    "LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")
        command=("$provider_python" -u -m services.tooling.pi05 --checkpoint "$asset" --port "$port")
        if [[ "$name" == pi05_libero_rlinf ]]; then
            command+=(--embodiment libero --norm-stats-path "$norm_stats" --host 0.0.0.0)
        else
            command+=(--embodiment robodojo --transport socket)
        fi ;;
    vpp2)
        variables+=("PYTHONPATH=$PWD/physical-rsi/RPent")
        command=("$provider_python" -u -m components.models.vpp2.server
            --model-path "$asset" --host 127.0.0.1 --port "$port" --offload auto) ;;
    esac
    start_service "$name" env "${variables[@]}" "${command[@]}"
done

# Health checks use the same URLs as the method and robot clients.
# Robot Server gives its simulation slots 600 seconds to warm up.
wait_ready 630 "${settings[0]}"
wait_ready 300 "${settings[1]}"
for provider in "${settings[@]:2}"; do
    IFS=$'\t' read -r name port url gpu provider_python asset norm_stats <<< "$provider"
    case "$name" in
        pi05_libero_rlinf) wait_ready 300 "$url/call" rpc ;;
        pi05_robodojo_rlinf|vpp2) wait_ready 900 "$url" socket_rpc "$provider_python" ;;
        train_server) wait_ready 300 "$url/health" ;;
        *) wait_ready 300 "$url/healthz" ;;
    esac
done
for pid in "${pids[@]}"; do
    kill -0 "$pid"
done

echo "[startup] 公共服务已就绪；可在其他终端启动实验。Ctrl+C 停止服务。"
wait "${pids[@]}"
