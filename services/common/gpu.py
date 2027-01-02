"""Physical GPU configuration and on-demand NVIDIA memory inventory."""
import csv
from datetime import datetime, timezone
import subprocess


def gpu_inventory():
    """Sample all host GPUs; unavailable telemetry is returned as an error."""
    result = {"sampled_at": datetime.now(timezone.utc).isoformat(), "gpus": []}
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=3,
        )
    except FileNotFoundError:
        result["error"] = "nvidia-smi executable not found"
        return result
    except subprocess.TimeoutExpired:
        result["error"] = "nvidia-smi timed out after 3 seconds"
        return result
    except subprocess.CalledProcessError as exc:
        result["error"] = f"nvidia-smi exited with status {exc.returncode}"
        return result
    except (OSError, UnicodeError):
        result["error"] = "unable to read nvidia-smi output"
        return result

    def memory_mib(value):
        try:
            amount = int(value)
            return amount if amount >= 0 else None
        except ValueError:
            return None

    gpus = []
    try:
        for row in csv.reader(completed.stdout.splitlines()):
            if not row:
                continue
            index, uuid, total, used, free = (value.strip() for value in row)
            if not uuid:
                raise ValueError("missing GPU UUID")
            gpus.append({
                "index": int(index), "uuid": uuid,
                "memory": {"total_mib": memory_mib(total), "used_mib": memory_mib(used),
                           "free_mib": memory_mib(free)},
            })
    except (ValueError, csv.Error):
        result["error"] = "invalid nvidia-smi GPU inventory output"
        return result
    result["gpus"] = gpus
    return result
