"""Optional local OpenPI placement for shared training and simulator GPUs."""
from collections import defaultdict
from contextlib import contextmanager
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import time

from services.common.artifacts import write_json
from services.common.telemetry import utc_now


def _query(fields):
    result = subprocess.check_output(
        ["nvidia-smi", "--query-" + fields, "--format=csv,noheader,nounits"],
        timeout=15, text=True)
    return list(csv.reader(result.splitlines(), skipinitialspace=True))


def headroom(rules, devices, processes):
    """Allow for additional memory at trainer startup and simulator peak."""
    ids = {uuid: int(gpu) for gpu, uuid, free in devices}
    simulated = defaultdict(int)
    training = defaultdict(dict)
    train_cards = set(rules["training_gpus"])
    for uuid, pid, used, executable in processes:
        if uuid not in ids or not used.isdecimal():
            continue
        card = ids[uuid]
        if Path(executable).name == rules["simulator"]:
            simulated[card] += int(used)
        elif card in train_cards:
            training[pid][card] = int(used)
    result = {}
    for gpu, _, free in devices:
        if gpu not in rules["simulator_peak_mib"]:
            continue
        card = int(gpu)
        current = int(free)
        if card in train_cards:
            occupied = max((usage[card] for usage in training.values()
                            if set(usage) == train_cards), default=0)
            reserve = rules["training_peak_mib"]
            # A known gap between training rounds may temporarily lend capacity.
            # Always revert to the full reservation at expiry or trainer start.
            if not occupied and time.time() < rules.get("training_idle_until", 0):
                reserve = rules["idle_reserve_mib"]
            current -= max(0, reserve - occupied)
        spare = current - max(0, rules["simulator_peak_mib"][gpu] - simulated[card])
        result[card] = (current, spare)
    return result


def startup_devices(rules, room, preferred):
    """Keep the simulator growth reserve on devices with a configured floor."""
    floor = rules.get("minimum_spare_mib", {})
    free_floor = rules.get("minimum_free_mib", {})
    eligible = [card for card, (free, spare) in room.items()
                if free >= max(rules["startup_mib"], free_floor.get(str(card), 0)) and
                (str(card) not in floor or spare >= floor[str(card)])]
    if "slot_root" in rules:
        # Physics for code-as-policy jobs can grow by several GiB mid-run.
        # Only consider a training card with low reserve if both simulators
        # are currently serving interactive sessions.
        base = Path(rules["slot_root"])
        for card in set(eligible).intersection(rules["training_gpus"]):
            if room[card][1] >= rules["startup_mib"]:
                continue
            slots = list(base.glob(f"{card}-*/job-*/input/request.json"))
            try:
                if len(slots) != 2 or any("program_path" in json.loads(p.read_bytes()) for p in slots):
                    eligible.remove(card)
            except (FileNotFoundError, json.JSONDecodeError):
                eligible.remove(card)
    return sorted(eligible, key=lambda card: (room[card][1] // 256, room[card][0] // 512, card == preferred),
                  reverse=True)


def current_room(rules):
    return headroom(rules, _query("gpu=index,uuid,memory.free"),
                    _query("compute-apps=gpu_uuid,pid,used_memory,process_name"))


def wait_for_capacity(settings, stack):
    """Claim one free collection slot before submitting a simulator job."""
    path = settings.resolve(strict=True)
    while True:
        rules = json.loads(path.read_bytes())
        delay = rules.get("collection_poll_seconds", 0)
        if delay <= 0:
            return
        # Other collectors may still be resetting a scene, with no VLA memory
        # visible yet. Hold this admission lock only through model startup.
        # Evaluations have their own startup locks and never wait on this one.
        room = current_room(rules)
        for gpu in startup_devices(rules, room, None):
            # A borrowed training slot can disappear during scene reset.
            # Only use it for an already admitted job, never to admit a new one.
            if gpu in rules.get("training_gpus", ()) and room[gpu][1] < rules["startup_mib"]:
                continue
            lock = (path.parent / f"openpi-collect-{gpu}.lock").open("a+b")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # An evaluation may be loading on this GPU before nvidia-smi
                # reflects its allocation. Leave the startup lock to the loader.
                with (path.parent / f"openpi-start-{gpu}.lock").open("a+b") as loading:
                    fcntl.flock(loading, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            stack.callback(lock.close)
            return lock
        time.sleep(delay)


@contextmanager
def reserve_startup(settings, preferred, root):
    """Lock each device during model loading, until its allocation is visible."""
    path = settings.resolve(strict=True)
    rules = json.loads(path.read_bytes())
    deadline = time.monotonic() + rules["wait_seconds"]
    while True:
        room = current_room(rules)
        for gpu in startup_devices(rules, room, preferred):
            with (path.parent / f"openpi-start-{gpu}.lock").open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                write_json(root / "vla-device.json", dict(at=utc_now(), preferred=preferred, gpu=gpu,
                                                          free_and_reserved_mib=room))
                yield gpu
                return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Insufficient OpenPI startup memory on configured devices: {room}")
        time.sleep(3)
