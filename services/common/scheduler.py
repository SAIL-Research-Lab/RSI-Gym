"""In-memory job queues and fixed GPU worker limits; callers provide locking."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Dispatch:
    job_id: str
    gpu: int
    workers: int
    start: int = 0
    seeds: tuple[int, ...] | None = None
    slots: tuple[int, ...] = ()
    evaluation_experiment: str | None = None


@dataclass
class QueuedJob:
    benchmark: str
    workers: int
    seeds: tuple[int, ...] | None
    start: int = 0
    evaluation_experiment: str | None = None


class Scheduler:
    """Reserve one simulator per seed for training and evaluation."""

    def __init__(self, benchmarks):
        self._limits = {}
        for name, config in benchmarks.items():
            workers, gpus = config.get("workers", 1), config.get("gpus", [0])
            if type(workers) is not int or workers < 1:
                raise ValueError(f"robot.benchmarks.{name}.workers must be a positive integer")
            if (not isinstance(gpus, list) or not gpus
                    or any(type(gpu) is not int or gpu < 0 for gpu in gpus)):
                raise ValueError(f"robot.benchmarks.{name}.gpus must be a nonempty list of GPU IDs")
            if len(set(gpus)) != len(gpus):
                raise ValueError(f"robot.benchmarks.{name}.gpus must not contain duplicates")
            base, remainder = divmod(workers, len(gpus))
            self._limits[name] = {gpu: base + int(index < remainder) for index, gpu in enumerate(gpus)}
        self.capacity = sum(sum(limits.values()) for limits in self._limits.values())
        if not self.capacity:
            raise ValueError("at least one benchmark worker is required")
        self._pending, self._assigned, self._blocked = {}, {}, {}
        self._slots = {name: {gpu: set() for gpu in limits} for name, limits in self._limits.items()}
        self._next_gpu = dict.fromkeys(self._limits, 0)

    def layout(self):
        """Worker positions to start for each configured benchmark."""
        return {name: dict(limits) for name, limits in self._limits.items()}

    def offline(self, benchmark, gpu, slot):
        self._slots[benchmark][gpu].discard(slot)

    def online(self, benchmark, gpu, slot):
        self._slots[benchmark][gpu].add(slot)
        return self._dispatch()

    def submit(self, job_id, benchmark, *, workers=1, seeds=None, evaluation_experiment=None):
        """Reserve workers for ready batches. A job without seeds is indivisible."""
        if benchmark not in self._limits:
            raise ValueError(f"unknown benchmark: {benchmark}")
        if self.has_work(job_id) or any(batch.job_id == job_id for batch in self._blocked):
            raise ValueError("job is already scheduled")
        self._pending[job_id] = QueuedJob(benchmark, workers, tuple(seeds) if seeds is not None else None,
                                          evaluation_experiment=evaluation_experiment)
        return self._dispatch()

    def cancel(self, job_id):
        """Remove a waiting job; assigned jobs keep their workers until release."""
        return self._pending.pop(job_id, None) is not None

    def has_work(self, job_id):
        return job_id in self._pending or any(batch.job_id == job_id for batch in self._assigned)

    def release(self, batch, *, cleanup_failed=False):
        """Finish the dispatch, retaining its reservation if cleanup is unconfirmed."""
        benchmark = self._assigned.pop(batch, None)
        if benchmark is None:
            return []
        if cleanup_failed:
            self._blocked[batch] = benchmark
        return self._dispatch()

    def _usage(self, reservations):
        used = {name: dict.fromkeys(limits, 0) for name, limits in self._limits.items()}
        for batch, name in reservations.items():
            used[name][batch.gpu] += batch.workers
        return used

    def _dispatch(self):
        """Keep benchmark FIFO order while allowing other benchmarks to run."""
        ready = []
        slots = self._idle_slots()
        for job_id, job in tuple(self._pending.items()):
            name = job.benchmark
            devices = list(self._limits[name])
            start = self._next_gpu[name]
            order = devices[start:] + devices[:start]
            available = {gpu: len(slots[name][gpu]) for gpu in order}
            experiment = job.evaluation_experiment
            remaining = job.workers - sum(
                batch.workers for batch in self._assigned
                if batch.job_id == job_id or (experiment is not None and batch.evaluation_experiment == experiment))
            if remaining <= 0:
                continue
            if job.seeds is None:
                order = [max(order, key=lambda gpu: min(remaining, available[gpu]))]
            for gpu in order:
                granted = min(remaining, available[gpu])
                if job.seeds is not None:
                    granted = min(granted, len(job.seeds) - job.start)
                if granted <= 0:
                    continue
                seeds = None if job.seeds is None else job.seeds[job.start:job.start + granted]
                assigned = tuple(sorted(slots[name][gpu])[:granted])
                slots[name][gpu].difference_update(assigned)
                # A reservation ends as soon as its seed finishes.
                if seeds is not None:
                    batches = [Dispatch(job_id, gpu, 1, job.start + i, (seed,), (assigned[i],), experiment)
                               for i, seed in enumerate(seeds)]
                else:
                    batches = [Dispatch(job_id, gpu, granted, job.start, seeds, assigned, experiment)]
                for batch in batches:
                    self._assigned[batch] = name
                ready.extend(batches)
                self._next_gpu[name] = (devices.index(gpu) + 1) % len(devices)
                job.start += granted
                remaining -= granted
                if job.seeds is None or job.start == len(job.seeds):
                    del self._pending[job_id]
                    break
                if not remaining:
                    break
        return ready

    def _idle_slots(self):
        idle = {name: {gpu: set(indices) for gpu, indices in gpus.items()}
                for name, gpus in self._slots.items()}
        for batch, name in (self._assigned | self._blocked).items():
            idle[name][batch.gpu].difference_update(batch.slots)
        return idle

    def snapshot(self, benchmark=None):
        if benchmark is not None and benchmark not in self._limits:
            raise ValueError(f"unknown benchmark: {benchmark}")
        used = self._usage(self._assigned | self._blocked)
        idle = self._idle_slots()
        blocked = self._usage(self._blocked)
        running = {batch.job_id for batch in self._assigned}
        return {name: {"workers": sum(limits.values()),
            "queued_jobs": sum(job.benchmark == name and job_id not in running
                               for job_id, job in self._pending.items()),
            "gpus": [{"index": gpu, "workers": capacity, "reserved": used[name][gpu],
                      "available": len(idle[name][gpu]),
                      "blocked": blocked[name][gpu],
                      "offline": capacity - len(self._slots[name][gpu])}
                     for gpu, capacity in limits.items()]}
            for name, limits in self._limits.items() if benchmark is None or name == benchmark}
