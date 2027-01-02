"""Owned subprocess shutdown and execution cleanup records."""
import json
import os
from pathlib import Path
import signal
import subprocess


class CleanupError(RuntimeError):
    pass


def terminate_process(process):
    """Stop an owned subprocess and its children on cancellation."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       capture_output=True, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


def process_token(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            exit_code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)) or exit_code.value != 259:
                return None
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
                return None
            return str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
        finally:
            kernel.CloseHandle(handle)
    try:
        # comm can contain spaces and closing parentheses; starttime is field 22.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, PermissionError, IndexError):
        return None


def _write_record(path, record):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record), encoding="utf-8")
    os.replace(temporary, path)


def record_process(process, path, **metadata):
    record = {**metadata, "cleanup": "pending"}
    if process is not None:
        record.update(pid=process.pid, start_token=process_token(process.pid))
        if os.name != "nt":
            try:
                record["group"] = process.pid if os.getpgid(process.pid) == process.pid else None
            except ProcessLookupError:
                record["group"] = None
    _write_record(path, record)


def record_cleanup(path, error=None):
    if path is None:
        return
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    record["cleanup"] = "confirmed" if error is None else "unconfirmed"
    if error is None:
        record.pop("cleanup_error", None)
    else:
        record["cleanup_error"] = str(error)
    _write_record(path, record)
