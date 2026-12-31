"""Observe only our Windows child process. The I/O counts include all process reads."""
import ctypes
import os
import threading
from bench19 import safe
from inventory19 import GIB, MIB, require, resources


class Counters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in
                ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]


def reads(proc):
    require(os.name == "nt" and proc.poll() is None, "El motor no está disponible")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetProcessIoCounters.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, False, proc.pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        counters = Counters()
        if not kernel.GetProcessIoCounters(handle, ctypes.byref(counters)):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.read_bytes, counters.read_ops
    finally:
        kernel.CloseHandle(handle)


def critical(state):
    return (state["ram_free"] < 640*MIB or state["commit_free"] < GIB
            or state["vram_free"] < 128*MIB or state["temp"] >= 85)


class Monitor:
    def __init__(self):
        self.done = threading.Event()
        self.thread = None
        self.summary = {"samples": 0, "max_temp": 0}
        self.reason = None

    def start(self, proc):
        self.proc = proc
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self):
        consecutive = 0
        while not self.done.is_set() and self.proc.poll() is None:
            try:
                state = resources()
                s = self.summary
                s["samples"] += 1
                s["max_temp"] = max(s["max_temp"], state["temp"])
                for key in ("ram_free", "vram_free", "commit_free"):
                    s[key] = min(s.get(key, state[key]), state[key])
                consecutive = 0 if safe(state) else consecutive + 1
                if critical(state) or consecutive >= 3:
                    self.reason = "Memoria o temperatura fuera de margen"
            except Exception:
                self.reason = "No se pudieron supervisar los recursos"
            if self.reason:
                if not self.done.is_set() and self.proc.poll() is None:
                    print(self.reason + ". Se detiene el motor de esta sesión.", flush=True)
                    self.proc.terminate()
                break
            self.done.wait(1)

    def close(self):
        self.done.set()
        if self.thread is not None:
            self.thread.join(timeout=12)

    def measure(self, function, *args):
        before = reads(self.proc)
        row, answer = function(*args)
        after = reads(self.proc)
        row.update(read_bytes=after[0]-before[0], read_ops=after[1]-before[1])
        return row, answer
