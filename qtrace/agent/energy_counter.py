"""Cumulative energy counters for per-turn and per-attempt readings (docs/04, "Logged per attempt").

A counter is read before and after each generation and around each turn's tool calls; the harness logs the raw
readings with timestamps always, and turns them into joules only when the run is attributable (concurrency 1).

Backends, chosen by name:
- "nvml": the NVIDIA board counter, read with qtrace.energy's EnergyMeter (the reader the GSM8K pipeline uses).
- "mac": Apple Silicon GPU joules from qtrace.energy_mac (a separate PR), imported only when asked for.
- "none": no counter; every energy field is null.
"""

import threading
from typing import Protocol


class EnergyCounter(Protocol):
    def start(self) -> None: ...

    def read_joules(self) -> float:
        """Cumulative joules since an arbitrary origin; only differences are meaningful."""
        ...


class NvmlCounter:
    def __init__(self, gpu_index=0):
        self.gpu_index = gpu_index
        self._meter = None

    def start(self):
        import pynvml

        from qtrace.energy import EnergyMeter

        pynvml.nvmlInit()
        # llama-server is another process, so EnergyMeter's torch.cuda.synchronize() in __enter__ would wait on
        # nothing; only its counter read is used.
        self._meter = EnergyMeter(self.gpu_index)
        self._meter._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)

    def read_joules(self):
        return self._meter._read_millijoules() / 1000.0


class MacCounter:
    """GPU-block joules since start() from qtrace.energy_mac.MacEnergyMeter (model-based CLPC counters)."""

    def __init__(self, component="gpu"):
        self.component = component
        self._meter = None
        self._lock = threading.Lock()  # workers read from several threads

    def start(self):
        from qtrace.energy_mac import MacEnergyMeter

        self._meter = MacEnergyMeter()
        self._meter.start()

    def read_joules(self):
        with self._lock:
            return self._meter.read()["joules"][self.component]


BACKENDS = {"nvml": NvmlCounter, "mac": MacCounter}


def open_counter(name):
    """A started counter for backend `name`, or None for "none"."""
    if name == "none":
        return None
    if name not in BACKENDS:
        raise ValueError(f"unknown energy backend {name!r}; expected one of {['none', *BACKENDS]}")
    counter = BACKENDS[name]()
    counter.start()
    return counter
