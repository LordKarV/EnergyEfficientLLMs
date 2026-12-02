"""Constant-memory energy log for long runs.

Every interval, append one JSONL line: epoch time t, cumulative joules per component since the
logger started (CLPC counters), and the instantaneous SMC system load pstr_w. Energy between two
epochs is the difference of the cumulative values; system energy integrates pstr_w after shifting
it back by meter.SYSTEM_LAG_S. Unlike MacEnergyMeter, nothing is kept in memory, so it can run for
days next to the agent runner.

Usage: python -m qtrace.energy_mac.logger OUT.jsonl [--interval 0.5]
"""

import argparse
import json
import signal
import time

from ._native import sources
from .meter import by_component, interval_joules


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--interval", type=float, default=0.5)
    args = ap.parse_args()
    src = sources()
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    prev, _ = src.tick_sample()
    cum = dict.fromkeys(("cpu", "gpu", "ane", "dram", "dcs", "package"), 0.0)
    with open(args.out, "a") as f:
        f.write(json.dumps({"start": time.time(), "soc_source": src.tick_source}) + "\n")
        while not stop:
            time.sleep(args.interval)
            cur, pstr = src.tick_sample()
            joules, bad = interval_joules(prev, cur)
            for comp, j in by_component(joules).items():
                cum[comp] = cum.get(comp, 0.0) + j
            prev = cur
            row = {"t": round(time.time(), 3), "j": {k: round(v, 3) for k, v in cum.items()}, "pstr_w": pstr}
            if bad:
                row["bad"] = bad
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
