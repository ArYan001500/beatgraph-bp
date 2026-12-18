"""Response to review: how often does a scheduled reading fall back or drop out?

For every evaluation set and schedule, each nominal reading time e (start of the analysed recording + k * interval)
is classified as in train.anchor_schedule:
  regular  - at least one analysed window starts within the 60 s after e (the calibration windows);
  delayed  - none does, and the first later window is used as the calibration window (it still precedes the next
             nominal reading);
  dropped  - no usable calibration window before the next nominal reading; the windows until that reading are not
             scored.
The share of analysed windows that are scored is also reported (windows that are neither calibration windows nor in
a dropped interval).
Output: reports/posthoc/anchor_events.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv, ARGV = sys.argv[:1], sys.argv[1:]
import train as T  # noqa: E402
import protocol_eval as P  # noqa: E402

SPLITS = ["val_report", "calfree", "aami", "unused", "mimic", "auricle"]


def main():
    out = {}
    for sp in SPLITS:
        subs = P.load_split(sp)
        res = {}
        for d in P.DELTAS:
            if sp == "auricle" and d is not None and d > 30:
                continue
            reg = dly = drop = 0
            scored = total = 0
            delay_s = []
            for s in subs:
                t0, t1 = s.T.min(), s.T.max()
                ev = [t0] if d is None else list(np.arange(t0, t1 + 1e-9, d * 60.0))
                for i, e in enumerate(ev):
                    nxt = ev[i + 1] if i + 1 < len(ev) else np.inf
                    span = np.where((s.T >= e) & (s.T < e + T.CAL_SPAN_S))[0]
                    cal = s.anchor_group(e)
                    if cal.size == 0 or s.T[cal].max() >= nxt:
                        drop += 1
                    elif span.size == 0:
                        dly += 1
                        delay_s.append(float(s.T[cal].min() - e))
                    else:
                        reg += 1
                total += s.n()
                scored += sum(g[1].size for g in T.anchor_schedule(s, d))
            key = "single" if d is None else str(d)
            res[key] = {"readings": reg + dly + drop, "regular": reg, "delayed": dly, "dropped": drop,
                        "delay_s_median": float(np.median(delay_s)) if delay_s else None,
                        "scored_share_of_windows": round(scored / total, 4)}
        out[sp] = res
        print(sp, json.dumps(res), flush=True)
    json.dump(out, open(os.path.join(T.HERE, "reports", "posthoc", "anchor_events.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
