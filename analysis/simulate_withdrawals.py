import json, sys
import numpy as np

N = 17647
RATES = [0.001, 0.01, 0.1]
SHARDS = [1, 5, 10, 20, 50]
WINDOW_H = 48.0
YEARS = 200


def simulate(rate, S, rng):
    lam = rate * N / (365 * 24)
    imm, bat, delays = [], [], []
    for _ in range(YEARS):
        n = rng.poisson(rate * N)
        t = np.sort(rng.uniform(0, 365 * 24, n))
        sh = rng.integers(0, S, n)
        imm.append(n / S)
        cycles = 0
        for s in range(S):
            ts = t[sh == s]
            i = 0
            while i < len(ts):
                end = ts[i] + WINDOW_H
                j = np.searchsorted(ts, end, side="right")
                delays.extend((end - ts[i:j]).tolist())
                cycles += 1
                i = j
        bat.append(cycles / S)
    return {"immediate_fte": float(np.mean(imm)), "batched_fte": float(np.mean(bat)),
            "batched_mean_delay_h": float(np.mean(delays)) if delays else 0.0,
            "batched_max_delay_h": float(np.max(delays)) if delays else 0.0,
            "withdrawals_per_year": float(rate * N)}


rng = np.random.default_rng(0)
out = {"N": N, "window_h": WINDOW_H, "deadline_h": 72.0, "years": YEARS, "results": {}}
for r in RATES:
    for S in SHARDS:
        out["results"][f"{r}_{S}"] = simulate(r, S, rng)
        print(r, S, {k: round(v, 2) for k, v in out["results"][f"{r}_{S}"].items()})
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "sim_withdrawals.json", "w"), indent=1)
