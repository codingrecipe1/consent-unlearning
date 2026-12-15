import argparse, hashlib, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

DEV = "cpu"
torch.set_num_threads(max(1, os.cpu_count() or 1))
torch.use_deterministic_algorithms(True)
BS, LR = 64, 1e-3


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.c2, self.c3 = nn.Conv2d(1, 32, 3, padding=1), nn.Conv2d(32, 64, 3, padding=1), nn.Conv2d(64, 128, 3, padding=1)
        self.f1, self.f2 = nn.Linear(128 * 8 * 8, 128), nn.Linear(128, 2)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.max_pool2d(F.relu(self.c3(x)), 2)
        return self.f2(F.relu(self.f1(x.flatten(1))))


def train_model(x, y, seed, epochs):
    torch.manual_seed(seed)
    m = CNN()
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), BS):
            idx = perm[i:i + BS]
            loss = F.cross_entropy(m(x[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def probs(models, x):
    out = 0
    for m in models:
        out = out + torch.softmax(torch.cat([m(x[i:i + 512]) for i in range(0, len(x), 512)]), 1)
    return out / len(models)


def model_hash(models):
    h = hashlib.sha256()
    for m in models:
        for t in m.state_dict().values():
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def loss_of(p, y):
    return -torch.log(p[torch.arange(len(y)), y].clamp_min(1e-12)).numpy()


def mia(pm, ym, pn, yn):
    lm, ln = loss_of(pm, ym), loss_of(pn, yn)
    return float(roc_auc_score(np.r_[np.ones(len(lm)), np.zeros(len(ln))], -np.r_[lm, ln]))


def shard_of(pid, S):
    return int.from_bytes(hashlib.sha256(str(int(pid)).encode()).digest()[:8], "big") % S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--S", default="1,10,20"); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    d = np.load(os.path.expanduser(a.data))
    xtr = torch.tensor(d["train_images"][:, None].astype(np.float32) / 255.0); ytr = torch.tensor(d["train_labels"])
    xte = torch.tensor(d["test_images"][:, None].astype(np.float32) / 255.0); yte = torch.tensor(d["test_labels"])
    pid = d["train_pid"]
    hold_p = np.random.default_rng(12345).choice(np.unique(pid), 1000, replace=False)
    hold = np.isin(pid, hold_p)
    xho, yho = xtr[hold], ytr[hold]
    xtr, ytr, pid = xtr[~hold], ytr[~hold], pid[~hold]
    S_list = [int(s) for s in a.S.split(",")]; seeds = [int(s) for s in a.seeds.split(",")]
    if a.quick:
        n = 3000; xtr, ytr, pid = xtr[:n], ytr[:n], pid[:n]; xte, yte = xte[:1000], yte[:1000]
        S_list, seeds, a.epochs = [1, 5], [0], 1
    upid, inv = np.unique(pid, return_inverse=True)
    imgs_per_pat = np.bincount(inv)
    out = {"n_holdout_images": len(xho), "n_train_images": len(xtr), "n_train_patients": len(upid), "n_test_images": len(xte), "epochs": a.epochs,
           "images_per_patient": {"median": float(np.median(imgs_per_pat)), "mean": float(imgs_per_pat.mean()), "max": int(imgs_per_pat.max())},
           "positive_rate_train": float(ytr.float().mean()), "results": {}}
    if os.path.exists(a.out):
        out["results"] = json.load(open(a.out)).get("results", {})
    K_list = [1, 10, 100]
    for S in S_list:
        prev = out["results"].get(str(S))
        if prev and prev.get("complete", True):
            print("skip S", S); continue
        done_seeds = {r["seed"] for r in prev["runs"]} if prev else set()
        shard_pat = np.array([shard_of(p, S) for p in upid]); assign = shard_pat[inv]
        sizes = np.bincount(assign, minlength=S); pats = np.bincount(shard_pat, minlength=S)
        runs = list(prev["runs"]) if prev else []
        meta = {"shard_images": {"min": int(sizes.min()), "max": int(sizes.max()), "cv": float(sizes.std() / sizes.mean())},
                "shard_patients": {"min": int(pats.min()), "max": int(pats.max())},
                "proof_len": int(np.ceil(np.log2(max(2, pats.max()))))}
        for seed in seeds:
            if seed in done_seeds:
                print("skip S", S, "seed", seed); continue
            alive = np.ones(len(xtr), bool); models = [None] * S; sec = [0.0] * S

            def fit(s):
                idx = np.where((assign == s) & alive)[0]
                t0 = time.perf_counter(); models[s] = train_model(xtr[idx], ytr[idx], seed * 100 + s, a.epochs); sec[s] = time.perf_counter() - t0
                return sec[s]
            full = sum(fit(s) for s in range(S))
            p = probs(models, xte); acc = float((p.argmax(1) == yte).float().mean()); auc = float(roc_auc_score(yte.numpy(), p[:, 1].numpy()))
            rng = np.random.default_rng(seed + 7)
            forget_p = rng.choice(len(upid), max(K_list), replace=False)
            f_idx = np.where(np.isin(inv, forget_p))[0]
            m_idx = rng.choice(f_idx, min(500, len(f_idx)), replace=False)
            n_idx = rng.choice(len(xho), min(len(m_idx), len(xho)), replace=False)
            m_idx = m_idx[:len(n_idx)]
            fx, fy, nx, ny = xtr[m_idx], ytr[m_idx], xho[n_idx], yho[n_idx]; fs = assign[m_idx]

            def shard_mia():
                pm = torch.cat([probs([models[s]], fx[j:j + 1]) for j, s in enumerate(fs)])
                pn = torch.cat([probs([models[s]], nx[j:j + 1]) for j, s in enumerate(fs)])
                return mia(pm, fy, pn, ny)
            before, before_s = mia(probs(models, fx), fy, probs(models, nx), ny), shard_mia()
            fl_b = float(loss_of(probs(models, fx), fy).mean())
            e2 = {}; done = set()
            for k in K_list:
                newp = [q for q in forget_p[:k] if q not in done]; done |= set(newp)
                ids = np.where(np.isin(inv, newp))[0]; alive[ids] = False
                hit = sorted(set(shard_pat[newp].tolist()))
                t = sum(fit(s) for s in hit)
                e2[k] = {"sec": t, "ratio": t / full, "shards": len(set(shard_pat[forget_p[:k]].tolist())), "images": int(np.isin(inv, forget_p[:k]).sum())}
            after, after_s = mia(probs(models, fx), fy, probs(models, nx), ny), shard_mia()
            fl_a = float(loss_of(probs(models, fx), fy).mean())
            s0 = int(fs[0]); idx = np.where((assign == s0) & alive)[0]
            repro = model_hash([models[s0]]) == model_hash([train_model(xtr[idx], ytr[idx], seed * 100 + s0, a.epochs)])
            p2 = probs(models, xte); acc2 = float((p2.argmax(1) == yte).float().mean())
            r = {"seed": seed, "acc": acc, "auc": auc, "full_sec": full, "E2": e2, "mia_before": before, "mia_after": after,
                 "mia_shard_before": before_s, "mia_shard_after": after_s, "forget_loss_before": fl_b, "forget_loss_after": fl_a,
                 "reproducible": bool(repro), "acc_after": acc2}
            runs.append(r)
            out["results"][str(S)] = {**meta, "runs": runs, "complete": False}
            json.dump(out, open(a.out, "w"), indent=1)
            print(f"S={S} seed={seed} acc={acc:.3f} auc={auc:.3f} full={full:.0f}s k1={e2[1]['ratio']:.3f} k10_shards={e2[10]['shards']} "
                  f"MIA {before:.3f}->{after:.3f} shard {before_s:.3f}->{after_s:.3f} repro={repro}", flush=True)
        out["results"][str(S)] = {**meta, "runs": runs, "complete": True}
        json.dump(out, open(a.out, "w"), indent=1)
        print("saved", a.out, "S", S, flush=True)


if __name__ == "__main__":
    main()
