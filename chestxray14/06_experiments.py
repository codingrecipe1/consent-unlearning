import argparse, copy, hashlib, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score

torch.set_num_threads(max(1, os.cpu_count() or 1))
torch.use_deterministic_algorithms(True)
BS, LR, HID = 128, 1e-3, 512
EPOCHS = 20


class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f1, self.f2 = nn.Linear(d, HID), nn.Linear(HID, 2)

    def forward(self, x):
        return self.f2(F.relu(self.f1(x)))


VAL = None
MAX_EPOCHS, PATIENCE = 30, 3


def train_head(x, y, seed, epochs=None):
    torch.manual_seed(seed)
    m = Head(x.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    n_ep = epochs or (MAX_EPOCHS if VAL is not None else EPOCHS)
    best, best_state, bad = -1.0, None, 0
    for ep in range(n_ep):
        m.train()
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), BS):
            idx = perm[i:i + BS]
            loss = F.cross_entropy(m(x[idx]), y[idx]); opt.zero_grad(); loss.backward(); opt.step()
        if VAL is not None and epochs is None:
            m.eval()
            with torch.no_grad():
                pv = torch.softmax(m(VAL[0]), 1)[:, 1].numpy()
            auc = roc_auc_score(VAL[1].numpy(), pv)
            if auc > best + 1e-6:
                best, best_state, bad = auc, copy.deepcopy(m.state_dict()), 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state is not None:
        m.load_state_dict(best_state)
    return m.eval()


@torch.no_grad()
def logits(m, x):
    return torch.cat([m(x[i:i + 4096]) for i in range(0, len(x), 4096)])


@torch.no_grad()
def ens_prob(models, x):
    return sum(torch.softmax(logits(m, x), 1) for m in models) / len(models)


def mhash(models):
    h = hashlib.sha256()
    for m in models:
        for t in m.state_dict().values():
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def auc_ci(y, p, B=1000, seed=0):
    rng = np.random.default_rng(seed); n = len(y); s = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            s.append(roc_auc_score(y[i], p[i]))
    return float(roc_auc_score(y, p)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def shard_of(pid, S):
    return int.from_bytes(hashlib.sha256(str(int(pid)).encode()).digest()[:8], "big") % S


@torch.no_grad()
def conf(m, x, y):
    p = torch.softmax(logits(m, x), 1)[torch.arange(len(y)), y].clamp(1e-7, 1 - 1e-7)
    return torch.log(p / (1 - p)).numpy()


def tpr_at(fpr_t, lab, score):
    fpr, tpr, _ = roc_curve(lab, score)
    return float(np.interp(fpr_t, fpr, tpr))


def lira(target_conf, shadow_confs, lab):
    mu, sd = shadow_confs.mean(0), shadow_confs.std(0) + 1e-6
    score = norm.logcdf((target_conf - mu) / sd)
    return {"auc": float(roc_auc_score(lab, score)), "tpr@1%": tpr_at(0.01, lab, score), "tpr@0.1%": tpr_at(0.001, lab, score)}


def loss_mia(target_conf, lab):
    return float(roc_auc_score(lab, target_conf))


def ft(m, xr, yr, seed, epochs=2):
    m = copy.deepcopy(m).train(); torch.manual_seed(seed); opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(xr), generator=g)
        for i in range(0, len(xr), BS):
            idx = perm[i:i + BS]; loss = F.cross_entropy(m(xr[idx]), yr[idx]); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def ga(m, xf, yf, seed, target_acc, max_steps=200, lr=1e-4):
    m = copy.deepcopy(m).train(); torch.manual_seed(seed); opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(max_steps):
        with torch.no_grad():
            if float((m(xf).argmax(1) == yf).float().mean()) <= target_acc:
                break
        loss = -F.cross_entropy(m(xf), yf); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def neggrad_plus(m, xr, yr, xf, yf, seed, epochs=1, alpha=0.95):
    m = copy.deepcopy(m).train(); torch.manual_seed(seed); opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(xr), generator=g)
        for i in range(0, len(xr), BS):
            idx = perm[i:i + BS]; j = torch.randint(0, len(xf), (min(BS, len(xf)),), generator=g)
            loss = alpha * F.cross_entropy(m(xr[idx]), yr[idx]) - (1 - alpha) * F.cross_entropy(m(xf[j]), yf[j])
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def scrub(m, xr, yr, xf, seed, epochs=2, msteps=1, gamma=1.0):
    teacher = copy.deepcopy(m).eval(); s = copy.deepcopy(m).train(); torch.manual_seed(seed)
    opt = torch.optim.Adam(s.parameters(), lr=LR / 2); g = torch.Generator().manual_seed(seed)
    kl = lambda a, b: F.kl_div(F.log_softmax(a, 1), F.softmax(b, 1), reduction="batchmean")
    for ep in range(epochs):
        if ep < msteps:
            for i in range(0, len(xf), BS):
                xb = xf[i:i + BS]; loss = -kl(s(xb), teacher(xb).detach()); opt.zero_grad(); loss.backward(); opt.step()
        perm = torch.randperm(len(xr), generator=g)
        for i in range(0, len(xr), BS):
            idx = perm[i:i + BS]; xb = xr[idx]
            loss = kl(s(xb), teacher(xb).detach()) + gamma * F.cross_entropy(s(xb), yr[idx]); opt.zero_grad(); loss.backward(); opt.step()
    return s.eval()


def main():
    global EPOCHS
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--S", default="1,5,10,20,50"); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--shadows", type=int, default=32)
    ap.add_argument("--forget", type=int, default=200, help="number of withdrawing patients in E3 (all in shard 0 at S=10)")
    ap.add_argument("--only", default="E1,E2,E3"); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-early", action="store_true", help="disable early stopping (fixed number of epochs)")
    a = ap.parse_args()
    global VAL
    EPOCHS = a.epochs
    d = np.load(os.path.expanduser(a.data))
    X, Y, P = d["train_x"], d["train_y"], d["train_pid"]
    n_ref = 0
    if "train_ref" in d.files:
        ref = d["train_ref"].astype(bool); n_ref = int(ref.sum())
        X, Y, P = X[~ref], Y[~ref], P[~ref]
    Xte, Yte = d["test_x"], d["test_y"]
    S_list = [int(s) for s in a.S.split(",")]; seeds = [int(s) for s in a.seeds.split(",")]
    if a.quick:
        keep = np.isin(P, np.unique(P)[:1500]); X, Y, P = X[keep], Y[keep], P[keep]; Xte, Yte = Xte[:2000], Yte[:2000]
        S_list, seeds, EPOCHS, a.shadows, a.forget = [1, 10], [0], 3, 4, 20
        global MAX_EPOCHS; MAX_EPOCHS = 6
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = torch.tensor((X - mu) / sd, dtype=torch.float32); Xte = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    Y = torch.tensor(Y); Yte = torch.tensor(Yte)

    rng = np.random.default_rng(12345)
    upid = np.unique(P)
    hold_p = rng.choice(upid, min(1000, len(upid) // 10), replace=False)
    hold = np.isin(P, hold_p)
    Xho, Yho = X[hold], Y[hold]
    X, Y, P = X[~hold], Y[~hold], P[~hold]
    val_p = np.random.default_rng(54321).choice(np.unique(P), min(1000, len(np.unique(P)) // 10), replace=False)
    val = np.isin(P, val_p)
    Xva, Yva = X[val], Y[val]
    X, Y, P = X[~val], Y[~val], P[~val]
    upid, inv = np.unique(P, return_inverse=True)
    if not a.no_early:
        VAL = (Xva, Yva)

    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    out.setdefault("meta", {})
    out["meta"].update({"data": os.path.basename(a.data), "n_train_images": len(X), "n_train_patients": len(upid),
                        "n_holdout_images": int(len(Xho)), "n_val_images": int(len(Xva)), "n_test_images": len(Xte), "epochs": EPOCHS, "hidden": HID,
                        "feature_dim": int(X.shape[1]), "threads": torch.get_num_threads(),
                        "early_stopping": VAL is not None, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                        "n_reference_cohort_images": n_ref})
    save = lambda: json.dump(out, open(a.out, "w"), indent=1)

    def assign_for(S):
        sp = np.array([shard_of(p, S) for p in upid]); return sp, sp[inv]

    if "E1" in a.only or "E2" in a.only:
        out.setdefault("E1E2", {})
        for S in S_list:
            for seed in seeds:
                key = f"S{S}_seed{seed}"
                if key in out["E1E2"]:
                    print("skip", key); continue
                sp, asg = assign_for(S)
                alive = np.ones(len(X), bool); models, sec = [None] * S, [0.0] * S

                def fit(s):
                    idx = np.where((asg == s) & alive)[0]; t0 = time.perf_counter()
                    models[s] = train_head(X[idx], Y[idx], seed * 1000 + s); sec[s] = time.perf_counter() - t0; return sec[s]
                full = sum(fit(s) for s in range(S))
                p = ens_prob(models, Xte)[:, 1].numpy()
                auc, lo, hi = auc_ci(Yte.numpy(), p)
                yt_ = Yte.numpy()
                pv = ens_prob(models, Xva)[:, 1].numpy()
                vf, vt, vth = roc_curve(Yva.numpy(), pv); thr = float(vth[np.argmax(vt - vf)])
                if not np.isfinite(thr): thr = 0.5

                def cls(th):
                    pr_ = (p >= th).astype(int)
                    tp, tn = int(((pr_ == 1) & (yt_ == 1)).sum()), int(((pr_ == 0) & (yt_ == 0)).sum())
                    fp_, fn_ = int(((pr_ == 1) & (yt_ == 0)).sum()), int(((pr_ == 0) & (yt_ == 1)).sum())
                    se, spc = tp / max(1, tp + fn_), tn / max(1, tn + fp_)
                    return {"threshold": th, "acc": (tp + tn) / len(yt_), "balanced_acc": (se + spc) / 2, "sensitivity": se,
                            "specificity": spc, "precision": tp / max(1, tp + fp_), "npv": tn / max(1, tn + fn_)}
                op = cls(thr); op05 = cls(0.5)
                acc, sens, spec, prec = op["acc"], op["sensitivity"], op["specificity"], op["precision"]
                auprc = float(average_precision_score(yt_, p))
                np.savez_compressed(a.out + f".pred_{key}.npz", p_test=p.astype(np.float32), y_test=yt_.astype(np.int8),
                                    p_val=pv.astype(np.float32), y_val=Yva.numpy().astype(np.int8))
                sizes = np.bincount(asg, minlength=S); pats = np.bincount(sp, minlength=S)
                r = {"S": S, "seed": seed, "auc": auc, "auc_ci": [lo, hi], "auprc": auprc, "operating_point": op,
                     "at_0.5": op05, "acc": acc, "sensitivity": sens, "specificity": spec, "precision": prec, "full_sec": full,
                     "shard_images": {"min": int(sizes.min()), "max": int(sizes.max()), "cv": float(sizes.std() / sizes.mean())},
                     "shard_patients": {"min": int(pats.min()), "max": int(pats.max())},
                     "proof_len": int(np.ceil(np.log2(max(2, pats.max())))), "E2": {}}
                frng = np.random.default_rng(seed + 7); order = frng.permutation(len(upid)); done = set()
                for k in [1, 10, 100]:
                    newp = [q for q in order[:k] if q not in done]; done |= set(newp)
                    alive[np.isin(inv, newp)] = False
                    hit = sorted(set(sp[newp].tolist())); t = sum(fit(s) for s in hit)
                    r["E2"][str(k)] = {"sec": t, "ratio": t / full, "shards": len(set(sp[order[:k]].tolist()))}
                s0 = int(sp[order[0]]); idx = np.where((asg == s0) & alive)[0]
                r["repro"] = mhash([models[s0]]) == mhash([train_head(X[idx], Y[idx], seed * 1000 + s0)])
                out["E1E2"][key] = r; save()
                print(f"[E1E2] S={S} seed={seed} AUC={auc:.3f} [{lo:.3f},{hi:.3f}] AUPRC={auprc:.3f} bal_acc={op['balanced_acc']:.3f} sens={sens:.3f} spec={spec:.3f} full={full:.0f}s "
                      f"k1={r['E2']['1']['ratio']:.3f} k10_shards={r['E2']['10']['shards']} repro={r['repro']}", flush=True)

    if "E3" in a.only:
        out.setdefault("E3", {})
        sp10, _ = assign_for(10)
        cand = np.where(sp10 == 0)[0]
        fpat = np.random.default_rng(99).choice(cand, min(a.forget, len(cand)), replace=False)
        f_idx = np.where(np.isin(inv, fpat))[0]
        n_eval = min(len(f_idx), len(Xho), 2000)
        f_eval = np.random.default_rng(1).choice(f_idx, n_eval, replace=False)
        h_eval = np.random.default_rng(2).choice(len(Xho), n_eval, replace=False)
        Xe = torch.cat([X[f_eval], Xho[h_eval]]); Ye = torch.cat([Y[f_eval], Yho[h_eval]])
        lab = np.r_[np.ones(n_eval), np.zeros(n_eval)]
        out["meta"]["E3_forget_patients"] = int(len(fpat)); out["meta"]["E3_forget_images"] = int(len(f_idx)); out["meta"]["E3_eval_per_class"] = int(n_eval)
        for S in [s for s in S_list if s in (1, 10)] or [1, 10]:
            sp, asg = assign_for(S)
            shard_f = int(sp[fpat[0]])
            skey = f"shadows_S{S}"
            ref = np.where(~np.isin(inv, fpat))[0]
            n_sh = min(int(np.sum(asg == shard_f)) - len(f_idx), len(ref))
            sh_path = a.out + f".shadow_S{S}.npy"
            if os.path.exists(sh_path):
                shadow = np.load(sh_path)
            else:
                t0 = time.time(); shadow = []
                for k in range(a.shadows):
                    sub = np.random.default_rng(5000 + k).choice(ref, n_sh, replace=False)
                    shadow.append(conf(train_head(X[sub], Y[sub], 5000 + k), Xe, Ye))
                    print(f"[E3] S={S} shadow {k + 1}/{a.shadows} ({time.time() - t0:.0f}s)", flush=True)
                shadow = np.stack(shadow); np.save(sh_path, shadow)
            for seed in seeds:
                key = f"S{S}_seed{seed}"
                if key in out["E3"]:
                    print("skip E3", key); continue
                idx_all = np.where(asg == shard_f)[0]
                retain = np.setdiff1d(idx_all, f_idx)
                base = train_head(X[idx_all], Y[idx_all], seed * 1000 + shard_f)
                others = []
                for s in range(S):
                    if s != shard_f:
                        others.append(train_head(X[asg == s], Y[asg == s], seed * 1000 + s))
                gold = None
                res = {}
                arrays = {"lab": lab.astype(np.int8), "shadow": shadow.astype(np.float32)}

                def evaluate(name, m_sh, t, verify=None):
                    ens = [m_sh] + others
                    p = ens_prob(ens, Xte)[:, 1].numpy()
                    fp = ens_prob([m_sh], X[f_idx]).argmax(1)
                    tc = conf(m_sh, Xe, Ye); arrays[name] = tc.astype(np.float32)
                    res[name] = {"sec": t, "test_auc": float(roc_auc_score(Yte.numpy(), p)),
                                 "forget_acc": float((fp == Y[f_idx]).float().mean()),
                                 "lira": lira(tc, shadow, lab), "loss_mia_auc": loss_mia(tc, lab), "verifiable": verify}
                    L = res[name]["lira"]
                    print(f"[E3] S={S} seed={seed} {name:10s} {t:7.1f}s AUC={res[name]['test_auc']:.3f} forget_acc={res[name]['forget_acc']:.3f} "
                          f"LiRA AUC={L['auc']:.3f} TPR@1%={L['tpr@1%']:.3f} verifiable={verify}", flush=True)

                ho_acc = float((logits(base, Xho).argmax(1) == Yho).float().mean())
                evaluate("before", base, 0.0)
                evaluate("delete_only", base, 0.0, verify=False)
                t0 = time.perf_counter(); gold = train_head(X[retain], Y[retain], seed * 1000 + shard_f); t = time.perf_counter() - t0
                gold2 = train_head(X[retain], Y[retain], seed * 1000 + shard_f)
                evaluate("sisa_exact", gold, t, verify=mhash([gold]) == mhash([gold2]))
                hg = mhash([gold])
                for name, fn in [("finetune", lambda: ft(base, X[retain], Y[retain], seed)),
                                 ("grad_ascent", lambda: ga(base, X[f_idx], Y[f_idx], seed, ho_acc)),
                                 ("neggrad_plus", lambda: neggrad_plus(base, X[retain], Y[retain], X[f_idx], Y[f_idx], seed)),
                                 ("scrub", lambda: scrub(base, X[retain], Y[retain], X[f_idx], seed))]:
                    t0 = time.perf_counter(); m2 = fn(); t = time.perf_counter() - t0
                    evaluate(name, m2, t, verify=mhash([m2]) == hg)
                res["full_retrain_sec_equiv"] = res["sisa_exact"]["sec"] * S if S > 1 else res["sisa_exact"]["sec"]
                out["E3"][key] = res; save()
                np.savez_compressed(a.out + f".e3_{key}.npz", **arrays)
    print("saved", a.out)


if __name__ == "__main__":
    main()
