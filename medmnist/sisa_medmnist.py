import hashlib, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(max(1, os.cpu_count() or 1))
DEV = "cpu"
EPOCHS, BS, LR = 20, 64, 1e-3


def load(data_dir, name):
    p = os.path.join(data_dir, f"{name}.npz")
    if os.path.exists(p):
        d = np.load(p)
        g = lambda k: d[k]
    else:
        rng = np.random.default_rng(0)
        shape = (28, 28, 3) if name == "bloodmnist" else (28, 28)
        ncls = 8 if name == "bloodmnist" else 2
        sizes = {"train": 1200, "val": 200, "test": 400}
        store = {}
        for k, n in sizes.items():
            y = rng.integers(0, ncls, (n, 1))
            x = (rng.random((n,) + shape) * 80 + y.reshape(-1, *([1] * len(shape))) * 20).astype(np.uint8)
            store[f"{k}_images"], store[f"{k}_labels"] = x, y
        g = lambda k: store[k]
    out = {}
    for sp in ["train", "val", "test"]:
        x = g(f"{sp}_images").astype(np.float32) / 255.0
        x = x[:, None] if x.ndim == 3 else x.transpose(0, 3, 1, 2)
        out[sp] = (torch.tensor(x), torch.tensor(g(f"{sp}_labels").reshape(-1).astype(np.int64)))
    return out


class CNN(nn.Module):
    def __init__(self, cin, ncls):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(cin, 32, 3, padding=1), nn.Conv2d(32, 64, 3, padding=1)
        self.f1, self.f2 = nn.Linear(64 * 7 * 7, 128), nn.Linear(128, ncls)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.f2(F.relu(self.f1(x.flatten(1))))


def train_model(x, y, cin, ncls, seed):
    torch.manual_seed(seed)
    m = CNN(cin, ncls).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    n = len(x)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, BS):
            idx = perm[i:i + BS]
            loss = F.cross_entropy(m(x[idx].to(DEV)), y[idx].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def probs(models, x):
    out = 0
    for m in models:
        out = out + torch.softmax(torch.cat([m(x[i:i + 512].to(DEV)) for i in range(0, len(x), 512)]), 1).cpu()
    return out / len(models)


def metrics(p, y):
    acc = float((p.argmax(1) == y).float().mean())
    yy = y.numpy()
    auc = float(roc_auc_score(yy, p[:, 1].numpy()) if p.shape[1] == 2
                else roc_auc_score(yy, p.numpy(), multi_class="ovr"))
    return acc, auc


def sha(b):
    return hashlib.sha256(b).digest()


def patient_commits(x, salt=b"hospital-secret-salt"):
    return [sha(salt + str(i).encode() + x[i].numpy().tobytes()) for i in range(len(x))]


def merkle_root(leaves):
    lv = sorted(leaves)
    if not lv:
        return b"\x00" * 32
    while len(lv) > 1:
        nxt = []
        for i in range(0, len(lv), 2):
            if i + 1 < len(lv):
                a, b = sorted([lv[i], lv[i + 1]])
                nxt.append(sha(a + b))
            else:
                nxt.append(lv[i])
        lv = nxt
    return lv[0]


def model_hash(models):
    h = hashlib.sha256()
    for m in models:
        for t in m.state_dict().values():
            h.update(t.cpu().numpy().tobytes())
    return h.hexdigest()


class SISA:
    def __init__(self, data, S, seed):
        self.x, self.y = data["train"]
        self.cin, self.ncls = self.x.shape[1], int(self.y.max()) + 1
        self.S, self.seed = S, seed
        rng = np.random.default_rng(seed)
        self.assign = rng.integers(0, S, len(self.x))
        self.alive = np.ones(len(self.x), bool)
        self.models = [None] * S
        self.train_sec = [0.0] * S

    def fit_shard(self, s):
        idx = np.where((self.assign == s) & self.alive)[0]
        t0 = time.perf_counter()
        self.models[s] = train_model(self.x[idx], self.y[idx], self.cin, self.ncls, self.seed * 100 + s)
        self.train_sec[s] = time.perf_counter() - t0
        return self.train_sec[s]

    def fit_all(self):
        return sum(self.fit_shard(s) for s in range(self.S))

    def unlearn(self, ids):
        self.alive[ids] = False
        shards = sorted(set(self.assign[ids].tolist()))
        t = sum(self.fit_shard(s) for s in shards)
        return t, shards

    def predict(self, x):
        return probs(self.models, x)


def per_sample_loss(model_probs, y):
    return -torch.log(model_probs[torch.arange(len(y)), y].clamp_min(1e-12)).numpy()


def mia_auc(p_member, y_member, p_non, y_non):
    lm, ln = per_sample_loss(p_member, y_member), per_sample_loss(p_non, y_non)
    lab = np.r_[np.ones(len(lm)), np.zeros(len(ln))]
    return float(roc_auc_score(lab, -np.r_[lm, ln]))


def run(data_dir, name, seeds, S_list, K_list):
    data = load(data_dir, name)
    xt, yt = data["test"]
    res = {"name": name, "n_train": len(data["train"][0]), "n_test": len(xt), "E1": {}, "E2": {}, "E3": {}}
    for S in S_list:
        r1, r2, r3 = [], {k: [] for k in K_list}, []
        for seed in seeds:
            sis = SISA(data, S, seed)
            full = sis.fit_all()
            acc, auc = metrics(sis.predict(xt), yt)
            r1.append({"acc": acc, "auc": auc, "train_sec": full})
            rng = np.random.default_rng(seed + 7)
            K = max(K_list)
            forget = rng.choice(len(sis.x), K, replace=False)
            keep = rng.choice(np.setdiff1d(np.arange(len(sis.x)), forget), K, replace=False)
            non = rng.choice(len(xt), K, replace=False)
            fx, fy = sis.x[forget], sis.y[forget]
            p_non = sis.predict(xt[non])
            before = mia_auc(sis.predict(fx), fy, p_non, yt[non])
            fs = sis.assign[forget]
            def shard_mia():
                pm = torch.stack([probs([sis.models[s]], fx[j:j + 1])[0] for j, s in enumerate(fs)])
                pn = torch.stack([probs([sis.models[s]], xt[non][j:j + 1])[0] for j, s in enumerate(fs)])
                return mia_auc(pm, fy, pn, yt[non])
            before_shard = shard_mia()
            def fit_stats(p, y):
                return float((p.argmax(1) == y).float().mean()), float(per_sample_loss(p, y).mean())
            f_acc_b, f_loss_b = fit_stats(sis.predict(fx), fy)
            n_acc, n_loss = fit_stats(p_non, yt[non])
            done = []
            for k in K_list:
                ids = [i for i in forget[:k] if i not in done]
                t, shards = sis.unlearn(np.array(ids, int)) if ids else (0.0, [])
                done += ids
                r2[k].append({"sec": t, "shards": len(set(sis.assign[forget[:k]].tolist())),
                              "full_sec": full})
            after = mia_auc(sis.predict(fx), fy, sis.predict(xt[non]), yt[non])
            after_shard = shard_mia()
            f_acc_a, f_loss_a = fit_stats(sis.predict(fx), fy)
            s0 = int(fs[0]); h1 = model_hash([sis.models[s0]])
            idx = np.where((sis.assign == s0) & sis.alive)[0]
            h2 = model_hash([train_model(sis.x[idx], sis.y[idx], sis.cin, sis.ncls, sis.seed * 100 + s0)])
            keep_auc = mia_auc(sis.predict(sis.x[keep]), sis.y[keep], sis.predict(xt[non]), yt[non])
            acc2, auc2 = metrics(sis.predict(xt), yt)
            r3.append({"before": before, "deleted_only": before, "after": after, "remaining_members": keep_auc,
                       "before_shard": before_shard, "after_shard": after_shard,
                       "reproducible": float(h1 == h2), "acc_after": acc2, "auc_after": auc2,
                       "forget_acc_before": f_acc_b, "forget_acc_after": f_acc_a, "forget_loss_before": f_loss_b,
                       "forget_loss_after": f_loss_a, "nonmember_acc": n_acc, "nonmember_loss": n_loss})
            print(f"{name} S={S} seed={seed} acc={acc:.3f} auc={auc:.3f} full={full:.1f}s "
                  f"MIA before={before:.3f} after={after:.3f} keep={keep_auc:.3f} shard {before_shard:.3f}->{after_shard:.3f} repro={h1 == h2} "
                  f"forget acc {f_acc_b:.3f}->{f_acc_a:.3f} loss {f_loss_b:.3f}->{f_loss_a:.3f} non acc {n_acc:.3f} loss {n_loss:.3f}", flush=True)
        agg = lambda L, k: [float(np.mean([d[k] for d in L])), float(np.std([d[k] for d in L]))]
        res["E1"][S] = {k: agg(r1, k) for k in ["acc", "auc", "train_sec"]}
        res["E2"][S] = {k: {m: agg(v, m) for m in ["sec", "shards", "full_sec"]} for k, v in r2.items()}
        res["E3"][S] = {k: agg(r3, k) for k in r3[0]}
    return res


def chain_inputs(data_dir, name, S=10, seed=0):
    data = load(data_dir, name)
    x = data["train"][0]
    t0 = time.perf_counter(); commits = patient_commits(x); t_commit = time.perf_counter() - t0
    assign = np.random.default_rng(seed).integers(0, S, len(x))
    t0 = time.perf_counter()
    roots = [merkle_root([commits[i] for i in np.where(assign == s)[0]]).hex() for s in range(S)]
    t_root = time.perf_counter() - t0
    return {"n": len(x), "S": S, "commit_sec": t_commit, "root_sec": t_root, "roots": roots}


if __name__ == "__main__":
    data_dir, out = sys.argv[1], sys.argv[2]
    quick = "--quick" in sys.argv
    seeds = [0] if quick else [0, 1, 2]
    S_list = [1, 5] if quick else [1, 5, 10, 20]
    K_list = [1, 10, 100]
    if quick:
        EPOCHS = 2
    result = {"device": DEV, "epochs": EPOCHS, "datasets": {}, "chain": {}}
    names = [a for a in sys.argv[3:] if not a.startswith("--")] or ["pneumoniamnist", "bloodmnist"]
    for name in names:
        result["datasets"][name] = run(data_dir, name, seeds, S_list, K_list)
        result["chain"][name] = chain_inputs(data_dir, name)
        json.dump(result, open(out, "w"), indent=1)
    print("saved", out)
