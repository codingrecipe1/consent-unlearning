import argparse, csv, glob, hashlib, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def is_ref(pid, frac):
    h = int.from_bytes(hashlib.sha256(f"ref:{int(pid)}".encode()).digest()[:8], "big")
    return (h % 1000) < int(frac * 1000)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--ref", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--no-weights", action="store_true")
    a = ap.parse_args()
    D = os.path.expanduser(a.dir); cache = os.path.join(D, "_cache224")
    if not glob.glob(os.path.join(cache, "*.npz")):
        raise SystemExit("_cache224 not found. Run 04_features.py first.")

    lab, pid = {}, {}
    with open(os.path.join(D, "Data_Entry_2017_v2020.csv")) as fh:
        for r in csv.DictReader(fh):
            f = r["Image Index"]; lab[f] = 0 if r["Finding Labels"].strip() == "No Finding" else 1; pid[f] = int(r["Patient ID"])
    test = set(open(os.path.join(D, "test_list.txt")).read().split())

    files = sorted(glob.glob(os.path.join(cache, "*.npz")))
    sel = []
    for c in files:
        names = np.load(c)["names"].tolist()
        idx = [i for i, n in enumerate(names) if n in lab and n not in test and is_ref(pid[n], a.ref)]
        sel.append((c, idx, [lab[names[i]] for i in idx], [pid[names[i]] for i in idx]))
    n_ref = sum(len(t[1]) for t in sel)
    ref_x = np.empty((n_ref, 224, 224), np.uint8); ref_y, ref_p = [], []
    k = 0
    for c, idx, ys, ps in sel:
        if idx:
            x = np.load(c)["x"]; ref_x[k:k + len(idx)] = x[idx]; k += len(idx); del x
        ref_y += ys; ref_p += ps
    ref_y = np.array(ref_y); ref_p = np.array(ref_p)
    up = np.unique(ref_p)
    vp = np.random.default_rng(7).choice(up, max(1, len(up) // 10), replace=False)
    va = np.isin(ref_p, vp)
    print(f"reference cohort: images {len(ref_x)} patients {len(up)} (train {int((~va).sum())} / val {int(va.sum())})", flush=True)

    import torchvision
    from torchvision.transforms import v2
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    m = torchvision.models.densenet121(weights=None if a.no_weights else "IMAGENET1K_V1", memory_efficient=True)
    m.classifier = nn.Linear(m.classifier.in_features, 2)
    m = m.to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    aug = v2.Compose([v2.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05), antialias=True),
                      v2.RandomRotation(5)])
    prep = lambda xb: ((torch.from_numpy(xb).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)).to(dev) - mean) / std

    @torch.no_grad()
    def val_auc():
        m.eval(); ps = []
        xv = ref_x[va]
        for i in range(0, len(xv), 64):
            ps.append(torch.softmax(m(prep(xv[i:i + 64])), 1)[:, 1].float().cpu())
        if dev == "mps":
            torch.mps.empty_cache()
        return float(roc_auc_score(ref_y[va], torch.cat(ps).numpy()))

    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    tr = np.where(~va)[0]; rng = np.random.default_rng(0)
    best, log = (-1, None, -1), []
    wpath = os.path.join(D, "backbone_ft.pt")
    t0 = time.time()
    for ep in range(a.epochs):
        m.train(); rng.shuffle(tr); tot = 0.0
        for k, i in enumerate(range(0, len(tr), a.batch)):
            idx = tr[i:i + a.batch]
            xb = torch.from_numpy(ref_x[idx]).float().div(255).unsqueeze(1)
            xb = torch.stack([aug(x) for x in xb]).repeat(1, 3, 1, 1).to(dev)
            loss = F.cross_entropy(m((xb - mean) / std), torch.from_numpy(ref_y[idx]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
            if k % 200 == 0:
                print(f"  epoch {ep + 1} batch {k}/{len(tr) // a.batch} loss {float(loss):.3f} ({time.time() - t0:.0f}s)", flush=True)
        auc = val_auc(); log.append({"epoch": ep + 1, "train_loss": tot / max(1, len(tr) // a.batch), "val_auc": auc})
        print(f"[finetune] epoch {ep + 1}/{a.epochs} val AUC {auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if auc > best[0]:
            best = (auc, ep + 1, 0); torch.save(m.state_dict(), wpath)
    del ref_x
    if dev == "mps":
        torch.mps.empty_cache()
    m.load_state_dict(torch.load(wpath, map_location=dev)); m.eval()
    wsha = sha_file(wpath); open(wpath + ".sha256", "w").write(wsha + "\n")
    print(f"best epoch {best[1]} (val AUC {best[0]:.4f}), backbone sha256 {wsha}", flush=True)

    body = lambda x: F.adaptive_avg_pool2d(torch.relu(m.features(x)), 1).flatten(1)
    names, feats = [], []
    with torch.no_grad():
        for c in files:
            d = np.load(c); x = d["x"]; names += d["names"].tolist()
            for i in range(0, len(x), 64):
                feats.append(body(prep(x[i:i + 64])).float().cpu().numpy())
            del x
            print(f"[features] {os.path.basename(c)} done, total {len(names)} images", flush=True)
    Fm = np.concatenate(feats).astype(np.float32)
    store = {"arch": np.array("densenet121_ft"), "ref_frac": np.array(a.ref)}
    for sp, sel in [("train", lambda n: n not in test), ("test", lambda n: n in test)]:
        idx = [i for i, n in enumerate(names) if n in lab and sel(n)]
        store[f"{sp}_x"] = Fm[idx]
        store[f"{sp}_y"] = np.array([lab[names[i]] for i in idx], np.int64)
        store[f"{sp}_pid"] = np.array([pid[names[i]] for i in idx], np.int64)
        store[f"{sp}_names"] = np.array([names[i] for i in idx])
    store["train_ref"] = np.array([is_ref(p, a.ref) for p in store["train_pid"]])
    out = os.path.join(D, "feat_densenet121_ft.npz"); np.savez(out, **store)
    fsha = sha_file(out); open(out + ".sha256", "w").write(fsha + "\n")
    json.dump({"ref_frac": a.ref, "ref_images": int(n_ref), "ref_patients": int(len(up)), "epochs": log,
               "best_epoch": best[1], "best_val_auc": best[0], "backbone_sha256": wsha, "feature_sha256": fsha, "device": dev},
              open(os.path.join(D, "finetune_log.json"), "w"), indent=1)
    print(f"train: reference cohort {int(store['train_ref'].sum())} images / shard training {int((~store['train_ref']).sum())} images")
    print("saved", out, "sha256", fsha)


if __name__ == "__main__":
    main()
