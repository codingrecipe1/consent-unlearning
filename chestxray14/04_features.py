import argparse, csv, glob, hashlib, io, os, tarfile, time
from multiprocessing import Pool
import numpy as np
from PIL import Image

R = 224


def decode_archive(args):
    tf, out = args
    if os.path.exists(out):
        return tf, -1
    names, imgs = [], []
    with tarfile.open(tf, "r:gz") as t:
        for m in t:
            if not m.isfile() or not m.name.endswith(".png"):
                continue
            im = Image.open(io.BytesIO(t.extractfile(m).read())).convert("L").resize((R, R), Image.BILINEAR)
            names.append(os.path.basename(m.name)); imgs.append(np.asarray(im, np.uint8))
    np.savez(out + ".tmp.npz", names=np.array(names), x=np.stack(imgs))
    os.replace(out + ".tmp.npz", out)
    return tf, len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--arch", default="densenet121")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--no-weights", action="store_true", help="smoke test with a randomly initialised backbone (no weight download)")
    a = ap.parse_args()
    D = os.path.expanduser(a.dir)
    cache = os.path.join(D, "_cache224"); os.makedirs(cache, exist_ok=True)

    jobs = [(tf, os.path.join(cache, os.path.basename(tf) + ".npz")) for tf in sorted(glob.glob(os.path.join(D, "images_*.tar.gz")))]
    if not jobs and not glob.glob(os.path.join(cache, "*.npz")):
        raise SystemExit("no images_*.tar.gz archives found")
    t0 = time.time()
    with Pool(a.workers) as p:
        for tf, n in p.imap_unordered(decode_archive, jobs):
            print(f"[stage 1] {os.path.basename(tf)} {'skipped' if n < 0 else str(n) + ' images'}  ({time.time() - t0:.0f}s)", flush=True)

    lab, pid = {}, {}
    with open(os.path.join(D, "Data_Entry_2017_v2020.csv")) as fh:
        for r in csv.DictReader(fh):
            f = r["Image Index"]; lab[f] = 0 if r["Finding Labels"].strip() == "No Finding" else 1; pid[f] = int(r["Patient ID"])
    test = set(open(os.path.join(D, "test_list.txt")).read().split())

    import torch, torchvision
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    if a.arch == "densenet121":
        m = torchvision.models.densenet121(weights=None if a.no_weights else "IMAGENET1K_V1")
        body = lambda x: torch.nn.functional.adaptive_avg_pool2d(torch.relu(m.features(x)), 1).flatten(1)
    elif a.arch == "resnet50":
        m = torchvision.models.resnet50(weights=None if a.no_weights else "IMAGENET1K_V2")
        m.fc = torch.nn.Identity(); body = m
    else:
        raise SystemExit("--arch must be densenet121 or resnet50")
    m = m.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    names, feats = [], []
    t0 = time.time()
    for c in sorted(glob.glob(os.path.join(cache, "*.npz"))):
        d = np.load(c); x = d["x"]; names += d["names"].tolist()
        with torch.no_grad():
            for i in range(0, len(x), a.batch):
                b = torch.from_numpy(x[i:i + a.batch]).to(dev).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
                feats.append(body((b - mean) / std).float().cpu().numpy())
        print(f"[stage 2] {os.path.basename(c)} done, total {len(names)} images  ({time.time() - t0:.0f}s, {dev})", flush=True)
    F = np.concatenate(feats).astype(np.float32)

    store = {"arch": np.array(a.arch)}
    for sp, sel in [("train", lambda n: n not in test), ("test", lambda n: n in test)]:
        idx = [i for i, n in enumerate(names) if n in lab and sel(n)]
        store[f"{sp}_x"] = F[idx]
        store[f"{sp}_y"] = np.array([lab[names[i]] for i in idx], np.int64)
        store[f"{sp}_pid"] = np.array([pid[names[i]] for i in idx], np.int64)
        store[f"{sp}_names"] = np.array([names[i] for i in idx])
        print(f"{sp}: images {len(idx)} patients {len(set(store[f'{sp}_pid'].tolist()))} abnormal rate {store[f'{sp}_y'].mean():.3f}")
    out = os.path.join(D, f"feat_{a.arch}.npz")
    np.savez(out, **store)
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    open(out + ".sha256", "w").write(h + "\n")
    print("saved", out, "sha256", h)


if __name__ == "__main__":
    main()
