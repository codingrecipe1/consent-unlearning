import csv, glob, io, os, sys, tarfile
import numpy as np
from PIL import Image

D = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/data/chestxray14")
R = 64
lab, pid = {}, {}
with open(os.path.join(D, "Data_Entry_2017_v2020.csv")) as fh:
    for r in csv.DictReader(fh):
        f = r["Image Index"]; lab[f] = 0 if r["Finding Labels"].strip() == "No Finding" else 1; pid[f] = int(r["Patient ID"])
test = set(open(os.path.join(D, "test_list.txt")).read().split())
trainval = set(open(os.path.join(D, "train_val_list.txt")).read().split())

cache = os.path.join(D, "_cache"); os.makedirs(cache, exist_ok=True)
for tf in sorted(glob.glob(os.path.join(D, "images_*.tar.gz"))):
    out = os.path.join(cache, os.path.basename(tf) + ".npz")
    if os.path.exists(out):
        print("skip", tf); continue
    names, imgs = [], []
    with tarfile.open(tf, "r:gz") as t:
        for m in t:
            if not m.isfile() or not m.name.endswith(".png"):
                continue
            n = os.path.basename(m.name)
            im = Image.open(io.BytesIO(t.extractfile(m).read())).convert("L").resize((R, R), Image.BOX)
            names.append(n); imgs.append(np.asarray(im, np.uint8))
    np.savez(out, names=np.array(names), x=np.stack(imgs))
    print(tf, len(names), flush=True)

names, xs = [], []
for c in sorted(glob.glob(os.path.join(cache, "*.npz"))):
    d = np.load(c); names += d["names"].tolist(); xs.append(d["x"])
x = np.concatenate(xs)
store = {}
for sp, keep in [("train", trainval), ("test", test)]:
    idx = [i for i, n in enumerate(names) if n in keep]
    store[f"{sp}_images"] = x[idx]
    store[f"{sp}_labels"] = np.array([lab[names[i]] for i in idx], np.int64)
    store[f"{sp}_pid"] = np.array([pid[names[i]] for i in idx], np.int64)
    print(sp, "images", len(idx), "patients", len(set(store[f"{sp}_pid"].tolist())), "abnormal rate", round(store[f"{sp}_labels"].mean(), 3))
np.savez_compressed(os.path.join(D, "cxr64.npz"), **store)
print("saved", os.path.join(D, "cxr64.npz"))
