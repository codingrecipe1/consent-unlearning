import json, os, glob, sys
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import norm

D = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT_FILE = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "summary.json")
J = lambda f: json.load(open(os.path.join(D, f)))
N = {}
r3 = lambda x: float(np.round(x, 3))

ft = J("res_feat_ft.json"); m = ft["meta"]; fl = J("finetune_log.json")
N["ft_meta"] = {k: m[k] for k in ["n_train_images", "n_train_patients", "n_holdout_images", "n_val_images", "n_test_images",
                                  "n_reference_cohort_images", "max_epochs", "patience", "hidden", "feature_dim",
                                  "E3_forget_patients", "E3_forget_images", "E3_eval_per_class"]}
N["finetune"] = {"ref_images": fl["ref_images"], "ref_patients": fl["ref_patients"], "best_epoch": fl["best_epoch"],
                 "best_val_auc": r3(fl["best_val_auc"]), "epochs": len(fl["epochs"])}
S_list = sorted({r["S"] for r in ft["E1E2"].values()})
E1 = {}
for S in S_list:
    rs = [ft["E1E2"][f"S{S}_seed{s}"] for s in range(3)]
    g = lambda f: [f(r) for r in rs]
    E1[S] = {"auc": r3(np.mean(g(lambda r: r["auc"]))), "auc_sd": r3(np.std(g(lambda r: r["auc"]))),
             "auc_lo": r3(np.mean(g(lambda r: r["auc_ci"][0]))), "auc_hi": r3(np.mean(g(lambda r: r["auc_ci"][1]))),
             "auprc": r3(np.mean(g(lambda r: r["auprc"]))),
             "sens": r3(np.mean(g(lambda r: r["operating_point"]["sensitivity"]))),
             "spec": r3(np.mean(g(lambda r: r["operating_point"]["specificity"]))),
             "ppv": r3(np.mean(g(lambda r: r["operating_point"]["precision"]))),
             "npv": r3(np.mean(g(lambda r: r["operating_point"]["npv"]))),
             "bal": r3(np.mean(g(lambda r: r["operating_point"]["balanced_acc"]))),
             "full_sec": float(np.round(np.mean(g(lambda r: r["full_sec"])), 1)),
             "t1_sec": float(np.round(np.mean(g(lambda r: r["E2"]["1"]["sec"])), 2)),
             "t1_pct": float(np.round(100 * np.mean(g(lambda r: r["E2"]["1"]["sec"])) / np.mean(g(lambda r: r["full_sec"])), 1)),
             "sh10": float(np.round(np.mean(g(lambda r: r["E2"]["10"]["shards"])), 1)),
             "sh100": float(np.round(np.mean(g(lambda r: r["E2"]["100"]["shards"])), 1)),
             "repro": int(sum(g(lambda r: r["repro"]))), "repro_n": 3,
             "shard_img_min": rs[0]["shard_images"]["min"], "shard_img_max": rs[0]["shard_images"]["max"],
             "shard_img_cv_pct": float(np.round(100 * rs[0]["shard_images"]["cv"], 1)),
             "shard_pat_min": rs[0]["shard_patients"]["min"], "shard_pat_max": rs[0]["shard_patients"]["max"],
             "proof_len": rs[0]["proof_len"],
             "exp_sh10": float(np.round(S * (1 - (1 - 1 / S) ** 10), 1)), "exp_sh100": float(np.round(S * (1 - (1 - 1 / S) ** 100), 1))}
N["E1"] = {str(k): v for k, v in E1.items()}
N["repro_total"] = sum(v["repro"] for v in E1.values()); N["repro_runs"] = 3 * len(E1)

rng = np.random.default_rng(0)
diff = {}
for S in [s for s in S_list if s != 1]:
    pooled, point = [], []
    for seed in range(3):
        a = np.load(os.path.join(D, f"res_feat_ft.json.pred_S1_seed{seed}.npz")); b = np.load(os.path.join(D, f"res_feat_ft.json.pred_S{S}_seed{seed}.npz"))
        y = a["y_test"]; pa, pb = a["p_test"], b["p_test"]
        point.append(roc_auc_score(y, pb) - roc_auc_score(y, pa))
        for _ in range(500):
            i = rng.integers(0, len(y), len(y))
            pooled.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    pooled = np.array(pooled)
    p = 2 * min((pooled <= 0).mean(), (pooled >= 0).mean())
    diff[str(S)] = {"d": r3(np.mean(point)), "lo": r3(np.percentile(pooled, 2.5)), "hi": r3(np.percentile(pooled, 97.5)),
                    "p": float(max(p, 1 / len(pooled)))}
N["auc_diff_vs_S1"] = diff
N["test_pos_rate"] = r3(float(np.load(os.path.join(D, "res_feat_ft.json.pred_S1_seed0.npz"))["y_test"].mean()))
N["val_pos_rate"] = r3(float(np.load(os.path.join(D, "res_feat_ft.json.pred_S1_seed0.npz"))["y_val"].mean()))

METHODS = ["before", "delete_only", "sisa_exact", "finetune", "grad_ascent", "neggrad_plus", "scrub"]


def e3(res, prefix):
    out = {}
    for S in ["1", "10"]:
        out[S] = {}
        for mth in METHODS:
            rs = [res["E3"][f"S{S}_seed{s}"][mth] for s in range(3)]
            pooled = []
            for s in range(3):
                z = np.load(os.path.join(D, f"{prefix}.e3_S{S}_seed{s}.npz")); lab = z["lab"]; sh = z["shadow"]
                mu, sd = sh.mean(0), sh.std(0) + 1e-6; sc = norm.logcdf((z[mth] - mu) / sd)
                rr = np.random.default_rng(10 + s)
                for _ in range(300):
                    i = rr.integers(0, len(lab), len(lab))
                    if lab[i].min() != lab[i].max():
                        pooled.append(roc_auc_score(lab[i], sc[i]))
            out[S][mth] = {"lira": r3(np.mean([r["lira"]["auc"] for r in rs])), "lira_sd": r3(np.std([r["lira"]["auc"] for r in rs])),
                           "lira_lo": r3(np.percentile(pooled, 2.5)), "lira_hi": r3(np.percentile(pooled, 97.5)),
                           "tpr1": float(np.round(100 * np.mean([r["lira"]["tpr@1%"] for r in rs]), 1)),
                           "test_auc": r3(np.mean([r["test_auc"] for r in rs])),
                           "forget_acc": float(np.round(100 * np.mean([r["forget_acc"] for r in rs]), 1)),
                           "sec": float(np.round(np.mean([r["sec"] for r in rs]), 2)),
                           "verif": int(sum(1 for r in rs if r["verifiable"])), "n": 3}
    return out


fe = J("res_feat.json")
N["E3_practical"] = e3(ft, "res_feat_ft.json")
N["E3_stress"] = e3(fe, "res_feat.json")
N["stress_meta"] = {k: fe["meta"][k] for k in ["n_train_images", "n_train_patients", "epochs", "E3_forget_patients", "E3_forget_images", "E3_eval_per_class"]}

cx = J("res_cxr.json"); N["cnn"] = {}
for S, v in cx["results"].items():
    rs = v["runs"]
    N["cnn"][S] = {"auc": r3(np.mean([r["auc"] for r in rs])), "full_sec": float(np.round(np.mean([r["full_sec"] for r in rs]), 0)),
                   "t1_sec": float(np.round(np.mean([r["E2"]["1"]["sec"] for r in rs]), 0)),
                   "t1_pct": float(np.round(100 * np.mean([r["E2"]["1"]["sec"] for r in rs]) / np.mean([r["full_sec"] for r in rs]), 1)),
                   "sh10": float(np.round(np.mean([r["E2"]["10"]["shards"] for r in rs]), 1)),
                   "repro": int(sum(r["reproducible"] for r in rs)), "cv_pct": float(np.round(100 * v["shard_images"]["cv"], 1))}
N["cnn_meta"] = {"n_train_images": cx["n_train_images"], "n_train_patients": cx["n_train_patients"], "epochs": cx["epochs"],
                 "img_per_pat_max": cx["images_per_patient"]["max"], "img_per_pat_mean": float(np.round(cx["images_per_patient"]["mean"], 1))}

N["medmnist"] = {}
for f, nm in [("res_pneumonia.json", "pneumonia"), ("res_blood.json", "blood")]:
    d = J(f)["datasets"]; r = d[list(d)[0]]; N["medmnist"][nm] = {"n_train": r["n_train"], "n_test": r["n_test"]}
    for S in ["1", "5", "10", "20"]:
        e1, e2 = r["E1"][S], r["E2"][S]
        N["medmnist"][nm][S] = {"acc": float(np.round(100 * e1["acc"][0], 1)), "auc": r3(e1["auc"][0]),
                                "full_sec": float(np.round(e1["train_sec"][0], 1)),
                                "t1_pct": float(np.round(100 * e2["1"]["sec"][0] / e2["1"]["full_sec"][0], 1)),
                                "repro": float(r["E3"][S]["reproducible"][0])}

for nn_ in [4708, 11959, 17647]:
    g = json.load(open(os.path.join(D, f"medconsent_gas_N{nn_}_S10.json")))
    gg = g["gas"]
    N[f"gas_{nn_}"] = {"commit_shard": gg["commitShard_per_shard"], "commit_all": gg["commitShard_all"], "register": gg["registerModel"],
                       "withdraw": gg["withdrawConsent"], "proof": gg["proof_length"], "record1": gg["recordUnlearning_1"],
                       "record10": gg["recordUnlearning_10_batch"], "valid_est": gg["isModelValid_view_estimate"],
                       "pp_one": gg["per_patient_register_1"], "pp_all": gg["per_patient_register_N"], "pp_withdraw": gg["per_patient_withdraw_1"],
                       "ratio_pct": float(np.round(100 * gg["commitShard_all"] / gg["per_patient_register_N"], 2)),
                       "checks": sum(1 for c in g["checks"] if c[1]), "checks_n": len(g["checks"])}
ab = J("absence_N17647_S10.json")
N["absence"] = {"cases": sum(1 for c in ab["cases"] if c[1]), "cases_n": len(ab["cases"]),
                "ms": {k: float(np.round(v["ms"], 1)) for k, v in ab["timing"].items()},
                "leaves": {k: v["leaves"] for k, v in ab["timing"].items()}}
sm = J("sim_withdrawals.json")
N["sim"] = {"window_h": sm["window_h"], "deadline_h": sm["deadline_h"], "years": sm["years"], "N": sm["N"],
            "res": {k: {"imm": float(np.round(v["immediate_fte"], 1)), "bat": float(np.round(v["batched_fte"], 1)),
                        "delay": float(np.round(v["batched_mean_delay_h"], 1)), "maxdelay": float(np.round(v["batched_max_delay_h"], 1)),
                        "n": float(np.round(v["withdrawals_per_year"], 0))} for k, v in sm["results"].items()}}
json.dump(N, open(OUT_FILE, "w"), indent=1)
print("saved", OUT_FILE)
