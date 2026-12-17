"""PawFund phase 5: regularization grid on the EXACT phase-3 pipeline.

Phase-4 text features FAILED GroupKFold (0.2481 vs phase-3 0.2532) and are NOT used.
Grid (GroupKFold by RescuerID only, first): SVD {20,40} x num_leaves {15,31,63}.
All other LightGBM params, seed, CV splits and in-fold preprocessing identical to
baseline_phase3.py. SVD=40/num_leaves=63 is the phase-3 config (replication check).

Selection-bias honesty: ALL 6 grid results are reported, not just the best.
Best-of-6 on the same CV is optimistic; it is only promoted (StratifiedKFold run +
demo claim update) if best QWK rounding > 0.2582 (= phase3 0.2532 + 0.005).
CPU only. No join/submit/publish/scraping/photo download.
"""
import json, zipfile
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import OneHotEncoder
import lightgbm as lgb

PHASE3_QWK = 0.2532
GATE = 0.2582  # phase3 + 0.005


def qwk_rounding(y, oof):
    pred = np.clip(np.round(oof), 0, 4).astype(int)
    return float(cohen_kappa_score(y, pred, weights="quadratic"))


# ---------- data: identical to phase 3 ----------
z = zipfile.ZipFile("data/adoption_train.csv.zip")
df = pd.read_csv(z.open("train.csv"))
rows_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
y = df["AdoptionSpeed"].astype(int).values
groups = df["RescuerID"].astype(str).values
cat = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
       "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "State"]
num = ["Age", "Quantity", "Fee", "VideoAmt", "PhotoAmt"]
desc = df["Description"].fillna("").astype(str)
tab = df[cat + num].copy()
for c in cat:
    tab[c] = tab[c].fillna("NA").astype(str)
tab["desc_len"] = desc.str.len()
tab["desc_words"] = desc.str.split().str.len().fillna(0)
tab["has_name"] = df["Name"].fillna("").astype(str).str.strip().ne("").astype(int)
num_all = num + ["desc_len", "desc_words", "has_name"]

SVD_GRID = [20, 40]
LEAVES_GRID = [15, 31, 63]


def fold_features(tr, va, svd_components_list):
    """In-fold preprocessing exactly as phase 3; tabular+TFIDF fit once per fold,
    SVD fit per component count. Returns {n_components: (Xtr, Xva)}."""
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", SimpleImputer(strategy="median"), num_all),
    ])
    Xtr_tab = pre.fit_transform(tab.iloc[tr])
    Xva_tab = pre.transform(tab.iloc[va])
    if hasattr(Xtr_tab, "toarray"):
        Xtr_tab, Xva_tab = Xtr_tab.toarray(), Xva_tab.toarray()
    tf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
    Ttr = tf.fit_transform(desc.iloc[tr])
    Tva = tf.transform(desc.iloc[va])
    out = {}
    for k in svd_components_list:
        svd = TruncatedSVD(k, random_state=42)
        out[k] = (np.hstack([Xtr_tab, svd.fit_transform(Ttr)]),
                  np.hstack([Xva_tab, svd.transform(Tva)]))
    return out


def fit_predict(Xtr, ytr, Xva, num_leaves):
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=num_leaves,
                          subsample=0.9, colsample_bytree=0.8, random_state=42, verbose=-1)
    m.fit(Xtr, ytr)
    return m.predict(Xva)


def run_grid(splits):
    oofs = {(k, leaves): np.zeros(len(df)) for k in SVD_GRID for leaves in LEAVES_GRID}
    for fold, (tr, va) in enumerate(splits):
        feats = fold_features(tr, va, SVD_GRID)
        for k in SVD_GRID:
            Xtr, Xva = feats[k]
            for leaves in LEAVES_GRID:
                oofs[(k, leaves)][va] = fit_predict(Xtr, y[tr], Xva, leaves)
                print(f"fold {fold} svd={k} leaves={leaves} done", flush=True)
    return oofs


def run_single(splits, k, leaves):
    oof = np.zeros(len(df))
    for fold, (tr, va) in enumerate(splits):
        Xtr, Xva = fold_features(tr, va, [k])[k]
        oof[va] = fit_predict(Xtr, y[tr], Xva, leaves)
        print(f"stratified fold {fold} svd={k} leaves={leaves} done", flush=True)
    return oof


# ---------- GroupKFold grid ----------
group_splits = list(GroupKFold(5).split(tab, y, groups))
oofs = run_grid(group_splits)

grid = []
for k in SVD_GRID:
    for leaves in LEAVES_GRID:
        raw = qwk_rounding(y, oofs[(k, leaves)])
        grid.append({
            "svd_components": k,
            "num_leaves": leaves,
            "is_phase3_config": bool(k == 40 and leaves == 63),
            "qwk_rounding": round(raw, 4),
            "qwk_rounding_raw": round(raw, 6),
            "delta_vs_phase3_0.2532": round(raw - PHASE3_QWK, 4),
        })
        print(grid[-1], flush=True)

best = max(grid, key=lambda g: g["qwk_rounding_raw"])
best_key = (best["svd_components"], best["num_leaves"])
np.save("oof_phase5_best_groupkfold_rescuer.npy", oofs[best_key])
np.save("oof_phase5_y.npy", y)

# verify recomputation from saved OOF
recheck = qwk_rounding(np.load("oof_phase5_y.npy"),
                       np.load("oof_phase5_best_groupkfold_rescuer.npy"))
assert round(recheck, 6) == best["qwk_rounding_raw"], (recheck, best)

results = {
    "phase": 5,
    "base_pipeline": "phase3 exact (no phase4 features)",
    "cv": "GroupKFold(5) by RescuerID, same splits as phase3",
    "rows_before_dedup": int(rows_before),
    "rows_after_dedup": int(len(df)),
    "n_rescuers": int(len(np.unique(groups))),
    "lightgbm_fixed_params": {"n_estimators": 600, "learning_rate": 0.05,
                              "subsample": 0.9, "colsample_bytree": 0.8,
                              "random_state": 42},
    "tfidf": {"max_features": 8000, "ngram_range": [1, 2], "sublinear_tf": True},
    "phase3_groupkfold_qwk_rounding": PHASE3_QWK,
    "gate_best_gt": GATE,
    "grid_groupkfold_rescuer": grid,
    "best_config": {"svd_components": best["svd_components"],
                    "num_leaves": best["num_leaves"],
                    "qwk_rounding": best["qwk_rounding"],
                    "qwk_rounding_raw": best["qwk_rounding_raw"],
                    "oof_file": "oof_phase5_best_groupkfold_rescuer.npy",
                    "y_file": "oof_phase5_y.npy",
                    "recomputed_from_saved_oof_raw": round(float(recheck), 6)},
    "selection_bias_note": ("best-of-6 selected on the same GroupKFold CV; "
                            "its QWK is optimistic vs a fresh holdout. All 6 reported."),
}

# ---------- conditional StratifiedKFold for best config ----------
if best["qwk_rounding_raw"] > GATE:
    strat_splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(tab, y))
    oof_s = run_single(strat_splits, best["svd_components"], best["num_leaves"])
    np.save("oof_phase5_best_stratifiedkfold.npy", oof_s)
    raw_s = qwk_rounding(y, oof_s)
    recheck_s = qwk_rounding(np.load("oof_phase5_y.npy"),
                             np.load("oof_phase5_best_stratifiedkfold.npy"))
    assert round(recheck_s, 6) == round(raw_s, 6)
    results["best_config_stratifiedkfold"] = {
        "cv": "StratifiedKFold(5, shuffle=True, random_state=42), same as phase3",
        "qwk_rounding": round(raw_s, 4),
        "qwk_rounding_raw": round(raw_s, 6),
        "phase3_stratified_qwk_rounding": 0.3465,
        "oof_file": "oof_phase5_best_stratifiedkfold.npy",
        "recomputed_from_saved_oof_raw": round(float(recheck_s), 6),
    }
    results["gate_passed"] = True
else:
    results["gate_passed"] = False
    results["stratified_note"] = ("best grid QWK <= 0.2582 gate; StratifiedKFold not run, "
                                  "demo claims untouched")

json.dump(results, open("baseline_results_phase5.json", "w"), indent=2)
print(json.dumps(results, indent=2))
