"""PawFund phase 3: full-data AdoptionSpeed (GroupKFold RescuerID + StratifiedKFold)
and Pawpularity metadata-only baseline. Dedup before CV; all preprocessing in-fold.
No redistribution of raw data; only OOF predictions + metrics saved."""
import json, zipfile
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from sklearn.model_selection import StratifiedKFold, GroupKFold, KFold
from sklearn.preprocessing import OneHotEncoder
import lightgbm as lgb

def qwk(a, b): return cohen_kappa_score(a, b, weights="quadratic")

def opt_thresholds(y, oof):
    def loss(t):
        t = np.sort(t)
        pred = np.digitize(oof, t)
        return -qwk(y, pred)
    r = minimize(loss, [0.5, 1.5, 2.5, 3.5], method="Nelder-Mead")
    return np.sort(r.x)

# ---------- AdoptionSpeed full ----------
z = zipfile.ZipFile("data/adoption_train.csv.zip")
df = pd.read_csv(z.open("train.csv"))
rows_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
y = df["AdoptionSpeed"].astype(int).values
groups = df["RescuerID"].astype(str).values
cat = ["Type","Breed1","Breed2","Gender","Color1","Color2","Color3","MaturitySize",
       "FurLength","Vaccinated","Dewormed","Sterilized","Health","State"]
num = ["Age","Quantity","Fee","VideoAmt","PhotoAmt"]
desc = df["Description"].fillna("").astype(str)
tab = df[cat + num].copy()
for c in cat: tab[c] = tab[c].fillna("NA").astype(str)
tab["desc_len"] = desc.str.len()
tab["desc_words"] = desc.str.split().str.len().fillna(0)
tab["has_name"] = df["Name"].fillna("").astype(str).str.strip().ne("").astype(int)
num_all = num + ["desc_len", "desc_words", "has_name"]

def run_cv(splits):
    oof = np.zeros(len(df))
    for tr, va in splits:
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
            ("num", SimpleImputer(strategy="median"), num_all),
        ])
        Xtr = pre.fit_transform(tab.iloc[tr]); Xva = pre.transform(tab.iloc[va])
        if hasattr(Xtr, "toarray"): Xtr, Xva = Xtr.toarray(), Xva.toarray()
        tf = TfidfVectorizer(max_features=8000, ngram_range=(1,2), sublinear_tf=True)
        Ttr = tf.fit_transform(desc.iloc[tr]); Tva = tf.transform(desc.iloc[va])
        svd = TruncatedSVD(40, random_state=42)
        Xtr = np.hstack([Xtr, svd.fit_transform(Ttr)])
        Xva = np.hstack([Xva, svd.transform(Tva)])
        m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63,
                              subsample=0.9, colsample_bytree=0.8, random_state=42, verbose=-1)
        m.fit(Xtr, y[tr])
        oof[va] = m.predict(Xva)
    return oof

results = {"adoption": {"rows_before_dedup": int(rows_before), "rows_after_dedup": int(len(df)),
                        "n_rescuers": int(len(np.unique(groups))),
                        "target_dist": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}}}
for name, splits in [
    ("groupkfold_rescuer", list(GroupKFold(5).split(tab, y, groups))),
    ("stratifiedkfold", list(StratifiedKFold(5, shuffle=True, random_state=42).split(tab, y))),
]:
    oof = run_cv(splits)
    np.save(f"oof_phase3_{name}.npy", oof)
    pred_round = np.clip(np.round(oof), 0, 4).astype(int)
    th = opt_thresholds(y, oof)
    pred_th = np.digitize(oof, th)
    results["adoption"][name] = {
        "qwk_rounding": round(float(qwk(y, pred_round)), 4),
        "qwk_threshold_oof": round(float(qwk(y, pred_th)), 4),
        "thresholds": [round(float(t), 4) for t in th],
        "note": "threshold tuned on OOF, slightly optimistic",
    }
    print(name, results["adoption"][name])
np.save("oof_phase3_y.npy", y)

# ---------- Pawpularity metadata-only ----------
p = pd.read_csv("data/pawpularity_train.csv")
p_before = len(p)
p = p.drop_duplicates().reset_index(drop=True)
feats = [c for c in p.columns if c not in ("Id", "Pawpularity")]
X, yp = p[feats].astype(float).values, p["Pawpularity"].astype(float).values
oof = np.zeros(len(p))
for tr, va in KFold(5, shuffle=True, random_state=42).split(X):
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                          subsample=0.9, colsample_bytree=0.9, random_state=42, verbose=-1)
    m.fit(X[tr], yp[tr]); oof[va] = m.predict(X[va])
np.save("oof_phase3_pawpularity.npy", oof); np.save("oof_phase3_pawpularity_y.npy", yp)
rmse = float(np.sqrt(mean_squared_error(yp, oof)))
base = float(np.sqrt(mean_squared_error(yp, np.full_like(yp, yp.mean()))))
results["pawpularity_metadata_only"] = {
    "rows_before_dedup": int(p_before), "rows_after_dedup": int(len(p)),
    "features": feats, "cv": "KFold5 seed42", "rmse": round(rmse, 4),
    "rmse_mean_baseline": round(base, 4),
    "note": "metadata only, no photos; honest weak-signal baseline",
}
print(results["pawpularity_metadata_only"])
json.dump(results, open("baseline_results_phase3.json", "w"), indent=2)
print(json.dumps(results, indent=2))
