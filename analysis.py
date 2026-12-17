"""Compute all analyses for the AD gut-microbiome report and write data.json.
Usage: python analysis.py <path-to>/data/phyloseq/AD data.json
"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, kruskal
from scipy.spatial.distance import pdist, squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, accuracy_score

SRC = sys.argv[1]
OUT = sys.argv[2]
SEED = 20261217
rng = np.random.default_rng(SEED)

otu = pd.read_csv(f"{SRC}/otu_table.tsv", sep="\t", index_col=0)
tax = pd.read_csv(f"{SRC}/taxonomy.tsv", sep="\t", index_col=0).loc[otu.index]
sd = pd.read_csv(f"{SRC}/sample_data_public.tsv", sep="\t", index_col=0).loc[otu.columns]
groups = sd["Group"].values  # 'PD' / 'Control'
site = sd["Sex"].fillna("NA").values  # stratum: sex
age = sd["Age"].astype(float).values
subj = sd["SubjectID"].values
n = len(groups)
isPD = groups == "AD"  # case flag (name kept)

def r(x, k=4):
    return float(round(float(x), k))

def mwu(a, b):
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)

def bh(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p)
    q = np.empty(m); prev = 1.0
    for i, idx in enumerate(o[::-1]):
        rank = m - i
        prev = min(prev, p[idx] * m / rank); q[idx] = prev
    return q

# ---------------- rarefaction ----------------
depth = otu.sum().values
RARE = int(np.floor(depth.min() / 1000) * 1000)
counts = otu.values.astype(np.int64)
rare = np.zeros_like(counts)
for j in range(n):
    col = counts[:, j]
    rare[:, j] = rng.multivariate_hypergeometric(col, RARE)

# ---------------- alpha ----------------
def chao1(x):
    x = x[x > 0]; S = len(x); f1 = (x == 1).sum(); f2 = (x == 2).sum()
    return S + f1 * (f1 - 1) / (2 * (f2 + 1))

def ace(x, rare_thr=10):
    x = x[x > 0]
    s_abund = (x > rare_thr).sum(); xr = x[x <= rare_thr]
    s_rare = len(xr); n_rare = xr.sum(); f1 = (xr == 1).sum()
    if n_rare == 0 or n_rare == f1:
        return float(len(x))
    c = 1 - f1 / n_rare
    gamma = max(s_rare / c * sum(i * (i - 1) * (xr == i).sum() for i in range(1, rare_thr + 1)) / (n_rare * (n_rare - 1)) - 1, 0)
    return s_abund + s_rare / c + f1 / c * gamma

alpha = {"Observed": [], "Shannon": [], "Simpson": [], "Chao1": [], "ACE": [], "Pielou": []}
for j in range(n):
    x = rare[:, j]; p = x[x > 0] / x.sum()
    H = -(p * np.log(p)).sum(); S = (x > 0).sum()
    alpha["Observed"].append(int(S)); alpha["Shannon"].append(r(H, 3))
    alpha["Simpson"].append(r(1 - (p ** 2).sum(), 4)); alpha["Chao1"].append(r(chao1(x), 1))
    alpha["ACE"].append(r(ace(x), 1)); alpha["Pielou"].append(r(H / np.log(S), 4))
alpha_stats = {}
for k, v in alpha.items():
    v = np.array(v); a, b = v[~isPD], v[isPD]
    alpha_stats[k] = {"ctrl_mean": r(a.mean(), 3), "ctrl_sd": r(a.std(ddof=1), 3), "ctrl_median": r(np.median(a), 3),
                      "pd_mean": r(b.mean(), 3), "pd_sd": r(b.std(ddof=1), 3), "pd_median": r(np.median(b), 3),
                      "p": mwu(a, b)}

# ---------------- beta ----------------
_gen = tax["Genus"].fillna("Unclassified").astype(str).values
rare_g = pd.DataFrame(rare).groupby(_gen).sum().values  # genus-level rarefied counts
rel_rare = rare_g / RARE
D_bray = squareform(pdist(rel_rare.T, "braycurtis"))
D_jac = squareform(pdist((rare_g.T > 0), "jaccard"))

def pcoa(D, k=3):
    m = D.shape[0]; A = -0.5 * D ** 2; J = np.eye(m) - 1 / m
    B = J @ A @ J; w, V = np.linalg.eigh(B); o = np.argsort(w)[::-1]; w, V = w[o], V[:, o]
    pos = w[w > 0]
    coords = V[:, :k] * np.sqrt(np.maximum(w[:k], 0))
    return coords, (w[:k] / pos.sum()).tolist()

def permanova(D, lab, perms=999):
    m = len(lab); D2 = D ** 2; sst = D2[np.triu_indices(m, 1)].sum() / m
    def ssw(l):
        s = 0
        for g in np.unique(l):
            idx = np.where(l == g)[0]; sub = D2[np.ix_(idx, idx)]
            s += sub[np.triu_indices(len(idx), 1)].sum() / len(idx)
        return s
    k = len(np.unique(lab))
    def F(l):
        w = ssw(l); return ((sst - w) / (k - 1)) / (w / (m - k)), (sst - w) / sst
    F0, R2 = F(lab); cnt = 0
    for _ in range(perms):
        if F(rng.permutation(lab))[0] >= F0: cnt += 1
    return {"F": r(F0, 3), "R2": r(R2, 4), "p": (cnt + 1) / (perms + 1), "perms": perms}

def within_between(D, lab):
    iu = np.triu_indices(len(lab), 1); same = lab[iu[0]] == lab[iu[1]]
    d = D[iu]
    a = lab[iu[0]]
    return {"within_ctrl": r(d[same & (a == "Control")].mean()), "within_pd": r(d[same & (a == "AD")].mean()),
            "between": r(d[~same].mean())}

def dispersion(D, lab):
    """distance to group centroid in full PCoA space (betadisper-like)."""
    coords, _ = pcoa(D, k=D.shape[0])
    out = np.zeros(len(lab))
    for g in np.unique(lab):
        idx = lab == g; c = coords[idx].mean(0); out[idx] = np.sqrt(((coords[idx] - c) ** 2).sum(1))
    return out

beta = {}
for name, D in [("Bray-Curtis", D_bray), ("Jaccard", D_jac)]:
    coords, ev = pcoa(D)
    disp = dispersion(D, groups)
    beta[name] = {"coords": [[r(c, 4) for c in row] for row in coords], "explained": [r(e, 4) for e in ev],
                  "permanova_group": permanova(D, groups), "permanova_site": permanova(D, site),
                  "dist": within_between(D, groups),
                  "disp_p": mwu(disp[~isPD], disp[isPD]),
                  "disp_ctrl": r(disp[~isPD].mean()), "disp_pd": r(disp[isPD].mean())}

# ---------------- taxonomy ----------------
relabs = otu / otu.sum()  # full-depth relative abundance for composition
levels = ["Phylum", "Class", "Order", "Family", "Genus"]
def clean(s):
    s = str(s)
    return "Unclassified" if s in ("nan", "unidentified", "", "None") else s
tax_c = tax[levels].map(clean)
level_tables = {}
taxonomy = {}
for lv in levels:
    t = relabs.groupby(tax_c[lv].values).sum() * 100  # taxa x samples, percent
    level_tables[lv] = t
    mc = t.loc[:, ~isPD].mean(1); mp = t.loc[:, isPD].mean(1)
    order = (mc + mp).sort_values(ascending=False).index
    taxonomy[lv] = [{"name": nm, "ctrl": r(mc[nm], 4), "pd": r(mp[nm], 4), "prev": r((t.loc[nm] > 0).mean(), 3)}
                    for nm in order[:60]]

# per-sample genus composition (top 15 genera overall + Other)
G = level_tables["Genus"]
top15 = [x for x in G.mean(1).sort_values(ascending=False).index if x != "Unclassified"][:15]
comp = {"genera": top15, "samples": []}
for j, s in enumerate(G.columns):
    vals = [r(G.loc[g, s], 2) for g in top15]
    comp["samples"].append(vals)

# sunburst: phylum > family > genus (mean per group)
sun = {}
key = tax_c["Phylum"] + "|" + tax_c["Family"] + "|" + tax_c["Genus"]
pfg = relabs.groupby(key.values).sum() * 100
for grp, mask in [("Control", ~isPD), ("PD", isPD)]:
    m = pfg.loc[:, mask].mean(1)
    m = m[m >= 0.1]
    sun[grp] = [[k.split("|")[0], k.split("|")[1], k.split("|")[2], r(v, 3)] for k, v in m.items()]

# F/B ratio (Bacteroidota / Bacillota)
P = level_tables["Phylum"]
bac = P.loc["Bacteroidota"].values; fir = P.loc["Bacillota"].values
bf = bac / np.maximum(fir, 1e-9)
fb_stats = {"ctrl": {"mean": r(bf[~isPD].mean()), "sd": r(bf[~isPD].std(ddof=1)), "median": r(np.median(bf[~isPD]))},
            "pd": {"mean": r(bf[isPD].mean()), "sd": r(bf[isPD].std(ddof=1)), "median": r(np.median(bf[isPD]))},
            "p": mwu(bf[~isPD], bf[isPD])}

# differential abundance, each level, prevalence >= 10%
diff = {}
for lv in levels:
    t = level_tables[lv]; t = t[(t > 0).mean(1) >= 0.10]; t = t.drop(index="Unclassified", errors="ignore")
    rows = []
    for nm in t.index:
        a = t.loc[nm, ~isPD].values; b = t.loc[nm, isPD].values
        rows.append([nm, a.mean(), b.mean(), np.median(a), np.median(b), mwu(a, b)])
    q = bh([x[5] for x in rows])
    diff[lv] = [{"name": x[0], "ctrl": r(x[1], 4), "pd": r(x[2], 4), "ctrl_med": r(x[3], 4), "pd_med": r(x[4], 4),
                 "log2fc": r(np.log2((x[2] + 1e-3) / (x[1] + 1e-3)), 3), "p": x[5], "q": float(qq)}
                for x, qq in zip(rows, q)]
    diff[lv].sort(key=lambda d: d["p"])

# ---------------- machine learning ----------------
Gf = G[(G > 0).mean(1) >= 0.10].drop(index="Unclassified", errors="ignore")
X = Gf.T.values; feat = list(Gf.index); y = isPD.astype(int)
idx = np.arange(n)
tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=42)
rf = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1, class_weight="balanced", min_samples_leaf=2)
rf.fit(X[tr], y[tr])
prob = rf.predict_proba(X[te])[:, 1]; pred = (prob >= 0.5).astype(int)
cm = confusion_matrix(y[te], pred).tolist()
fpr, tpr, _ = roc_curve(y[te], prob)
imp = pd.Series(rf.feature_importances_, index=feat).sort_values(ascending=False)

skf = StratifiedKFold(5, shuffle=True, random_state=42)
cv_auc = []
for a_, b_ in skf.split(X, y):
    m = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1, class_weight="balanced", min_samples_leaf=2).fit(X[a_], y[a_])
    cv_auc.append(roc_auc_score(y[b_], m.predict_proba(X[b_])[:, 1]))

# repeated 5-fold CV (10 repeats)
rep_auc = []
for rep in range(10):
    sk = StratifiedKFold(5, shuffle=True, random_state=100 + rep)
    pp = np.zeros(n)
    for a_, b_ in sk.split(X, y):
        m = RandomForestClassifier(n_estimators=300, random_state=rep, n_jobs=-1, class_weight="balanced", min_samples_leaf=2).fit(X[a_], y[a_])
        pp[b_] = m.predict_proba(X[b_])[:, 1]
    rep_auc.append(roc_auc_score(y, pp))
# label-permutation test of CV AUC
perm_auc = []
prng = np.random.default_rng(7)
for k in range(100):
    yp = prng.permutation(y); sk = StratifiedKFold(5, shuffle=True, random_state=k); pp = np.zeros(n)
    for a_, b_ in sk.split(X, yp):
        m = RandomForestClassifier(n_estimators=150, random_state=k, n_jobs=-1, class_weight="balanced", min_samples_leaf=2).fit(X[a_], yp[a_])
        pp[b_] = m.predict_proba(X[b_])[:, 1]
    perm_auc.append(roc_auc_score(yp, pp))
loso = {"rep_auc": [r(v, 4) for v in rep_auc], "perm_auc": [r(v, 4) for v in perm_auc],
        "perm_p": (sum(v >= np.mean(rep_auc) for v in perm_auc) + 1) / (len(perm_auc) + 1)}
site_tab = pd.crosstab(site, groups)
site_info = [{"site": s, "ctrl": int(site_tab.loc[s, "Control"]), "pd": int(site_tab.loc[s, "AD"])} for s in site_tab.index]
age_info = {"ctrl": [float(v) for v in age[~isPD]], "pd": [float(v) for v in age[isPD]], "p": mwu(age[~isPD], age[isPD])}
from scipy.stats import fisher_exact
sex_p = float(fisher_exact(site_tab[["Control","AD"]].values)[1])

# compact predictor: top-10 features, 100 shallow trees, exported
TOPK = 10
top_feat = list(imp.index[:TOPK]); fi = [feat.index(f) for f in top_feat]
small = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight="balanced", min_samples_leaf=3)
small.fit(X[tr][:, fi], y[tr])
sp = small.predict_proba(X[te][:, fi])[:, 1]
def export(est):
    t = est.tree_
    vals = t.value[:, 0, :]; vals = vals / vals.sum(1, keepdims=True)
    return {"f": t.feature.tolist(), "t": [r(v, 5) for v in t.threshold], "l": t.children_left.tolist(),
            "r": t.children_right.tolist(), "p": [r(v[1], 4) for v in vals]}
trees = [export(e) for e in small.estimators_]
pred_feats = []
for k, f in enumerate(top_feat):
    col = X[:, fi[k]]
    pred_feats.append({"name": f, "ctrl_mean": r(col[~isPD].mean(), 3), "pd_mean": r(col[isPD].mean(), 3),
                       "ctrl_median": r(np.median(col[~isPD]), 3), "pd_median": r(np.median(col[isPD]), 3),
                       "p95": r(np.percentile(col, 97.5), 3), "max": r(col.max(), 3)})
test_samples = [{"id": otu.columns[i], "subj": subj[i], "group": groups[i], "site": site[i],
                 "x": [r(X[i, k], 4) for k in fi], "p_full": r(pf, 4)} for i, pf in zip(te, prob)]

ml = {"n_features": len(feat), "n_train": len(tr), "n_test": len(te),
      "test": {"acc": r(accuracy_score(y[te], pred)), "auc": r(roc_auc_score(y[te], prob)),
               "sens": r(cm[1][1] / (cm[1][0] + cm[1][1])), "spec": r(cm[0][0] / (cm[0][0] + cm[0][1])),
               "cm": cm, "roc": [[r(a, 4), r(b, 4)] for a, b in zip(fpr, tpr)],
               "baseline": r(max(y[te].mean(), 1 - y[te].mean()))},
      "cv_auc": [r(a) for a in cv_auc],
      "importance": [{"name": k, "imp": r(v, 5)} for k, v in imp.head(25).items()],
      "rep": loso, "site_info": site_info, "age": age_info, "sex_p": sex_p,
      "small": {"features": pred_feats, "trees": trees, "auc": r(roc_auc_score(y[te], sp)),
                "acc": r(accuracy_score(y[te], (sp >= .5).astype(int)))},
      "test_samples": test_samples}

data = {"meta": {"n": n, "n_ctrl": int((~isPD).sum()), "n_pd": int(isPD.sum()), "n_otu": int(otu.shape[0]),
                 "n_otu_present": int((otu.sum(1) > 0).sum()), "n_genus": int((G.drop(index='Unclassified', errors='ignore').sum(1) > 0).sum()),
                 "n_phylum": int((P.sum(1) > 0).sum()),
                 "depth_mean": r(depth.mean(), 0), "depth_min": int(depth.min()), "depth_max": int(depth.max()),
                 "rare_depth": RARE, "seed": SEED},
        "samples": {"id": list(otu.columns), "group": list(groups), "site": list(site), "subj": list(subj), "age": [float(v) for v in age],
                    "depth": depth.tolist(), "bf": [r(v, 4) for v in bf]},
        "alpha": alpha, "alpha_stats": alpha_stats, "beta": beta,
        "taxonomy": taxonomy, "composition": comp, "sunburst": sun, "fb": fb_stats, "diff": diff, "ml": ml}
with open(OUT, "w") as f:
    json.dump(data, f, ensure_ascii=False, separators=(",", ":"))

print("rarefy", RARE)
for k, v in alpha_stats.items(): print(k, v["ctrl_mean"], v["pd_mean"], "p=%.3g" % v["p"])
for k, v in beta.items(): print(k, v["explained"], v["permanova_group"], "site", v["permanova_site"], v["dist"], "disp p=%.3g" % v["disp_p"])
print("FB", fb_stats)
print("diff genus top:", [(d["name"], d["log2fc"], "%.2g" % d["q"]) for d in diff["Genus"][:15]])
print("ML test", ml["test"]["acc"], ml["test"]["auc"], ml["test"]["sens"], ml["test"]["spec"], "base", ml["test"]["baseline"], "cv", ml["cv_auc"])
print("REP", np.mean(rep_auc), np.std(rep_auc), "perm", np.mean(perm_auc), loso["perm_p"]); print("age p", age_info["p"], "sex p", sex_p); print("sites", site_info)
print("top imp", list(imp.head(10).items()))
print("small", ml["small"]["auc"], ml["small"]["acc"])
