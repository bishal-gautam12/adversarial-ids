"""
audit_unsw.py — what the original UNSW-NB15 files contain, before any split,
schema or model is built on them.

Reads the four headerless files UNSW-NB15_1.csv ... _4.csv one at a time with
src.data_loaders.read_unsw_raw_file (blank cells kept as NaN) and reports:

  1. files       rows, time span, labels and attack categories per file
  2. periods     capture periods (gaps of more than an hour in Stime) and
                 the attack categories in each
  3. blanks      where ct_flw_http_mthd, is_ftp_login and ct_ftp_cmd are blank
                 (per period, per service) and what the filled-in cells hold
  4. duplicates  rows with identical features (identifiers and times
                 excluded, blanks counted as 0): within each class, across
                 classes (conflicting labels) and across periods
  5. formulas    which features are functions of others (candidates for the
                 derived tier), on every row
  6. shortcuts   how well each feature alone separates attacks from normal
                 traffic (one-split tree, balanced accuracy, on a 10% sample)
  7. splits      attack categories, and the share of test rows whose features
                 also occur in training, for three candidate splits

    python experiments/audit_unsw.py      # about 10 min; -> results/unsw_nb15/audit.json
"""
import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.data_loaders import (UNSW_BLANKABLE, UNSW_CATEGORICAL, UNSW_COLUMNS, UNSW_ID_COLUMNS,
                              read_unsw_raw_file, unsw_raw_files)

RAW = "data/raw/unsw_nb15"
OUT = "results/unsw_nb15/audit.json"
GAP_S = 3600
SAMPLE_FRAC, SEED = 0.10, 42
T0 = time.time()
os.makedirs(os.path.dirname(OUT), exist_ok=True)


def stamp():
    return f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:4.1f} min]"


def utc(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(int(t)))


FEATURES = [c for c in UNSW_COLUMNS if c not in UNSW_ID_COLUMNS + ["attack_cat", "Label"]]
NUMERIC = [c for c in FEATURES if c not in UNSW_CATEGORICAL]
files = unsw_raw_files(RAW)
assert len(files) == 4, f"expected the 4 original files in {RAW}, found {files}"
print(f"{stamp()} {len(files)} files; {len(FEATURES)} candidate features "
      f"({len(UNSW_CATEGORICAL)} categorical), identifiers excluded: {UNSW_ID_COLUMNS}")

audit = {"files": {}, "config": {"gap_seconds": GAP_S, "sample_frac": SAMPLE_FRAC, "seed": SEED,
                                  "features": FEATURES, "excluded_identifiers": UNSW_ID_COLUMNS}}
stime, label, cat, hashes, fileno, service = [], [], [], [], [], []
blank_rows = {c: [] for c in UNSW_BLANKABLE}
formula = defaultdict(lambda: [0, 0])          # name -> [matching rows, checked rows]
fd_groups = {}                                  # functional-dependency checks
constant = {c: set() for c in NUMERIC}
samples = []
rng = np.random.default_rng(SEED)


def check(name, lhs, rhs, mask=None, rtol=1e-3, atol=1e-6):
    lhs, rhs = np.asarray(lhs, float), np.asarray(rhs, float)
    m = np.isfinite(lhs) & np.isfinite(rhs)
    if mask is not None:
        m &= np.asarray(mask, bool)
    ok = np.isclose(lhs[m], rhs[m], rtol=rtol, atol=atol)
    formula[name][0] += int(ok.sum())
    formula[name][1] += int(m.sum())


def fd(name, df, keys, target):
    """Is `target` a function of `keys`? Collect the distinct target values per key."""
    g = df.groupby(keys, dropna=False)[target].unique()
    store = fd_groups.setdefault(name, {})
    for k, vals in g.items():
        store.setdefault(k, set()).update(np.asarray(vals).tolist())


for i, f in enumerate(files):
    df = read_unsw_raw_file(f, blank_policy="nan", keep_ids=True)
    n = len(df)
    st = df["Stime"].to_numpy()
    audit["files"][os.path.basename(f)] = {
        "rows": n, "stime_first_utc": utc(st.min()), "stime_last_utc": utc(st.max()),
        "attacks": int(df["Label"].sum()),
        "attack_cat": {k: int(v) for k, v in df["attack_cat"].value_counts().items()},
    }
    print(f"{stamp()} {os.path.basename(f)}: {n:,} rows, {utc(st.min())} .. {utc(st.max())} UTC, "
          f"{int(df['Label'].sum()):,} attacks")
    stime.append(st)
    label.append(df["Label"].to_numpy(np.int8))
    cat.append(df["attack_cat"].to_numpy())
    fileno.append(np.full(n, i + 1, np.int8))
    service.append(df["service"].to_numpy())
    for c in UNSW_BLANKABLE:
        blank_rows[c].append(df[c].isna().to_numpy())

    # --- formulas on every row ---------------------------------------------------
    sp, dp = df["Spkts"].replace(0, np.nan), df["Dpkts"].replace(0, np.nan)
    dur = df["dur"].replace(0, np.nan)
    check("smeansz = sbytes / Spkts", df["smeansz"], df["sbytes"] / sp)
    check("smeansz = round(sbytes / Spkts)", df["smeansz"], np.round(df["sbytes"] / sp), atol=0.5)
    check("dmeansz = dbytes / Dpkts", df["dmeansz"], df["dbytes"] / dp)
    check("dmeansz = round(dbytes / Dpkts)", df["dmeansz"], np.round(df["dbytes"] / dp), atol=0.5)
    check("Sload = sbytes * 8 / dur", df["Sload"], df["sbytes"] * 8 / dur)
    check("Dload = dbytes * 8 / dur", df["Dload"], df["dbytes"] * 8 / dur)
    check("Sintpkt = dur * 1000 / (Spkts - 1)", df["Sintpkt"], df["dur"] * 1000 / (df["Spkts"] - 1).replace(0, np.nan),
          mask=df["Spkts"] > 1)
    check("Dintpkt = dur * 1000 / (Dpkts - 1)", df["Dintpkt"], df["dur"] * 1000 / (df["Dpkts"] - 1).replace(0, np.nan),
          mask=df["Dpkts"] > 1)
    check("dur = Ltime - Stime (1 s resolution)", df["dur"], df["Ltime"] - df["Stime"], atol=1.0, rtol=0)
    check("tcprtt = synack + ackdat", df["tcprtt"], df["synack"] + df["ackdat"])
    check("sloss <= Spkts", (df["sloss"] <= df["Spkts"]).astype(float), np.ones(n))
    check("dloss <= Dpkts", (df["dloss"] <= df["Dpkts"]).astype(float), np.ones(n))
    check("is_sm_ips_ports = (srcip == dstip & sport == dsport)", df["is_sm_ips_ports"],
          ((df["srcip"] == df["dstip"]) & (df["sport"] == df["dsport"])).astype(float))
    check("swin = 0 unless proto tcp", (df["swin"] == 0) | (df["proto"] == "tcp"), np.ones(n))
    fd("ct_state_ttl ~ (state, sttl, dttl)", df, ["state", "sttl", "dttl"], "ct_state_ttl")
    fd("ct_state_ttl ~ (proto, state, sttl, dttl)", df, ["proto", "state", "sttl", "dttl"], "ct_state_ttl")
    for c in NUMERIC:
        if len(constant[c]) < 3:
            constant[c].update(pd.unique(df[c].dropna())[:3].tolist())

    # --- duplicates: hash of the features, blanks as 0 -----------------------------
    feat = df[FEATURES].copy()
    feat[UNSW_BLANKABLE] = feat[UNSW_BLANKABLE].fillna(0)
    hashes.append(pd.util.hash_pandas_object(feat, index=False).to_numpy())
    del feat

    # --- sample for the shortcut check ---------------------------------------------
    take = rng.random(n) < SAMPLE_FRAC
    samples.append(df.loc[take, FEATURES + ["Label", "attack_cat", "Stime"]].copy())
    del df

stime, label, cat = np.concatenate(stime), np.concatenate(label), np.concatenate(cat)
hashes, fileno, service = np.concatenate(hashes), np.concatenate(fileno), np.concatenate(service)
blank = {c: np.concatenate(v) for c, v in blank_rows.items()}
N = len(label)
print(f"{stamp()} all files read: {N:,} rows")

# ---------------------------------------------------------------------------
# 2. capture periods
# ---------------------------------------------------------------------------
order = np.argsort(stime, kind="stable")
ts = stime[order]
gaps = np.flatnonzero(np.diff(ts) > GAP_S)
edges = [ts[0]] + [ts[g + 1] for g in gaps]
period = np.searchsorted(np.array(edges), stime, side="right")      # 1-based
P = {}
for p in range(1, len(edges) + 1):
    m = period == p
    P[str(p)] = {"first_utc": utc(stime[m].min()), "last_utc": utc(stime[m].max()),
                 "hours": round((stime[m].max() - stime[m].min()) / 3600, 2), "rows": int(m.sum()),
                 "attacks": int(label[m].sum()), "files": sorted(int(x) for x in np.unique(fileno[m])),
                 "attack_cat": {k: int(v) for k, v in Counter(cat[m]).most_common()}}
audit["periods"] = P
audit["periods_gaps_hours"] = [round((ts[g + 1] - ts[g]) / 3600, 2) for g in gaps]
print(f"{stamp()} {len(P)} capture period(s):")
for p, v in P.items():
    print(f"    period {p}: {v['first_utc']} .. {v['last_utc']} UTC ({v['hours']} h), {v['rows']:,} rows, "
          f"{v['attacks']:,} attacks, files {v['files']}")
    print(f"      {v['attack_cat']}")

# ---------------------------------------------------------------------------
# 3. blanks
# ---------------------------------------------------------------------------
audit["blanks"] = {}
for c, b in blank.items():
    per_p = {p: float(b[period == int(p)].mean()) for p in P}
    per_svc = {s: float(b[service == s].mean()) for s in ("http", "ftp", "ftp-data", "-", "dns")}
    audit["blanks"][c] = {"rows": int(b.sum()), "fraction": float(b.mean()),
                          "fraction_by_period": per_p, "fraction_by_file": {
                              str(k): float(b[fileno == k].mean()) for k in range(1, 5)},
                          "fraction_by_service": per_svc,
                          "fraction_attack_vs_normal": [float(b[label == 1].mean()), float(b[label == 0].mean())]}
    print(f"{stamp()} blank {c}: {b.mean():.3f} of rows; by period {per_p}; by service {per_svc}")

# ---------------------------------------------------------------------------
# 4. duplicates
# ---------------------------------------------------------------------------
h = pd.DataFrame({"h": hashes, "y": label, "p": period})
first = ~h.duplicated(["h"])
uniq_y = h.groupby("h")["y"].nunique()
conflict_h = set(uniq_y.index[uniq_y > 1])
in_conflict = h["h"].isin(conflict_h).to_numpy()
cross_p = h.groupby("h")["p"].nunique()
cross_p_h = set(cross_p.index[cross_p > 1])
dup = {
    "rows": N, "distinct_feature_vectors": int(first.sum()),
    "duplicate_rows": int(N - first.sum()), "duplicate_fraction": float(1 - first.mean()),
    "duplicate_fraction_normal": float(1 - first[label == 0].mean()) if (label == 0).any() else None,
    "rows_with_conflicting_labels": int(in_conflict.sum()),
    "vectors_with_conflicting_labels": len(conflict_h),
    "rows_whose_vector_occurs_in_another_period": int(h["h"].isin(cross_p_h).sum()),
    "duplicate_fraction_by_category": {},
}
first_arr = first.to_numpy()
for k in sorted(set(cat)):
    m = cat == k
    dup["duplicate_fraction_by_category"][k] = {"rows": int(m.sum()),
                                                "distinct": int(pd.Series(hashes[m]).nunique())}
audit["duplicates"] = dup
print(f"{stamp()} duplicates: {dup['duplicate_rows']:,} rows ({100 * dup['duplicate_fraction']:.1f}%) repeat an earlier "
      f"feature vector; {dup['rows_with_conflicting_labels']:,} rows share a vector with the other label")
print("    distinct vectors per category: " + ", ".join(
    f"{k} {v['distinct']:,}/{v['rows']:,}" for k, v in dup["duplicate_fraction_by_category"].items()))

# ---------------------------------------------------------------------------
# 5. formulas and constants
# ---------------------------------------------------------------------------
audit["formulas"] = {k: {"match": v[0], "checked": v[1], "fraction": (v[0] / v[1]) if v[1] else None}
                     for k, v in formula.items()}
for k, v in fd_groups.items():
    multi = sum(1 for s in v.values() if len(s) > 1)
    audit["formulas"][k] = {"key_groups": len(v), "groups_with_more_than_one_value": multi}
audit["constant_features"] = [c for c, s in constant.items() if len(s) <= 1]
print(f"{stamp()} formulas:")
for k, v in audit["formulas"].items():
    print(f"    {k:55s} " + (f"{v['fraction']:.6f} of {v['checked']:,}" if "fraction" in v
                             else f"{v['groups_with_more_than_one_value']} of {v['key_groups']} key groups ambiguous"))
print(f"    constant features: {audit['constant_features']}")

# ---------------------------------------------------------------------------
# 6. single-feature separability (sample)
# ---------------------------------------------------------------------------
S = pd.concat(samples, ignore_index=True)
del samples
ys = S["Label"].to_numpy()
w = np.where(ys == 1, 0.5 / ys.mean(), 0.5 / (1 - ys.mean()))
sep = {}
for c in FEATURES:
    x = S[c]
    if c in UNSW_CATEGORICAL:
        # per-category majority vote (equivalent to a tree with one leaf per value)
        rate = S.groupby(c)["Label"].mean()
        pred = (x.map(rate) > 0.5).astype(int).to_numpy()
        thr = None
    else:
        xv = x.fillna(-1).to_numpy().reshape(-1, 1)
        t = DecisionTreeClassifier(max_depth=1, random_state=SEED).fit(xv, ys, sample_weight=w)
        pred = t.predict(xv)
        thr = float(t.tree_.threshold[0]) if t.tree_.node_count > 1 else None
    bacc = 0.5 * ((pred[ys == 1] == 1).mean() + (pred[ys == 0] == 0).mean())
    sep[c] = {"balanced_accuracy": float(bacc), "threshold": thr}
audit["single_feature_separability"] = dict(sorted(sep.items(), key=lambda kv: -kv[1]["balanced_accuracy"]))
print(f"{stamp()} best single features (balanced accuracy, {len(S):,}-row sample):")
for c, v in list(audit["single_feature_separability"].items())[:10]:
    print(f"    {c:18s} {v['balanced_accuracy']:.4f}" + (f"  (split at {v['threshold']:.3g})" if v["threshold"] is not None else ""))
for c in ("sttl", "dttl", "ct_state_ttl"):
    vc = S.groupby(c)["Label"].agg(["count", "mean"]).sort_values("count", ascending=False).head(6)
    audit.setdefault("ttl_values", {})[c] = {str(k): [int(r["count"]), float(r["mean"])] for k, r in vc.iterrows()}
    print(f"    {c} most common values -> (rows, attack share): "
          + ", ".join(f"{k}: ({int(r['count'])}, {r['mean']:.3f})" for k, r in vc.iterrows()))

# ---------------------------------------------------------------------------
# 7. candidate splits
# ---------------------------------------------------------------------------
def split_report(name, is_test):
    tr_h = set(hashes[~is_test])
    te = is_test
    seen = np.fromiter((x in tr_h for x in hashes[te]), bool, count=int(te.sum()))
    cats = sorted(set(cat))
    rep = {"train_rows": int((~te).sum()), "test_rows": int(te.sum()),
           "test_attack_share": float(label[te].mean()), "train_attack_share": float(label[~te].mean()),
           "test_rows_seen_in_train": float(seen.mean()),
           "test_attacks_seen_in_train": float(seen[label[te] == 1].mean()),
           "per_category": {k: [int(((cat == k) & ~te).sum()), int(((cat == k) & te).sum())] for k in cats}}
    audit.setdefault("splits", {})[name] = rep
    print(f"{stamp()} split {name}: train {rep['train_rows']:,} / test {rep['test_rows']:,}; "
          f"{100 * rep['test_rows_seen_in_train']:.1f}% of test rows ({100 * rep['test_attacks_seen_in_train']:.1f}% "
          f"of test attacks) also occur in train")
    print("    [train, test] per category: " + ", ".join(f"{k} {v}" for k, v in rep["per_category"].items()))


rank = np.empty(N, np.int64)
rank[order] = np.arange(N)
split_report("chronological_70_30", rank >= int(0.7 * N))
if len(P) >= 2:
    last = max(int(p) for p in P)
    split_report(f"by_period_test_is_period_{last}", period == last)
    split_report("by_period_test_is_period_1", period == 1)
    # chronological 70/30 within each period
    te = np.zeros(N, bool)
    for p in P:
        m = np.flatnonzero(period == int(p))
        r = m[np.argsort(stime[m], kind="stable")]
        te[r[int(0.7 * len(r)):]] = True
    split_report("within_period_chronological_70_30", te)

json.dump(audit, open(OUT, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(f"\n{stamp()} wrote {OUT}")
