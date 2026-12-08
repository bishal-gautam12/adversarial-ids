import _bootstrap  # noqa: F401  (repo root on sys.path + cwd)
import pandas as pd, numpy as np
df = pd.read_csv("data/raw/unsw_nb15/cleaned.csv", low_memory=False)
print("rows:", len(df))
print(df["Label"].value_counts())
print(df["attack_cat"].value_counts())

def chk(name, lhs, rhs, mask=None, rtol=1e-3):
    lhs, rhs = np.asarray(lhs, float), np.asarray(rhs, float)
    m = np.isfinite(lhs) & np.isfinite(rhs)
    if mask is not None: m &= np.asarray(mask, bool)
    ok = np.isclose(lhs[m], rhs[m], rtol=rtol, atol=1e-6)
    print(f"{'OK  ' if ok.mean()>0.999 else 'FAIL'} {name:44s} {ok.mean():.6f}  n={m.sum()}")

d = df["dur"].replace(0, np.nan)
chk("smeansz == sbytes / Spkts", df["smeansz"], df["sbytes"]/df["Spkts"].replace(0,np.nan))
chk("dmeansz == dbytes / Dpkts", df["dmeansz"], df["dbytes"]/df["Dpkts"].replace(0,np.nan))
chk("Sload == sbytes*8 / dur",   df["Sload"],   df["sbytes"]*8/d)
chk("Sload == sbytes / dur",     df["Sload"],   df["sbytes"]/d)
chk("Sintpkt == dur*1000/(Spkts-1)", df["Sintpkt"], d*1000/(df["Spkts"]-1).replace(0,np.nan),
    mask=df["Spkts"]>1)
chk("sloss <= Spkts", df["sloss"] <= df["Spkts"], np.ones(len(df)))




df = pd.read_csv("data/raw/unsw_nb15/cleaned.csv", low_memory=False)
r = df["sbytes"] / df["Spkts"].replace(0, np.nan)

print("smeansz dtype:", df["smeansz"].dtype)
print("exact      :", np.isclose(df["smeansz"], r, rtol=1e-3).mean())
print("floor      :", (df["smeansz"] == np.floor(r)).mean())
print("round      :", (df["smeansz"] == np.round(r)).mean())
print("\nsample rows:")
print(pd.DataFrame({"sbytes": df.sbytes, "Spkts": df.Spkts,
                    "ratio": r, "smeansz": df.smeansz}).head(15).to_string())