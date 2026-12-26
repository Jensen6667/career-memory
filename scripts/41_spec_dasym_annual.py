"""41_spec_dasym_annual.py

Annual spec_j(t) and d_asym_in_j(t) per industry, raw skills.

Inputs (from 40_industry_year_skill.sql):
  data/interim/40_industry_year_skill/iys.parquet          (industry, yr, skill, n_persons)
  data/interim/40_industry_year_skill/iy_pop.parquet       (industry, yr, n_persons)
  data/interim/40_industry_year_skill/skill_global.parquet (skill, n_persons_global, n_industries)

Outputs:
  outputs/41_spec_dasym_annual/spec_yearly.csv     (industry, yr, spec)
  outputs/41_spec_dasym_annual/dasym_in_yearly.csv (industry, yr, dasym_in)
  outputs/41_spec_dasym_annual/spec_changes.csv    (industry, biggest year-over-year |change in spec|, year)

Definitions:
  idf(k) = log(N / (1 + df_k)), df_k = # industries that ever have skill k, N = # industries; fixed across years.
  p_j(k,t) = L1-normalized skill distribution of industry j in year t.
  spec_j(t)     = sum_k p_j(k,t) * idf(k)
  overlap(i,j,t)= sum_k idf(k) * min(p_i(k,t), p_j(k,t))   [symmetric]
  d_asym(i->j,t)= spec_j(t) - overlap(i,j,t)
  d_asym_in_j(t)= sum_{i!=j} w_i(t) * d_asym(i->j,t), w_i(t) = pop_i(t) / sum_{i'!=j} pop_i'(t)
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/scratch/USER/shared/job_shared")
IN = ROOT / "data/interim/40_industry_year_skill"
OUT = ROOT / "outputs/41_spec_dasym_annual"
OUT.mkdir(parents=True, exist_ok=True)

VOCAB_MIN_PERSONS = 100   # skill must appear in >= this many persons globally to enter vocab

print("loading...")
iys = pd.read_parquet(IN / "iys.parquet")
iy_pop = pd.read_parquet(IN / "iy_pop.parquet")
sg = pd.read_parquet(IN / "skill_global.parquet")

# ---- vocab + fixed idf ----
N = iys["industry"].nunique()
vocab = sg[sg["n_persons_global"] >= VOCAB_MIN_PERSONS].copy()
vocab["idf"] = np.log(N / (1.0 + vocab["n_industries"]))
skill_idx = {s: i for i, s in enumerate(vocab["skill"].tolist())}
idf = vocab["idf"].to_numpy()
print(f"  N industries = {N}, vocab size = {len(vocab)} (>= {VOCAB_MIN_PERSONS} persons)")

iys = iys[iys["skill"].isin(skill_idx)].copy()
industries = sorted(iys["industry"].unique())
ind_idx = {a: i for i, a in enumerate(industries)}
years = sorted(int(y) for y in iys["yr"].unique())
nI, nK = len(industries), len(vocab)
print(f"  industries = {nI}, years = {years[0]}-{years[-1]}")

iys["ii"] = iys["industry"].map(ind_idx)
iys["ki"] = iys["skill"].map(skill_idx)
pop_lookup = {(r.industry, int(r.yr)): r.n_persons for r in iy_pop.itertuples()}

spec_rows, dasym_rows = [], []
for t in years:
    sub = iys[iys["yr"] == t]
    P = np.zeros((nI, nK), dtype=np.float64)
    P[sub["ii"].to_numpy(), sub["ki"].to_numpy()] = sub["n_persons"].to_numpy()
    rs = P.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    P = P / rs                                   # L1-normalized rows

    spec = P @ idf                               # (nI,)
    pop = np.array([pop_lookup.get((industries[i], t), 0) for i in range(nI)], dtype=np.float64)

    # overlap[i,j] = sum_k idf_k min(P[i],P[j]); loop over j is cheap (nI ~ 147)
    overlap = np.zeros((nI, nI), dtype=np.float64)
    Pi = P * idf                                 # not used directly; keep P and idf
    for j in range(nI):
        m = np.minimum(P, P[j])                  # (nI, nK)
        overlap[:, j] = m @ idf

    for i in range(nI):
        spec_rows.append((industries[i], t, float(spec[i])))

    for j in range(nI):
        w = pop.copy(); w[j] = 0.0
        sw = w.sum()
        if sw == 0:
            continue
        w = w / sw
        dvals = spec[j] - overlap[:, j]          # d_asym(i->j) for all i
        dasym_in = float((w * dvals).sum())
        dasym_rows.append((industries[j], t, dasym_in))
    print(f"  year {t}: done")

spec_df = pd.DataFrame(spec_rows, columns=["industry", "yr", "spec"])
dasym_df = pd.DataFrame(dasym_rows, columns=["industry", "yr", "dasym_in"])
spec_df.to_csv(OUT / "spec_yearly.csv", index=False)
dasym_df.to_csv(OUT / "dasym_in_yearly.csv", index=False)

# ---- biggest year-over-year jump per industry (quick change-point hint) ----
def biggest_jump(df, col):
    rows = []
    for ind, g in df.sort_values("yr").groupby("industry"):
        d = g[col].diff().abs()
        if d.notna().any():
            k = d.idxmax()
            rows.append((ind, int(g.loc[k, "yr"]), float(g.loc[k, col] - g[col].shift(1).loc[k]),
                         float(d.loc[k])))
    return pd.DataFrame(rows, columns=["industry", "jump_year", "delta", "abs_delta"]).sort_values(
        "abs_delta", ascending=False)

biggest_jump(spec_df, "spec").to_csv(OUT / "spec_changes.csv", index=False)
biggest_jump(dasym_df, "dasym_in").to_csv(OUT / "dasym_in_changes.csv", index=False)

print(f"done. wrote spec_yearly / dasym_in_yearly / *_changes to {OUT}")
print("\nTop 15 spec jumps:")
print(biggest_jump(spec_df, "spec").head(15).to_string(index=False))
print("\nTop 15 d_asym_in jumps:")
print(biggest_jump(dasym_df, "dasym_in").head(15).to_string(index=False))
