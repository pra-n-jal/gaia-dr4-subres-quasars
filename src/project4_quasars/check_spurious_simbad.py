import pandas as pd
import requests

sp = pd.read_parquet("data/cache/p4_v2_spurious.parquet")
print("spurious_signal cols:", list(sp.columns))
show_cols = ["source_id"] + [c for c in sp.columns if c != "source_id"][:6]
print(sp[show_cols].to_string(index=False))

v2 = pd.read_csv("results/project4_v2_bayesian_ranked.csv")
for _, r in v2.iterrows():
    ra, dec, sid = r["ra"], r["dec"], int(r["source_id"])
    q = f"SELECT TOP 1 main_id, otype, rvz_redshift FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, 0.0014)) = 1"
    try:
        res = requests.get(
            "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
            params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q},
            timeout=15,
        )
        print(sid, "SIMBAD:", res.json().get("data", []))
    except Exception as e:
        print(sid, "SIMBAD ERR:", e)
