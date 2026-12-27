# Paste this whole file into ONE Colab cell and run it.
# It needs these from your earlier cell: inf_raw, tax, gdp, names
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from google.colab import files

# 1) use the right informality column
col = "Share of workers in informal employment"
inf = inf_raw.rename(columns={"Code": "iso3", "Year": "year", col: "value"})
inf = inf[["iso3", "year", "value"]].dropna()
inf = inf[inf["iso3"].isin(names)]

# 2) what do we have for Indonesia?
for label, df in [("informality", inf), ("tax revenue", tax), ("GDP per person", gdp)]:
    s = df[df["iso3"] == "IDN"].sort_values("year")
    latest = round(float(s["value"].iloc[-1]), 1) if len(s) else None
    print(label, "| years:", s["year"].tolist()[-8:], "| latest value:", latest)

# 3) build the peer set
TOL = 5  # accept data up to 5 years away from the informality year


def nearest(df, iso, year, tol):
    s = df[df["iso3"] == iso]
    if s.empty:
        return (np.nan, np.nan)
    i = (s["year"] - year).abs().idxmin()
    if abs(s.loc[i, "year"] - year) > tol:
        return (np.nan, np.nan)
    return (s.loc[i, "value"], s.loc[i, "year"])


inf2 = inf[inf["year"] >= 2010]
last = inf2.sort_values("year").groupby("iso3").tail(1)
last = last[["iso3", "year", "value"]]
last = last.rename(columns={"year": "inf_year", "value": "informal_share"})

rows = []
for _, r in last.iterrows():
    t, ty = nearest(tax, r["iso3"], r["inf_year"], TOL)
    g, gy = nearest(gdp, r["iso3"], r["inf_year"], TOL)
    rows.append({
        "iso3": r["iso3"],
        "informal_share": float(r["informal_share"]),
        "inf_year": int(r["inf_year"]),
        "tax_gdp": t,
        "tax_year": ty,
        "gdp_pc": g,
    })

d = pd.DataFrame(rows).dropna(subset=["tax_gdp", "gdp_pc"])
d["country"] = d["iso3"].map(names)
print("\ncountries with all three measures:", len(d))

if "IDN" not in set(d["iso3"]):
    print("Indonesia is missing even with TOL =", TOL, "- send me the three 'years' lines above.")
else:
    g0 = d.loc[d["iso3"] == "IDN", "gdp_pc"].iloc[0]
    d["group"] = np.where(d["iso3"] == "IDN", "Indonesia", "Peer country")
    peers = d[(d["gdp_pc"] >= 0.6 * g0) & (d["gdp_pc"] <= 1.6 * g0)].copy()

    show = ["informal_share", "inf_year", "tax_gdp", "tax_year", "gdp_pc"]
    print("Indonesia:")
    print(d[d["iso3"] == "IDN"][show].round(1).to_string(index=False))
    print("peer countries (including Indonesia):", len(peers))

    corr = peers["informal_share"].corr(peers["tax_gdp"])
    fit = smf.ols("tax_gdp ~ informal_share + np.log(gdp_pc)", data=peers).fit(cov_type="HC1")
    ci = fit.conf_int().loc["informal_share"].tolist()
    print("correlation:", round(corr, 2))
    b = 10 * fit.params["informal_share"]
    print("+10 points of informality -> tax/GDP", round(b, 2), "points, controlling for income")
    print("95% CI:", round(10 * ci[0], 2), "to", round(10 * ci[1], 2))

    sl, ic = np.polyfit(peers["informal_share"], peers["tax_gdp"], 1)
    peers["fitted"] = (ic + sl * peers["informal_share"]).round(2)

    listing = ["country", "informal_share", "inf_year", "tax_gdp", "tax_year", "gdp_pc"]
    print(peers.sort_values("informal_share")[listing].round(1).to_string(index=False))

    out_cols = [
        "country", "iso3", "group", "informal_share", "inf_year",
        "tax_gdp", "tax_year", "gdp_pc", "fitted",
    ]
    out = peers[out_cols].round(2)
    out.to_json("peers.json", orient="records")
    files.download("peers.json")
