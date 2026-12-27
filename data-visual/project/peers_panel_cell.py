# Builds peers_panel.json: one row per peer country and year, for the time-lapse.
# Reuses inf_raw, tax_raw, gdp and names if they are still in the Colab session;
# otherwise it downloads them again.
import numpy as np
import pandas as pd

try:
    from google.colab import files
except ImportError:
    files = None

# ---------- 1) data (reuse the session, or download) ----------
if not all(k in globals() for k in ("inf_raw", "tax_raw", "gdp", "names")):
    import requests
    meta = requests.get("https://api.worldbank.org/v2/country?format=json&per_page=400", timeout=60).json()[1]
    names = {c["id"]: c["name"] for c in meta if c["region"]["value"] != "Aggregates"}

    def wb(indicator):
        url = ("https://api.worldbank.org/v2/country/all/indicator/" + indicator +
               "?format=json&per_page=20000&date=1995:2024")
        rows = requests.get(url, timeout=120).json()[1]
        df = pd.DataFrame([{"iso3": x["countryiso3code"], "year": int(x["date"]), "value": x["value"]}
                           for x in rows if x["value"] is not None])
        return df[df["iso3"].isin(names)]

    gdp = wb("NY.GDP.PCAP.PP.KD")
    ua = {"User-Agent": "Our World In Data data fetch/1.0"}
    base = "https://ourworldindata.org/grapher/"
    q = ".csv?v=1&csvType=full&useColumnShortNames=false"
    inf_raw = pd.read_csv(base + "share-in-informal-employment" + q, storage_options=ua)
    tax_raw = pd.read_csv(base + "tax-revenues-as-a-share-of-gdp-unu-wider" + q, storage_options=ua)

INF_COL = "Share of workers in informal employment"
inf = inf_raw.rename(columns={"Code": "iso3", "Year": "year", INF_COL: "value"})[["iso3", "year", "value"]].dropna()
inf = inf[inf["iso3"].isin(names)]
tax = tax_raw.rename(columns={"Code": "iso3", "Year": "year", tax_raw.columns[3]: "value"})[["iso3", "year", "value"]].dropna()
tax = tax[tax["iso3"].isin(names)]
meta_cols = inf_raw.rename(columns={"Code": "iso3", "Year": "year"})
region_of = meta_cols.dropna(subset=["World region according to OWID"]).groupby("iso3")["World region according to OWID"].last().to_dict()
pop = meta_cols.dropna(subset=["Population"])[["iso3", "year", "Population"]].rename(columns={"Population": "value"})

# ---------- 2) peer set: same rule as the earlier chart ----------
TOL = 5


def nearest(df, iso, year, tol):
    s = df[df["iso3"] == iso]
    if s.empty:
        return np.nan
    i = (s["year"] - year).abs().idxmin()
    return s.loc[i, "value"] if abs(s.loc[i, "year"] - year) <= tol else np.nan


last = inf[inf["year"] >= 2010].sort_values("year").groupby("iso3").tail(1)
rows = []
for _, r in last.iterrows():
    rows.append({"iso3": r["iso3"], "t": nearest(tax, r["iso3"], r["year"], TOL), "g": nearest(gdp, r["iso3"], r["year"], TOL)})
cand = pd.DataFrame(rows).dropna()
g0 = cand.loc[cand["iso3"] == "IDN", "g"].iloc[0]
peer_ids = cand[(cand["g"] >= 0.6 * g0) & (cand["g"] <= 1.6 * g0)]["iso3"].tolist()
print("peer countries (incl. Indonesia):", len(peer_ids))

# ---------- 3) yearly panel, filling gaps between observations only ----------
YEARS = list(range(2010, 2024))


def fill(df, iso, max_gap):
    s = df[df["iso3"] == iso].drop_duplicates("year").set_index("year")["value"].sort_index()
    out = {}
    obs = s.index.values
    for y in YEARS:
        if y in s.index:
            out[y] = (float(s[y]), True)
            continue
        prev, nxt = obs[obs < y], obs[obs > y]
        if len(prev) == 0 or len(nxt) == 0:
            continue
        y0, y1 = prev.max(), nxt.min()
        if y1 - y0 > max_gap:
            continue
        out[y] = (float(s[y0] + (s[y1] - s[y0]) * (y - y0) / (y1 - y0)), False)
    return out


panel = []
for iso in peer_ids:
    fi, ft, fg, fp = fill(inf, iso, 6), fill(tax, iso, 4), fill(gdp, iso, 4), fill(pop, iso, 10)
    for y in YEARS:
        if y in fi and y in ft:
            panel.append({
                "country": names.get(iso, iso), "iso3": iso, "region": region_of.get(iso, "Other"),
                "year": y, "informal_share": round(fi[y][0], 2), "tax_gdp": round(ft[y][0], 2),
                "gdp_pc": round(fg[y][0]) if y in fg else None,
                "population_m": round(fp[y][0] / 1e6, 3) if y in fp else None,
                "informal_obs": bool(fi[y][1]),
            })
P = pd.DataFrame(panel)
P["group"] = np.where(P["iso3"] == "IDN", "Indonesia", "Peer country")

# ---------- 4) coverage report ----------
print("rows:", len(P), "| countries with any data:", P["iso3"].nunique())
print("countries per year:")
print(P.groupby("year")["iso3"].nunique().to_string())
print("share of informality points that are real observations:", round(P["informal_obs"].mean() * 100), "%")
print("countries with at least 6 yearly points:", int((P.groupby("iso3").size() >= 6).sum()))
print("Indonesia:", P[P["iso3"] == "IDN"][["year", "informal_share", "tax_gdp", "informal_obs"]].to_string(index=False))

P.to_json("peers_panel.json", orient="records")
if files is not None:
    files.download("peers_panel.json")
