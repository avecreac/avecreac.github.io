# Membuat data/scenario_workers.json (jumlah pekerja informal per provinsi).
# Butuh: fetch_var (Sel 1), serta file yang diunggah ke Colab:
#   informality_income_by_province.json  dan  earnings_2025.json
import numpy as np
import pandas as pd

try:
    from google.colab import files
except ImportError:
    files = None


def clean(df):
    df = df.copy()
    df["region"] = df["region"].str.replace(r"<.*?>", "", regex=True).str.strip().str.upper()
    df["year"] = df["year"].astype(int)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


# 1) jumlah penduduk yang bekerja per provinsi (coba dua variabel BPS)
emp = None
for v in (2335, 2333):
    d, last = fetch_var(v, start=100, end=126)
    if d.empty:
        print("variabel", v, "kosong")
        continue
    d = clean(d)
    unit = (last["var"][0].get("unit") or "") if last else ""
    print("variabel", v, "|", last["var"][0].get("label") if last else None, "| satuan:", unit)
    print("  tahun:", sorted(d["year"].unique())[-4:], "| putaran:", list(d["period_note"].unique()))
    print("  breakdown:", list(d["breakdown"].unique())[:12])
    tot = d[d["breakdown"].str.contains("Jumlah|Total", case=False, na=False)]
    if tot.empty:
        continue
    yr = tot["year"].max()
    tot = tot[tot["year"] == yr]
    if "Agustus" in set(tot["period_note"]):
        tot = tot[tot["period_note"] == "Agustus"]
    mult = 1000 if "ribu" in unit.lower() else 1
    emp = tot[["region", "value"]].rename(columns={"region": "province", "value": "employed"})
    emp["employed"] = emp["employed"] * mult
    print("  dipakai: tahun", yr, "| pengali satuan:", mult)
    break

if emp is None:
    print("Tidak menemukan baris total pekerja. Kirim hasil cetakan di atas ke saya.")
else:
    nat = emp[emp["province"].isin(["INDONESIA", "RATA-RATA"])]
    print("pekerja nasional (baris nasional):", nat["employed"].round().tolist())
    emp = emp[~emp["province"].isin(["INDONESIA", "RATA-RATA"])]

    # 2) persentase informal 2025 (definisi BPS)
    inf = pd.read_json("informality_income_by_province.json")
    inf = inf[inf["year"] == 2025][["province", "informal_share"]]
    inf["province"] = inf["province"].str.upper().str.strip()

    # 3) penghasilan rata-rata per kelompok (Agustus 2025)
    earn = pd.read_json("earnings_2025.json")
    earn["province"] = earn["province"].str.upper().str.strip()
    wide = earn.pivot_table(index="province", columns="group", values="income_million").reset_index()
    wide = wide.rename(columns={
        "Own-account workers": "own_account_m",
        "Casual workers": "casual_m",
        "Employees": "employees_m",
    })

    m = emp.merge(inf, on="province", how="outer", indicator=True)
    print("gabungan pekerja dan informalitas:", m["_merge"].value_counts().to_dict())
    print("  tanpa pasangan:", m[m["_merge"] != "both"]["province"].tolist())
    m = m[m["_merge"] == "both"].drop(columns="_merge")
    m = m.merge(wide, on="province", how="left")
    m["informal_workers"] = (m["employed"] * m["informal_share"] / 100).round()

    show = ["province", "employed", "informal_share", "informal_workers"]
    print("\njumlah provinsi:", len(m))
    print("total pekerja informal (jumlah provinsi):", int(m["informal_workers"].sum()))
    print(m.sort_values("informal_workers", ascending=False)[show].head(6).to_string(index=False))
    print("nilai kosong:", m[["own_account_m", "casual_m", "employees_m"]].isna().sum().to_dict())

    out_cols = ["province", "employed", "informal_share", "informal_workers",
                "own_account_m", "casual_m", "employees_m"]
    m[out_cols].round(2).to_json("scenario_workers.json", orient="records")
    if files is not None:
        files.download("scenario_workers.json")
