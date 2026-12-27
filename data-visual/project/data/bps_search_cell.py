import pandas as pd

df_vars = pd.read_csv("bps_variables.csv")   # delete this line if df_vars is still in memory
pd.set_option("display.max_colwidth", 110)
pd.set_option("display.width", 200)

for kw in ["status pekerjaan", "berusaha", "buruh", "pekerja bebas", "pekerja keluarga",
           "lapangan pekerjaan", "lapangan usaha", "informal"]:
    m = df_vars[df_vars["title"].str.contains(kw, case=False, na=False)]
    print("\n==", kw, "->", len(m), "variables")
    print(m[["var_id", "title"]].head(12).to_string(index=False))
