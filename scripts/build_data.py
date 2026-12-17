# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "geopandas", "pyogrio", "scipy", "geodatasets", "pooch"]
# ///
"""Build the website's data files from the raw census CSVs.

This is the analysis from the Colab notebook (final.py), run locally. It reads
the files in the repository root and writes:

  public/data/zcta.geojson   one polygon per NYC ZIP code (ZCTA) with tree
                             counts, density change, trajectories and SVI
  src/data/summary.json      citywide totals and statistics for the page text
  src/data/species.json      biggest gains and losses by species, 1995 -> 2015
  src/data/scatter.json      SVI vs. change in density, one point per ZIP

Run it with:  uv run scripts/build_data.py
"""

import json
import re
from pathlib import Path

import geodatasets
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "public" / "data"
SRC = ROOT / "src" / "data"
PUBLIC.mkdir(parents=True, exist_ok=True)
SRC.mkdir(parents=True, exist_ok=True)

ZCOL = "ZCTA5CE20"
YEARS = [1995, 2005, 2015]
FT2_TO_KM2 = 0.09290304 / 1e6

# --- 1. Census files: only the columns the analysis uses ----------------------
CENSUS = {
    1995: ("1995_Street_Tree_Census_20261210.csv",
           {"Spc_Common": "spc_common", "Latitude": "latitude", "Longitude": "longitude"}),
    2005: ("2005_Street_Tree_Census_20261210.csv",
           {"spc_common": "spc_common", "latitude": "latitude", "longitude": "longitude"}),
    2015: ("2015_Street_Tree_Census_-_Tree_Data_20261210.csv",
           {"spc_common": "spc_common", "latitude": "latitude", "longitude": "longitude"}),
}

frames = []
for year, (fname, cols) in CENSUS.items():
    df = pd.read_csv(ROOT / fname, usecols=list(cols)).rename(columns=cols)
    df["year"] = year
    frames.append(df)
trees = pd.concat(frames, ignore_index=True)

trees["spc_common"] = (trees["spc_common"].astype("string").str.strip().str.lower()
                       .str.replace(r"\s+", " ", regex=True))
trees["latitude"] = pd.to_numeric(trees["latitude"], errors="coerce")
trees["longitude"] = pd.to_numeric(trees["longitude"], errors="coerce")
trees = trees.dropna(subset=["latitude", "longitude"])
trees = trees[(trees["latitude"] != 0) & (trees["longitude"] != 0)]
trees["spc_common"] = trees["spc_common"].fillna("unknown")

# --- 2. ZIP code polygons, clipped to the five boroughs -----------------------
boros = gpd.read_file(geodatasets.get_path("nybb")).to_crs("EPSG:4326")
nyc = boros.dissolve()
zcta = gpd.read_file(ROOT / "tl_2024_us_zcta520.zip",
                     bbox=tuple(nyc.to_crs("EPSG:4269").total_bounds)).to_crs("EPSG:4326")
zcta = gpd.clip(zcta, nyc)
zcta = zcta[zcta.to_crs("EPSG:2263").area > 50_000].copy()
zcta = zcta[[ZCOL, "geometry"]].reset_index(drop=True)
zcta[ZCOL] = zcta[ZCOL].astype(str).str.zfill(5)

pts = zcta.to_crs("EPSG:2263").representative_point().to_crs("EPSG:4326")
zcta["borough"] = gpd.sjoin(gpd.GeoDataFrame(geometry=pts, crs="EPSG:4326"),
                            boros[["BoroName", "geometry"]], how="left",
                            predicate="within")["BoroName"].values
area_km2 = zcta.to_crs("EPSG:2263").area * FT2_TO_KM2
zcta["area_km2"] = area_km2

# --- 3. Assign every tree to a ZIP --------------------------------------------
tree_gdf = gpd.GeoDataFrame(trees, geometry=gpd.points_from_xy(trees.longitude, trees.latitude),
                            crs="EPSG:4326")
joined = gpd.sjoin(tree_gdf, zcta[[ZCOL, "geometry"]], how="inner", predicate="within")
print(f"Trees matched to a ZIP: {len(joined):,} of {len(tree_gdf):,}")


def counts_per_zip(mask):
    n = (joined[mask].groupby([ZCOL, "year"]).size().unstack("year", fill_value=0)
         .reindex(columns=YEARS, fill_value=0))
    return zcta[[ZCOL]].merge(n, left_on=ZCOL, right_index=True, how="left").fillna(0)[YEARS]


def direction(x, threshold):
    return "up" if x > threshold else "down" if x < -threshold else "stable"


def trajectory(c1, c2, threshold, total, none_label):
    if total == 0:
        return none_label
    a, b = direction(c1, threshold), direction(c2, threshold)
    if a == "up" and b == "up":         return "Grew both periods"
    if a == "down" and b == "down":     return "Declined both periods"
    if a == "down" and b == "up":       return "Declined, then recovered"
    if a == "up" and b == "down":       return "Grew, then declined"
    if a == "stable" and b == "stable": return "Stable"
    if "up" in (a, b):                  return "Grew in one period"
    return "Declined in one period"


def add_layer(prefix, mask, threshold, none_label):
    """Counts, density, change and trajectory columns for one set of trees."""
    n = counts_per_zip(mask)
    d = {y: n[y].values / area_km2.values for y in YEARS}
    for y in YEARS:
        zcta[f"{prefix}n{y}"] = n[y].astype(int).values
        zcta[f"{prefix}d{y}"] = d[y].round(1)
    zcta[f"{prefix}chg_95_05"] = (d[2005] - d[1995]).round(1)
    zcta[f"{prefix}chg_05_15"] = (d[2015] - d[2005]).round(1)
    zcta[f"{prefix}chg_95_15"] = (d[2015] - d[1995]).round(1)
    zcta[f"{prefix}traj"] = [
        trajectory(a, b, threshold, t, none_label)
        for a, b, t in zip(d[2005] - d[1995], d[2015] - d[2005], n.sum(axis=1))
    ]
    return n.sum()


all_mask = pd.Series(True, index=joined.index)
name = joined["spc_common"]
nm_mask = name.str.contains("norway", na=False) & name.str.contains("maple", na=False)
cp_mask = name.str.contains("callery", na=False) & name.str.contains("pear", na=False)

totals_all = add_layer("", all_mask, 50, "No trees recorded")
totals_nm = add_layer("nm_", nm_mask, 5, "None present")
totals_cp = add_layer("cp_", cp_mask, 5, "None present")

# --- 4. Social Vulnerability Index (CDC, 2022) --------------------------------
svi = pd.read_csv(ROOT / "NEWYORK_ZCTA.csv", encoding="utf-8-sig")
svi["FIPS"] = svi["FIPS"].astype(str).str.split(".").str[0].str.zfill(5)
svi = svi.replace(-999, np.nan)
svi_cols = {"RPL_THEMES": "svi", "RPL_THEME1": "svi_t1", "RPL_THEME2": "svi_t2",
            "RPL_THEME3": "svi_t3", "RPL_THEME4": "svi_t4"}
zcta = zcta.merge(svi[["FIPS", *svi_cols]].rename(columns=svi_cols),
                  left_on=ZCOL, right_on="FIPS", how="left").drop(columns="FIPS")
for c in svi_cols.values():
    zcta[c] = zcta[c].round(3)

# --- 5. SVI vs. change in density (same filter as the notebook) ---------------
sc = zcta[zcta["svi"].notna() & (zcta["d1995"] > 0)]
rho, p = stats.spearmanr(sc["svi"], sc["chg_95_15"])
slope, intercept, *_ = stats.linregress(sc["svi"], sc["chg_95_15"])
scatter = {
    "rho": round(float(rho), 2), "p": float(p), "n": int(len(sc)),
    "slope": round(float(slope), 1), "intercept": round(float(intercept), 1),
    "gained": int((sc["chg_95_15"] > 0).sum()), "lost": int((sc["chg_95_15"] < 0).sum()),
    "points": [{"zip": z, "svi": float(s), "chg": float(c)}
               for z, s, c in zip(sc[ZCOL], sc["svi"], sc["chg_95_15"])],
}

# --- 6. Species: merge spellings that differ between censuses ----------------
# Records that are not a species: planting sites, dead trees, stumps, unknowns,
# and the 2015 census's generic "maple" (no species given).
NOT_SPECIES = re.compile(r"^(?:unknown|planting site|dead|stump|nan|maple$)|dead$|stump$")
FIXES = {
    "little leaf linden": "littleleaf linden",
    "norway-cr kng maple": "crimson king maple",
    "japanese pagoda tree": "sophora",
    "other cherry": "cherry",
    "purpleleaf plum": "purple-leaf plum",
    "london plane": "london planetree",
}


def normalize(s):
    if "," in s:                       # "maple, norway" -> "norway maple"
        genus, kind = [part.strip() for part in s.split(",", 1)]
        s = f"{kind} {genus}"
    return FIXES.get(s, s)


sp = trees[~trees["spc_common"].str.contains(NOT_SPECIES, na=True)].copy()
sp["species"] = sp["spc_common"].map(normalize)
sp_counts = (sp.groupby(["species", "year"]).size().unstack("year", fill_value=0)
             .reindex(columns=YEARS, fill_value=0))
net = sp_counts[2015] - sp_counts[1995]
top = pd.concat([net.nlargest(10), net.nsmallest(10)]).sort_values(ascending=False)
species = [{"name": s.title(), "n1995": int(sp_counts.loc[s, 1995]),
            "n2005": int(sp_counts.loc[s, 2005]), "n2015": int(sp_counts.loc[s, 2015]),
            "change": int(v)} for s, v in top.items()]

# --- 7. Write -----------------------------------------------------------------
traj_counts = lambda col: {k: int(v) for k, v in zcta[col].value_counts().items()}
summary = {
    "totals": {str(y): int(totals_all[y]) for y in YEARS},
    "norway_maple": {str(y): int(totals_nm[y]) for y in YEARS},
    "callery_pear": {str(y): int(totals_cp[y]) for y in YEARS},
    "zips": int(len(zcta)),
    "zips_gained": int((zcta["chg_95_15"] > 0).sum()),
    "zips_lost": int((zcta["chg_95_15"] < 0).sum()),
    "trajectory": traj_counts("traj"),
    "nm_trajectory": traj_counts("nm_traj"),
    "cp_trajectory": traj_counts("cp_traj"),
}

out = zcta.rename(columns={ZCOL: "zip"}).copy()
out["area_km2"] = out["area_km2"].round(2)
out["geometry"] = out.to_crs("EPSG:2263").simplify(60).to_crs("EPSG:4326")  # ~60 ft
out.to_file(PUBLIC / "zcta.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)

for fname, obj in [("summary.json", summary), ("species.json", species),
                   ("scatter.json", scatter)]:
    (SRC / fname).write_text(json.dumps(obj, indent=1), encoding="utf-8")

print(json.dumps(summary, indent=1))
print(f"Spearman rho = {rho:.2f}, p = {p:.2g}, n = {len(sc)}")
for s in species:
    print(f"{s['name']:>28} {s['change']:>9,}")
print(f"zcta.geojson: {(PUBLIC / 'zcta.geojson').stat().st_size / 1e6:.1f} MB")
