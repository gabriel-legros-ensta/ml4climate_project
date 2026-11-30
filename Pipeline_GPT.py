# %% [markdown]
# Pipeline complet : climat horaire -> (mois, region) -> selection -> X/y alignes

# %%
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import xarray as xr
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------
# 0. Parametres
# -----------------------------
DATA_DIR_CLIMATE = Path("data")
DATA_DIR_ENERGY = Path("data")
MASK_PATH = DATA_DIR_CLIMATE / "mask_datagouv_french_regions_merra2_Nx_France.nc"
CLIMATE_TEMPLATE = "merra2_area_selection_output_{}_merra2_2010-2019.nc"
ENERGY_PATH = DATA_DIR_ENERGY / "reseaux_energies_capacityfactor_wind-onshore.csv"

# Selection : pertinence vis-a-vis de y puis suppression des redondances entre X.
MIN_ABS_CORR_WITH_Y = 0.10
MAX_ABS_CORR_BETWEEN_X = 0.95

# Decalage a appliquer a y : y(t + Y_SHIFT_MONTHS) est explique par X(t).
# 0 = meme mois ; 1 = prevision un mois a l'avance.
Y_SHIFT_MONTHS = 0

# -----------------------------
# 1. Utilitaires d'harmonisation
# -----------------------------
def normalize_region_name(value):
    """Cle robuste pour faire correspondre les noms de regions X et y."""
    value = str(value).strip().lower().replace("’", "'")
    value = unicodedata.normalize("NFKD", value)
    value = "".join(c for c in value if not unicodedata.combining(c))
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def to_month_start(index):
    """Force toutes les dates au debut de leur mois."""
    dt = pd.to_datetime(index)
    return dt.to_period("M").to_timestamp("MS")


def open_var(name):
    path = DATA_DIR_CLIMATE / CLIMATE_TEMPLATE.format(name)
    da = xr.open_dataset(path)[name]
    if "time" not in da.dims:
        raise ValueError(f"La variable {name!r} ne contient pas la dimension 'time'.")
    return da

# -----------------------------
# 2. Lecture et feature engineering horaire
# -----------------------------
ds_mask = xr.open_dataset(MASK_PATH, engine="netcdf4")
da_mask = ds_mask["mask"]

u10 = open_var("zonal_wind")
v10 = open_var("meridional_wind")
u_up = open_var("upper_zonal_wind")
v_up = open_var("upper_meridional_wind")
rho = open_var("surface_density")

speed_surface = np.hypot(u10, v10)
speed_upper = np.hypot(u_up, v_up)
direction = np.arctan2(v10, u10)

# Variables physiques candidates. sin/cos rendent la direction cyclique utilisable.
ds_hourly = xr.Dataset({
    "wind_speed_surface": speed_surface,
    "wind_speed_surface_cubed": speed_surface ** 3,
    "wind_speed_upper": speed_upper,
    "surface_density": rho,
    "wind_power_density": 0.5 * rho * speed_upper ** 3,
    "wind_direction_cos": np.cos(direction),
    "wind_direction_sin": np.sin(direction),
})

# Aligne strictement masque et champs sur les coordonnees communes.
ds_hourly, da_mask = xr.align(ds_hourly, da_mask, join="inner")

# -----------------------------
# 3. Geometrie spatiale : grille MERRA-2 -> regions francaises
# -----------------------------
# Le modele voit une observation par (mois, region), pas un objet geometry.
# On conserve region + centroide pour joindre/afficher ensuite sur une carte.
ds_reg_hourly = ds_hourly.groupby(da_mask).mean(skipna=True).rename(mask="region_id")

# Noms associes aux identifiants du masque.
region_names = pd.Series(
    np.asarray(ds_mask["region"].values).astype(str),
    index=pd.Index(ds_reg_hourly["region_id"].values, name="region_id"),
    name="region",
)

# Centroide approximatif des points de grille de chaque region, utile pour scatter/cartographie.
coords = xr.Dataset({"lat": da_mask["lat"], "lon": da_mask["lon"]})
centroids = coords.groupby(da_mask).mean(skipna=True).rename(mask="region_id").to_dataframe()

# -----------------------------
# 4. Agregation temporelle mensuelle : moyenne + variance
# -----------------------------
monthly = ds_reg_hourly.resample(time="MS")
mean_df = monthly.mean(skipna=True).to_dataframe().add_suffix("_mean")
var_df = monthly.var(skipna=True, ddof=1).to_dataframe().add_suffix("_var")
X_all = pd.concat([mean_df, var_df], axis=1).sort_index()

# Ajout des metadonnees spatiales hors features physiques.
X_all = X_all.join(region_names, on="region_id").join(centroids, on="region_id")
X_all["region_key"] = X_all["region"].map(normalize_region_name)

# -----------------------------
# 5. Construction de y et harmonisation espace/temps
# -----------------------------
y_wide = pd.read_csv(ENERGY_PATH, index_col=0, parse_dates=True)
y_wide.index = to_month_start(y_wide.index)
y_wide.columns = [normalize_region_name(c) for c in y_wide.columns]

# Si plusieurs colonnes deviennent identiques apres normalisation, on les moyenne.
y_wide = y_wide.T.groupby(level=0).mean().T

# Passage au format long (time, region_key).
y_long = y_wide.rename_axis(index="time", columns="region_key").stack(dropna=False).rename("capacity_factor")
y_long.index = y_long.index.set_levels(
    [to_month_start(y_long.index.levels[0]), y_long.index.levels[1]],
    level=[0, 1],
)

# Decalage explicite : avec shift=1, la cible du mois suivant est rattachee a X(t).
if Y_SHIFT_MONTHS:
    y_long = y_long.reset_index()
    y_long["time"] = y_long["time"] - pd.offsets.MonthBegin(Y_SHIFT_MONTHS)
    y_long = y_long.set_index(["time", "region_key"])["capacity_factor"]

# -----------------------------
# 6. INTERSECTION, pas concatenation positionnelle
# -----------------------------
model_table = (
    X_all.reset_index()
    .set_index(["time", "region_key"])
    .join(y_long, how="inner")
    .sort_index()
)

feature_cols = [c for c in X_all.columns if c.endswith("_mean") or c.endswith("_var")]
model_table = model_table.dropna(subset=feature_cols + ["capacity_factor"])

if model_table.empty:
    raise ValueError(
        "Intersection X/y vide. Verifier les noms de regions, les dates et Y_SHIFT_MONTHS."
    )

# Diagnostics indispensables pour detecter le decalage ou une mauvaise intersection.
print("Periode commune :", model_table.index.get_level_values("time").min(), "->",
      model_table.index.get_level_values("time").max())
print("Mois communs :", model_table.index.get_level_values("time").nunique())
print("Regions communes :", model_table.index.get_level_values("region_key").nunique())
print("Observations alignees :", len(model_table))

# -----------------------------
# 7. Heatmap et selection de features
# -----------------------------
# Une covariance brute depend des unites. La covariance des variables standardisees
# est la correlation : elle est donc comparable d'une feature a l'autre.
selection_df = model_table[feature_cols + ["capacity_factor"]]
standardized = (selection_df - selection_df.mean()) / selection_df.std(ddof=1)
std_cov = standardized.cov()  # covariance standardisee == correlation de Pearson

plt.figure(figsize=(14, 11))
sns.heatmap(std_cov, cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True)
plt.title("Covariance des variables standardisees (equiv. correlation)")
plt.tight_layout()
plt.savefig("heatmap_covariance_standardisee.png", dpi=180, bbox_inches="tight")
plt.close()

# 7a. Pertinence : lien minimal avec la cible.
relevance = std_cov["capacity_factor"].drop("capacity_factor").abs().sort_values(ascending=False)
relevant = relevance[relevance >= MIN_ABS_CORR_WITH_Y].index.tolist()
if not relevant:
    # Garde au moins la meilleure feature pour ne pas produire X vide.
    relevant = relevance.head(1).index.tolist()

# 7b. Redondance : parmi deux features tres correlees, garder celle la plus liee a y.
selected = []
for feature in relevant:  # deja trie par pertinence decroissante
    if all(abs(std_cov.loc[feature, kept]) < MAX_ABS_CORR_BETWEEN_X for kept in selected):
        selected.append(feature)

X = model_table[selected].copy()
y = model_table["capacity_factor"].copy()
metadata = model_table[["region_id", "region", "lat", "lon"]].copy()

# Assertions d'alignement finales.
assert X.index.equals(y.index)
assert X.index.is_unique and y.index.is_unique
assert not X.isna().any().any() and not y.isna().any()

print("Features retenues :", selected)
print("Shape X :", X.shape, "| Shape y :", y.shape)

# Exports durables. L'index (time, region_key) garantit la correspondance X/y.
X.to_csv("X_monthly_selected.csv")
y.to_csv("y_capacity_factor_aligned.csv")
metadata.to_csv("spatial_metadata.csv")
model_table[selected + ["capacity_factor", "region_id", "region", "lat", "lon"]].to_csv(
    "dataset_model_ready.csv"
)
