
#%% **********************************************************************************
# 1 - IMPORT DES PACKAGES
# ************************************************************************************
import pandas as pd
import numpy as np
import joblib
from sklearn import ensemble
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import root_mean_squared_error
import os
import matplotlib.pyplot as plt
import math
# ════════════════════════════════════════════════════════════════════════════════════
#%% **********************************************************************************
# 2 - IMPORT DE LA BDD
# ************************************************************************************
df = pd.read_csv("C:\\Users\\julie\\Desktop\\Jérôme\\Data Scientist\\Dossier Formation\\JAN26-BDS-CO2\\cleaned_co2_dataset_V2.csv",
                   sep=",")

df.head()
# ════════════════════════════════════════════════════════════════════════════════════
#%% **********************************************************************************
# 3 - CREATION DES VARIABLES
# ************************************************************************************
#-----------------------------
# Creation power_to_weight
#-----------------------------
df["power_to_weight"] = np.where(
    df["mass_kg"].notna() & (df["mass_kg"] > 0),
    df["engine_power_kw"] / df["mass_kg"],
    np.nan
)
#-----------------------------
# Creation specific_power
#-----------------------------
# Specific power = puissance relative à la cylindrée
# utile surtout pour les véhicules à combustion
df["specific_power"] = np.where(
    df["engine_capacity_cm3"].notna() & (df["engine_capacity_cm3"] > 0),
    df["engine_power_kw"] / df["engine_capacity_cm3"],
    np.nan
)
#-----------------------------
# Creation de fuel category
#-----------------------------
# Recodage de la variable fuel_mode et fuel_type
conditions = [
    df['fuel_mode']=='E',
    (df['fuel_mode']=='H') & (df['fuel_type']=='petrol'),
    (df['fuel_mode']=='M') & (df['fuel_type']=='petrol'),
    (df['fuel_mode']=='M') & (df['fuel_type']=='diesel'),
    (df['fuel_mode']=='H') & (df['fuel_type']=='e85'),
    (df['fuel_mode']=='H') & (df['fuel_type']=='diesel'),
    (df['fuel_mode']=='P') & (df['fuel_type']=='petrol/electric'),
    (df['fuel_mode']=='P') & (df['fuel_type']=='P_diesel/electric'),
    (df['fuel_mode']=='F') & (df['fuel_type']=='e85'),
    (df['fuel_mode']=='B') & (df['fuel_type']=='e85'),
    (df['fuel_mode']=='B') & ((df['fuel_type']=='lpg') | (df['fuel_type']=='ng')),
    (df['fuel_mode']=='M') & ((df['fuel_type']=='lpg') | (df['fuel_type']=='ng'))
]

choix = [
    'electric',
    'H_petrol',
    'M_petrol',
    'M_diesel',
    'H_e85',
    'H_diesel',
    'P_petrol/electric',
    'P_diesel/electric',
    'F_e85',
    'B_e85',
    'B_gas',
    'M_gas'
]

df["fuel_category"]=np.select(conditions, choix, default='autre')
#-----------------------------
# Suppression de fuel_type et fuel_mode
#-----------------------------
df = df.drop(columns=['fuel_type', 'fuel_mode'])
#-----------------------------
# Suppression des lignes où pas d'infos sur la masse
#-----------------------------
df = df.dropna(subset=["mass_kg"])
# ════════════════════════════════════════════════════════════════════════════════════
#%% **********************************************************************************
# 4 - RECODAGE DES TYPES DE VEHICULE - FUEL CLASSIFY
# ************************************************************************************
#-----------------------------
# Pur électrique
#-----------------------------
pure_ev = df["fuel_category"] == "electric"
#-----------------------------
# (électrique pur + hybrides + plug-in hybrides)
#-----------------------------
ev_types = [
    "electric",
    "H_petrol",
    "H_diesel",
    "H_e85",
    "P_petrol/electric",
    "P_diesel/electric"
]
#-----------------------------
# hybrides uniquement
#-----------------------------
hybrid_types = [
    "H_petrol",
    "H_diesel",
    "H_e85",
    "P_petrol/electric",
    "P_diesel/electric"
]
#-----------------------------
# thermiques non hybrides
#-----------------------------
thermal_types = [
    "M_petrol",
    "M_diesel",
    "B_gas",
    "M_gas",
    "F_e85"
]
#-----------------------------
# tous les véhicules avec moteur thermique
#-----------------------------
# = thermiques classiques + hybrides
combustion_types = thermal_types + hybrid_types
# ════════════════════════════════════════════════════════════════════════════════════
#%% **********************************************************************************
# 5 - COHERENCE DES DONNEES - RECODAGE DES VALEURS
# ************************************************************************************
#-----------------------------
# Typologie à recoder
#-----------------------------
is_thermal  = df["fuel_category"].isin(thermal_types)
is_hybrid   = df["fuel_category"].isin(hybrid_types)
is_pure_ev  = df["fuel_category"] == "electric"
#-----------------------------
# Electric range : NA à recoder avant split
#-----------------------------
# Les thermiques purs n'ont pas de moteur électrique → 0
df.loc[is_thermal, "electric_range_km"] = (
    df.loc[is_thermal, "electric_range_km"].fillna(0)
)
#-----------------------------
# Electric consumption : NA à recoder avant split
#-----------------------------
# Idem : pas de conso électrique pour les thermiques purs → 0
df.loc[is_thermal, "electric_consumption_wh_km"] = (
    df.loc[is_thermal, "electric_consumption_wh_km"].fillna(0)
)
#-----------------------------
# co2_reduction_wltp_g_km : NA à recoder avant split
#-----------------------------
# → pas de réduction pour les thermiques purs → 0
df.loc[is_thermal, "co2_reduction_wltp_g_km"] = (
    df.loc[is_thermal, "co2_reduction_wltp_g_km"].fillna(0)
)
#-----------------------------
# fuel_consumption_L_100km : NA à recoder avant split
#-----------------------------
# Les purs électriques ne consomment pas de carburant → 0
df.loc[is_pure_ev, "fuel_consumption_L_100km"] = (
    df.loc[is_pure_ev, "fuel_consumption_L_100km"].fillna(0)
)
#-----------------------------
# Fuel_consumption à 0 pour les véhicules électriques
#-----------------------------
df.loc[df["fuel_category"] == "electric", "fuel_consumption_L_100km"] = 0
#-----------------------------
# co2_reduction_wltp_g_km à 0 pour les véhicules électriques
#-----------------------------
df.loc[df["fuel_category"] == "electric", "co2_reduction_wltp_g_km"] = 0
#-----------------------------
# Engine_capacity : Pas de cylindrée pour les véhicules électriques
#-----------------------------
df.loc[df["fuel_category"] == "electric", "engine_capacity_cm3"] = 0
#-----------------------------
# specific_power : Pas de cylindrée pour les véhicules électriques
#-----------------------------
df.loc[df["fuel_category"] == "electric", "specific_power"] = 0
#-----------------------------
# H_85 : Gestion_temporaire pour H_e85 --> voir la 1ère modélisation
#-----------------------------
df.loc[df["fuel_category"] == "H_e85", "electric_range_km"] = 0
df.loc[df["fuel_category"] == "H_e85", "electric_consumption_wh_km"] = 0
# ════════════════════════════════════════════════════════════════════════════════════
#%% **********************************************************************************
# 6 - ANALYSE DES NA AVANT SPLIT
# ************************************************************************************
missing_percent = df.isnull().mean() * 100
missing_percent = missing_percent.sort_values(ascending=False)
for col, perc in missing_percent.items():
    print(f"{col}: {perc:.2f}% de valeurs manquantes")

df.info()
# ════════════════════════════════════════════════════════════════════════════════════
#%% **********************************************************************************
# 7 - SPLIT DES DONNEES EN TRAIN ET TEST
# ************************************************************************************
target = 'co2_wltp_g_km'
# Features : toutes les colonnes sauf la cible
X = df.drop(columns=[target])
y = df[target]
# Split des données (80% train / 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=321
)
# ════════════════════════════════════════════════════════════════════════════════════
#%% **********************************************************************************
# 8 - FEATURE ENGINEERING + IMPLEMENTATION DES MODELES + ENTRAINEMENT
# ************************************************************************************
#-----------------------------
# Gestion des NA
#-----------------------------
# ── Colonnes à imputer ────────────────────────────────────────
num_cols_to_impute = [
    "co2_reduction_wltp_g_km",
    "electric_range_km",
    "electric_consumption_wh_km",
    "specific_power",
    "fuel_consumption_L_100km",
    "engine_capacity_cm3",
]

group_col = "fuel_category"
# ── Fit sur X_train uniquement ────────────────────────────────
median_by_category = (
    X_train.groupby(group_col)[num_cols_to_impute]
    .median()
)

# ── Fonction d'application ────────────────────────────────────
def apply_group_median_imputer(X, medians, cols, group_col):
    X = X.copy()
    for category in X[group_col].unique():
        mask_category = X[group_col] == category
        for col in cols:
            mask_na = X[col].isna()
            mask = mask_category & mask_na
            if mask.any():
                # Fallback si la catégorie est absente du train
                fill_val = medians.loc[category, col] if category in medians.index else medians[col].median()
                X.loc[mask, col] = fill_val
    return X
# ── Application sur train et test ─────────────────────────────
X_train = apply_group_median_imputer(X_train, median_by_category, num_cols_to_impute, group_col)
X_test  = apply_group_median_imputer(X_test,  median_by_category, num_cols_to_impute, group_col)
#-----------------------------
# Encoder les variables categorielles
#-----------------------------
# ── Définition des encodeurs ──────────────────────────────────
binary_cols = ["has_innovation", "vehicle_category"]
ohe_cols    = ["fuel_category"]

preprocessor = ColumnTransformer(
    transformers=[
        ("binary", OrdinalEncoder(), binary_cols),
        ("ohe",    OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ohe_cols),
    ],
    remainder="passthrough"  # garde les colonnes numériques telles quelles
)
#-----------------------------
# Preprocessing Tronquage symétrique
#-----------------------------
class TroncageSymetrique(BaseEstimator, TransformerMixin):
    def __init__(self, cols, seuil=0.025):
        self.cols = cols
        self.seuil = seuil
        self.bornes_ = {}

    def fit(self, X, y=None):
        # Calcul des bornes sur le train uniquement
        for col in self.cols:
            self.bornes_[col] = (
                X[col].quantile(self.seuil),
                X[col].quantile(1 - self.seuil)
            )
        return self

    def transform(self, X, y=None):
        X = X.copy()
        for col in self.cols:
            low, high = self.bornes_[col]
            X[col] = X[col].clip(lower=low, upper=high)
        return X

# ── Intégration dans un Pipeline tronquage ──────────────────────────────
num_cols_tronc = ["mass_kg", "engine_capacity_cm3",
                  "engine_power_kw", "electric_consumption_wh_km",
                  "co2_reduction_wltp_g_km", "fuel_consumption_L_100km",
                  "electric_range_km", "power_to_weight", "specific_power"]
#-----------------------------
# Comparaison des 3 méthodes
#-----------------------------
resultats = {}
# ════════════════════════════════════════════════════════════════
# Méthode 1 — Standard (imputation médiane uniquement)
# ════════════════════════════════════════════════════════════════
pipeline_1 = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", ensemble.RandomForestRegressor(n_jobs=-1, random_state=321)),
])

pipeline_1.fit(X_train, y_train)
resultats["1 - Standard"] = pipeline_1.score(X_test, y_test)
# ════════════════════════════════════════════════════════════════
# Méthode 2 — Tronquage symétrique + imputation médiane
# ════════════════════════════════════════════════════════════════
pipeline_2 = Pipeline(steps=[
    ("troncage",     TroncageSymetrique(cols=num_cols_tronc, seuil=0.025)),
    ("preprocessor", preprocessor),
    ("model",        ensemble.RandomForestRegressor(n_jobs=-1, random_state=321)),
])

pipeline_2.fit(X_train, y_train)
resultats["2 - Tronquage"] = pipeline_2.score(X_test, y_test)
# ════════════════════════════════════════════════════════════════
# Méthode 3 — Seuils + imputation médiane (suppression hors pipeline)
# ════════════════════════════════════════════════════════════════
# Suppression des outliers sur le train uniquement
seuils_par_type = {
    # ── Electrique pur ───────────────────────────────────────────
    "electric": {
        "electric_consumption_wh_km": (100, 350),
        "electric_range_km":          (100, 800)
    },
    # ── Hybrides rechargeables ───────────────────────────────────
    "P_petrol/electric": {
        "engine_capacity_cm3":        (1000, 3000),
        "electric_consumption_wh_km": (100, 300),
        "electric_range_km":          (30, 130)
    },
    "P_diesel/electric": {
        "engine_capacity_cm3":        (1000, 3000),
        "electric_consumption_wh_km": (100, 300),
        "electric_range_km":          (30, 130)
    },
    # ── Hybrides non rechargeables ───────────────────────────────
    "H_petrol": {
        "engine_capacity_cm3": (1000, 3500)
    },
    "H_diesel": {
        "engine_capacity_cm3": (1000, 3500)
    },
    "H_e85": {
        "engine_capacity_cm3": (1000, 3500)
    },
    # ── Thermiques ───────────────────────────────────────────────
    "M_petrol": {
        "engine_capacity_cm3": (800, 6500)
    },
    "M_diesel": {
        "engine_capacity_cm3": (800, 6500)
    },
    "M_gas": {
        "engine_capacity_cm3": (800, 3000)
    },
    "B_gas": {
        "engine_capacity_cm3": (800, 3000)
    },
    "F_e85": {
        "engine_capacity_cm3": (800, 6500)
    },
}

# Suppression sur X_train uniquement
masque = pd.Series(True, index=X_train.index)

for type_vehicule, seuils in seuils_par_type.items():
    masque_type = X_train["fuel_category"] == type_vehicule
    for col, (low, high) in seuils.items():
        masque_col = (X_train[col] >= low) & (X_train[col] <= high)
        masque &= (~masque_type | masque_col)

X_train_s = X_train[masque]
y_train_s = y_train[masque]

print(f"Lignes supprimées : {len(X_train) - len(X_train_s)}")
print(f"Lignes restantes  : {len(X_train_s)} / {len(X_train)}")

pipeline_3 = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model",        ensemble.RandomForestRegressor(n_jobs=-1, random_state=321)),
])

pipeline_3.fit(X_train_s, y_train_s)
resultats["3 - Seuils"] = pipeline_3.score(X_test, y_test)
# ════════════════════════════════════════════════════════════════════════════════════
#%% **********************************************************************************
# 9 - PREDICTIONS + EVALUATION DES MODELES
# ************************************************************************************
pipelines = {
    "1 - Standard"  : (pipeline_1, X_test,   y_test),
    "2 - Tronquage" : (pipeline_2, X_test,   y_test),
    "3 - Seuils"    : (pipeline_3, X_test,   y_test),
}

print("═" * 70)
print(f"{'Méthode':<20} {'MSE':>10} {'RMSE':>10} {'MAE':>10} {'R²':>10}")
print("─" * 70)

for nom, (pipe, X_t, y_t) in pipelines.items():
    y_pred = pipe.predict(X_t)
    print(f"{nom:<20}"
          f"{mean_squared_error(y_t, y_pred):>10.2f}"
          f"{root_mean_squared_error(y_t, y_pred):>10.2f}"
          f"{mean_absolute_error(y_t, y_pred):>10.2f}"
          f"{r2_score(y_t, y_pred):>10.4f}")

print("═" * 70)
#%% **********************************************************************************
# 10 - ENREGISTRER LES 3 MODELES
# ************************************************************************************
print("Dossier d'enregistrement :", os.getcwd())
# ════════════════════════════════════════════════════════════════
# Sauvegarde
# ════════════════════════════════════════════════════════════════
joblib.dump(pipeline_1, "pipeline_standard.pkl")
joblib.dump(pipeline_2, "pipeline_tronquage.pkl")
joblib.dump(pipeline_3, "pipeline_seuils.pkl")
# ════════════════════════════════════════════════════════════════
# Rechargement + vérification
# ════════════════════════════════════════════════════════════════
pipeline_1_loaded = joblib.load("pipeline_standard.pkl")
pipeline_2_loaded = joblib.load("pipeline_tronquage.pkl")
pipeline_3_loaded = joblib.load("pipeline_seuils.pkl")

print("Pipeline 1 OK :", pipeline_1_loaded.predict(X_test).shape)
print("Pipeline 2 OK :", pipeline_2_loaded.predict(X_test).shape)
print("Pipeline 3 OK :", pipeline_3_loaded.predict(X_test).shape)
# ════════════════════════════════════════════════════════════════════════════════════
#%% **********************************************************************************
# 11 - ANALYSE LA DIFFERENCE ENTRE LES PREDICTIONS ET LES VALEURS REELLES
# ************************************************************************************
results = X_test.copy()
results["y_real"]  = y_test.values
results["y_pred"]  = y_pred

# Résultats par fuel_category avec des graphiques
print(results.groupby("fuel_category")[["y_real", "y_pred"]].mean())

results["residus"] = results["y_real"] - results["y_pred"]

categories = results["fuel_category"].unique()

n_cats = len(categories)
n_cols = 2
n_rows = math.ceil(n_cats / n_cols)

fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, n_rows * 4))
axes = axes.flatten()

for i, cat in enumerate(categories):
    data = results[results["fuel_category"] == cat]["residus"]
    axes[i].hist(data, bins=30, edgecolor="black")
    axes[i].axvline(0, color="red", linestyle="--", label="0")
    axes[i].set_title(cat)
    axes[i].set_xlabel("Résidus (réel - prédit)")
    axes[i].legend()

for j in range(n_cats, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Distribution des résidus par fuel_category", fontsize=14)
plt.tight_layout()
plt.show()