# 🚗 Prédiction des émissions CO₂ des véhicules neufs en Europe

> **Modélisation ML des émissions CO₂ (g/km, norme WLTP) à partir des caractéristiques techniques des véhicules — avec estimation du malus écologique applicable.**

**Équipe :** Lorenzo Marques · Jérôme Moog · Jérémie Perret · Afaf Telbani  
**Contexte :** Projet fil rouge · Certification Data Science & Machine Learning — Datascientest × MINES Paris – PSL & Sorbonne Université

---

## 🎯 Résultats clés

| Modèle | R² test | MAE (g/km) | RMSE (g/km) |
|---|---|---|---|
| Régression linéaire (baseline) | 0.916 | 12.90 | 22.56 |
| Random Forest + HP | 0.979 | 3.62 | 11.22 |
| **XGBoost + HP (modèle final)** | **0.978** | **4.48** | **—** |

**→ Erreur moyenne < 5 g/km**, suffisamment précis pour estimer le montant du malus écologique d'un véhicule donné.  
**→ Gain vs baseline : MAE divisée par 3,5**

---

## 📋 Contexte

Face aux exigences du **Règlement UE 2019/631** (réduction de 100 % des émissions CO₂ pour les véhicules neufs d'ici 2035) et au système de **bonus-malus écologique** français, la capacité à anticiper les émissions d'un véhicule représente un enjeu concret pour les constructeurs et les consommateurs.

**Objectif :** Développer un modèle prédictif des émissions CO₂ à partir des caractéristiques techniques des véhicules, et l'utiliser pour estimer le malus applicable lors de la mise sur marché.

---

## 📊 Données

- **Source :** Agence Européenne pour l'Environnement (AEE) — données open source
- **Périmètre brut :** ~11 millions d'immatriculations, 29 pays européens, millésime 2023
- **Dataset final (après nettoyage) :** 220 853 observations × 13 variables explicatives
- **Variable cible :** émissions CO₂ en g/km (norme WLTP)

---

## ⚙️ Pipeline

```
Données brutes (11M lignes)
        │
        ▼
Notebook 1 — Nettoyage & Feature Engineering
  · Sélection des variables pertinentes
  · Traitement des valeurs manquantes (imputation par médiane groupée)
  · Détection et traitement des valeurs aberrantes (seuils métier)
  · Contrôle de cohérence physique (ex : véhicule électrique avec fuel_consumption)
  · Feature engineering : power_to_weight · specific_power · has_innovation · classify_fuel
  · Déduplication → 220 853 observations × 13 variables
        │
        ▼
Notebook 2 — Régression linéaire (baseline)
  · Simple, multiple, Ridge, Lasso, ElasticNet
  · R² = 0.916 / MAE = 12.90 g/km
        │
        ▼
Notebook 3 — Random Forest
  · Optimisation hyperparamètres (GridSearchCV)
  · R² = 0.979 / MAE = 3.62 g/km
        │
        ▼
Notebook 4 — XGBoost (modèle final)
  · Gestion native des valeurs manquantes
  · Optimisation RandomizedSearchCV (30 combinaisons, CV 5 plis)
  · Interprétabilité SHAP
  · R² = 0.978 / MAE = 4.48 g/km ✅
```

---

## 🔑 Feature Engineering

| Variable créée | Description |
|---|---|
| `power_to_weight` | Rapport puissance/masse — compare les véhicules de gabarits différents |
| `specific_power` | Efficacité moteur — puissance / cylindrée |
| `has_innovation` | Variable binaire — présence d'une technologie de réduction CO₂ |
| `classify_fuel` | Regroupement des typologies de carburant (thermique, électrique, hybride, gaz) |

---

## 📈 Variables les plus influentes (XGBoost — feature importance)

1. `electric_consumption_wh_km` — ~42 % du gain
2. `fuel_category_electric` — ~41 % du gain
3. `fuel_consumption_L_100km` — ~4 %
4. `engine_capacity_cm3`, `mass_kg`, `engine_power_kw` — contributions plus limitées mais non négligeables

---

## 🗂️ Structure du repo

```
├── data.csv                                    # Dataset brut (AEE 2023)
├── cleaned_co2_dataset_viz.csv                 # Dataset nettoyé (visualisation)
├── cleaned_co2_dataset_model_pret.csv          # Dataset prêt pour modélisation
├── Notebook1_projet_CO2_nettoyage_inc.ipynb    # Nettoyage & feature engineering
├── Notebook2_projet_CO2_Regression_lineaire.ipynb
├── Notebook3_projet_CO2_RandomForest_model.ipynb
└── Notebook4_projet_CO2_XGBoost_model.ipynb
```

> ⚠️ **Exécuter les notebooks dans l'ordre.** Les notebooks 2, 3 et 4 lisent `cleaned_co2_dataset_model_pret.csv` produit par le notebook 1.

---

## 🛠️ Stack technique

`Python` · `pandas` · `numpy` · `scikit-learn` · `xgboost` · `shap` · `matplotlib` · `seaborn`

---

## 🚀 Reproduire le projet

```bash
git clone https://github.com/Perrje/co2-emissions-prediction-projet.git
cd co2-emissions-prediction-projet
pip install -r requirements.txt  # ou installer manuellement les librairies ci-dessus
# Lancer Jupyter et exécuter les notebooks dans l'ordre
```

---

## 📌 Pistes d'amélioration identifiées

- Modèle dédié aux hybrides rechargeables (sous-représentés, MAE plus élevée)
- Compilation multi-années pour un jeu d'entraînement plus représentatif
- Enrichissement par base de données externes (correction des valeurs aberrantes)
- Exploration Optuna / BayesSearchCV pour l'optimisation des hyperparamètres
- Interface Streamlit pour prédire le CO₂ et le malus d'un véhicule à la volée
