# JAN26-BDS-CO2
Projet — Modélisation des Émissions de CO₂
Prédiction des émissions CO₂ (g/km, norme WLTP) à partir de caractéristiques véhicules.

**Équipe :** Lorenzo Marques · Jérôme Moog · Jérémie Perret · Afaf Telbani

---

## Structure

	├── data.csv                                  # Dataset brut
	├── cleaned_co2_dataset_viz.csv               # Dataset nettoyé (visualisation)
	├── cleaned_co2_dataset_model_pret.csv        # Dataset prêt pour la modélisation
	├── Notebook1_projet_CO2_nettoyage_inc.ipynb
	├── Notebook2_projet_CO2_Regression_lineaire.ipynb
	├── Notebook3_projet_CO2_RandomForest_model.ipynb
	└── Notebook4_projet_CO2_XGBoost_model.ipynb

## Notebooks

| \\# | Contenu                                                          |
| --- | ---------------------------------------------------------------- |
| 1   | Nettoyage, feature engineering, export des datasets              |
| 2   | Régression linéaire (simple, multiple, Ridge, Lasso, ElasticNet) |
| 3   | Random Forest + optimisation hyperparamètres                     |
| 4   | XGBoost + optimisation + interprétabilité SHAP                   |

> Exécuter dans l'ordre. Les notebooks 2, 3 et 4 lisent `cleaned_co2_dataset_model_pret.csv` produit par le notebook 1.

## Résultats

| Modèle              | R² test      | MAE (g/km)   | RMSE (g/km)  |
| ------------------- | ------------ | ------------ | ------------ |
| Régression linéaire | 0.916        | 12.90        | 22.56        |
| Random Forest + HP  | 0.979        | 3.62         | 11.22        |
| XGBoost + HP        | **meilleur** | **meilleur** | **meilleur** |

## Stack

`pandas` · `numpy` · `scikit-learn` · `xgboost` · `shap` · `matplotlib` · `seaborn`
