#%%
# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# -------------------------------
# CONFIGURATION DE L'ONGLET SUR LA PAGE WEB
# -------------------------------
st.set_page_config(
    page_title="Prédiction CO2",
    page_icon="🏎️",
    layout="centered"
)
# -------------------------------
# CHARGEMENT DU MODELE
# -------------------------------
# CHARGEMENT DU MODELE - changer le fichier chargé à partir d'un chemin relatif

# Modèle sauvegardé depuis 07. XGBoost Dataset Prep Afaf.ipynb
# XGBoost optimisé (RandomizedSearchCV) — tous véhicules (électriques inclus)
# R² = 0.9798 | MAE = 4.14 g/km
_base_dir = os.path.dirname(os.path.abspath(__file__))
_default_model_path = os.path.join(_base_dir, "meilleur_modele_xgboost.pkl")
model_path = os.getenv("MODEL_PATH", _default_model_path)
pipeline = joblib.load(model_path)

#pipeline = joblib.load(
#    r"C:\Users\julie\Desktop\Jérôme\Data Scientist\Dossier Formation\JAN26-BDS-CO2\meilleur_modele.pkl"
#)
# -------------------------------
# BARÈME MALUS ÉCOLOGIQUE 2026 (source : L'Argus, applicable au 1er janvier 2026)
# Seuil de déclenchement : 108 g/km — plafond : 80 000 € à partir de 192 g/km
# -------------------------------
MALUS_2026 = {
    108: 50, 109: 75, 110: 100, 111: 125, 112: 150,
    113: 170, 114: 190, 115: 210, 116: 230, 117: 240,
    118: 260, 119: 280, 120: 310, 121: 330, 122: 360,
    123: 400, 124: 450, 125: 540, 126: 650, 127: 740,
    128: 818, 129: 898, 130: 983, 131: 1_074, 132: 1_172,
    133: 1_276, 134: 1_386, 135: 1_504, 136: 1_629, 137: 1_761,
    138: 1_901, 139: 2_049, 140: 2_205, 141: 2_370, 142: 2_544,
    143: 2_726, 144: 2_918, 145: 3_119, 146: 3_331, 147: 3_552,
    148: 3_784, 149: 4_026, 150: 4_279, 151: 4_543, 152: 4_818,
    153: 5_105, 154: 5_404, 155: 5_715, 156: 6_126, 157: 6_637,
    158: 7_248, 159: 7_959, 160: 8_770, 161: 9_681, 162: 10_692,
    163: 11_803, 164: 13_014, 165: 14_325, 166: 15_736, 167: 17_247,
    168: 18_858, 169: 20_569, 170: 22_380, 171: 24_291, 172: 26_302,
    173: 28_413, 174: 30_624, 175: 32_935, 176: 35_346, 177: 37_857,
    178: 40_468, 179: 43_179, 180: 45_990, 181: 48_901, 182: 51_912,
    183: 55_023, 184: 58_134, 185: 61_245, 186: 64_356, 187: 67_467,
    188: 70_578, 189: 73_689, 190: 76_800, 191: 79_911,
}

def get_malus_2026(co2_g_km: float) -> int:
    """Retourne le montant du malus écologique 2026 en euros pour un taux de CO2 donné."""
    co2_int = int(co2_g_km)
    if co2_int < 108:
        return 0
    if co2_int >= 192:
        return 80_000
    return MALUS_2026.get(co2_int, 0)

# -------------------------------
# FONCTION D'AIDE
# On fait un mapping des données entre la donnée affichée à l'écran et la donnée en bdd
# On réindique le lien entre fuel_mode et fuel_type
# -------------------------------
# Mapping :  Paramétrages entre la donnée affichée à l'écran et la donnée en bdd
fuel_type_mapping = {
    "Diesel": "diesel",
    "E85": "e85",
    "Essence": "petrol",
    "Gaz": "gas",
    "Electrique": "electric",
    "Diesel/Electrique": "diesel/electric",
    "Essence/Electrique": "petrol/electric",
    "LPG": "lpg",
    "NG": "ng"   
}

fuel_mode_mapping = {
    "Electrique": "E",
    "Flex-carburant": "F",
    "Hybride": "H",
    "Mono-carburant": "M",
    "Plug-In": "P",
    "Bi-carburant": "B"
}

def get_fuel_category(fuel_mode, fuel_type):
    mode_code = fuel_mode_mapping.get(fuel_mode, "autre")
    type_code = fuel_type_mapping.get(fuel_type, "autre")

    conditions = [
        mode_code == "E",
        (mode_code == "H") & (type_code == "petrol"),
        (mode_code == "M") & (type_code == "petrol"),
        (mode_code == "M") & (type_code == "diesel"),
        (mode_code == "H") & (type_code == "e85"),
        (mode_code == "H") & (type_code == "diesel"),
        (mode_code == "P") & (type_code == "petrol/electric"),
        (mode_code == "P") & (type_code == "diesel/electric"),
        (mode_code == "F") & (type_code == "e85"),
        (mode_code == "B") & (type_code == "e85"),
        (mode_code == "B") & ((type_code == "lpg") | (type_code == "ng")),
        (mode_code == "M") & ((type_code == "lpg") | (type_code == "ng"))
    ]

    choix = [
        "electric","H_petrol","M_petrol","M_diesel","H_e85","H_diesel",
        "P_petrol/electric","P_diesel/electric","F_e85","B_e85","B_gas","M_gas"
    ]

    for cond, val in zip(conditions, choix):
        if cond:
            return val
    return "autre"

# -------------------------------
# INTERFACE
# -------------------------------
# Titre en haut de la page web
st.title("🚗 Prédiction des émissions de CO₂")

# Titre en haut de la barre à gauche pour sélectionner les paramètres
st.sidebar.header("⚙️ Paramètres du véhicule")

# Sélection par une liste déroulante du type de véhicule
fuel_mode = st.sidebar.selectbox(
    "Type de véhicule",
    ["Electrique", "Flex-carburant","Hybride", "Mono-carburant", "Plug-In","Bi-carburant"]
)

# Sélection par une liste déroulante du type de carburant
# Le choix de ce champ est en fonction du champ fuel_mode
# Exemple pour Plug-in on peut seulement séletionner dieseil/elec ou essence/elec
fuel_options_map = {
    "Electrique": ["Electrique"],
    "Flex-carburant": ["Diesel","E85", "Essence" ,"Gaz"],      
    "Hybride": ["Diesel", "E85", "Essence"],                     
    "Mono-carburant": ["Diesel", "Essence" ,"Gaz"],              
    "Plug-In": ["Diesel/Electrique", "Essence/Electrique"],
    "Bi-carburant":["E85", "Gaz"]           
}

fuel_type = st.sidebar.selectbox(
    "Type de carburant",
    fuel_options_map.get(fuel_mode, [])
)
# -------------------------------
# LOGIQUE GRISAGE
# Paramétrage des variables à désactiver en fonction du choix du fuel_type
# -------------------------------
fuel_type_for_model = fuel_type_mapping.get(fuel_type, "autre")

disable_fuel_consumption = fuel_type_for_model in ["electric", "petrol/electric", "diesel/electric"]
disable_electric_params = fuel_type_for_model in ["diesel", "petrol", "gas", "e85"]
# -------------------------------
# CASE A COCHER
# Dans les paramétrages du véhicule, ce sont les 2 choix (liste ou case à cocher)
# -------------------------------
vehicle_category = st.sidebar.selectbox(
    "Catégorie véhicule", 
    ['M1', 'M1G'])

has_innovation = st.sidebar.checkbox(
    "Technologie innovation", 
    value=1,
    disabled=disable_fuel_consumption)

# -------------------------------
# SLIDERS
# Dans les paramétrages du véhicule, ce sont les barres frise pour faire varier la valeur
# Les 2 premières valeurs indiquent le min/max et la 3ème valeur indique la valeur par défaut au lancement de l'appli
# Si disabled --> on désactive la barre ou non pour la sélection
# Exemple : Electric range sera désactiver si disable_electric_param
# Rappel : disable_electric_params = fuel_type in ["diesel", "petrol", "gas", "e85"]
# -------------------------------
electric_range = st.sidebar.number_input(
    "🔋 Autonomie électrique (km)",
    min_value=0,
    max_value=600,
    value=100,
    step=1,
    disabled=disable_electric_params
)

consumption = st.sidebar.number_input(
    "⚡ Consommation électrique (KWh/100km)",
    min_value=0.0,
    max_value=30.0,
    value=15.0,
    step=0.1,
    disabled=disable_electric_params
)

fuel_consumption = st.sidebar.number_input(
    "⛽ Conso carburant (L/100km)",
    min_value=0.0,
    max_value=15.0,
    value=5.0,
    step=0.1, 
    disabled=disable_fuel_consumption
)

engine_power = st.sidebar.number_input(
    "🚀 Puissance moteur (kW)",
    min_value=0,
    max_value=500,
    value=120,
    step=1
    )

mass = st.sidebar.number_input(
    "⚖️ Poids du véhicule (kg)",
    min_value=500,
    max_value=3000,
    value=600,
    step=1
    )

engine_capacity = st.sidebar.number_input(
    "🔩 Cylindrée (cm3)",
    min_value=500,
    max_value=5000,
    value=1600,
    step=1,
    disabled=disable_fuel_consumption
)

co2_reduction_wltp_g_km = st.sidebar.number_input(
    "🌿Réduction des émissions de CO2 (g/km)",
    min_value=0.0,
    max_value=300.0,
    value=5.0,
    step=0.1,
    disabled=disable_fuel_consumption
)
# -------------------------------
# FORCER VALEURS À 0
# Quand on désactive des champs on force les valeurs à 0.
# Pour les véhicules thermiques, on force electric_range et consumption à 0
# -------------------------------
if disable_electric_params:
    electric_range = 0
    consumption = 0

if disable_fuel_consumption:
    fuel_consumption = 0
    has_innovation = False
    engine_capacity = 0
    co2_reduction_wltp_g_km=0
# -------------------------------
# INPUT DATA
# On paramètre les différentes données d'entrées de notre modélisation
# Pour les variables créées, on va réindiquer les formules avec les champs paramétrables dans la page web
# -------------------------------
def prepare_input():
    # Calcul de fuel_category à partir de fuel_mode + fuel_type
    fuel_category = get_fuel_category(fuel_mode, fuel_type)

    # Features dérivées
    specific_power  = engine_power / engine_capacity if engine_capacity > 0 else np.nan
    power_to_weight = engine_power / mass if mass > 0 else np.nan

    # Ordre des colonnes identique à X = df.drop(columns=['co2_wltp_g_km'])
    # dans Notebook4 (après drop de electric_consumption_wh_km_raw, mass_bin, weight_class)
    # Colonnes : vehicle_category, mass_kg, engine_capacity_cm3, engine_power_kw,
    #            electric_consumption_wh_km, co2_reduction_wltp_g_km,
    #            fuel_consumption_L_100km, electric_range_km,
    #            has_innovation, fuel_category, power_to_weight, specific_power
    data = pd.DataFrame([{
        "vehicle_category"           : vehicle_category,
        "mass_kg"                    : float(mass),
        "engine_capacity_cm3"        : float(engine_capacity),
        "engine_power_kw"            : float(engine_power),
        "electric_consumption_wh_km" : float(consumption * 10),
        "co2_reduction_wltp_g_km"    : float(co2_reduction_wltp_g_km),
        "fuel_consumption_L_100km"   : float(fuel_consumption),
        "electric_range_km"          : float(electric_range),
        "has_innovation"             : int(has_innovation),
        "fuel_category"              : fuel_category,
        "power_to_weight"            : power_to_weight,
        "specific_power"             : specific_power,
    }])

    return data
# -------------------------------
# STYLE BOUTON CENTRÉ
# Définition des caractéristiques du bouton qui lancera le calcul
# -------------------------------
st.markdown("""
<style>
div.stButton > button {
    background-color: black; 
    color: white; 
    font-weight: bold; 
    font-size: 18px; 
    width: 220px; 
    height: 60px; 
    border: 5px solid white; 
    border-radius: 12px; 
    transition: all 0.2s ease; 
    left: 50%; 
    transform: translateX(100%);
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# BOUTON CENTRÉ
# Définition des infos dans le bouton et des infos qui seront affichés après le lancement
# -------------------------------
# ✅ Correction : tout dans le même bloc if
if st.button("Lancer la prédiction"):
    if pipeline is None:
        st.stop()

    with st.spinner("Calcul en cours..."):
        input_data = prepare_input()
        prediction = float(pipeline.predict(input_data)[0])
        prediction = max(prediction, 0.0)  # les véhicules électriques → 0 g/km

        st.subheader("Résultat")
        st.metric(label="Émissions CO2 estimées", value=f"{prediction:.1f} g/km")

        if prediction < 50:
            st.success("✅ Très faibles émissions")
        elif prediction < 120:
            st.warning("⚠️ Émissions modérées")
        else:
            st.error("❌ Émissions élevées")

        st.progress(float(min(prediction / 200, 1.0)))

        # --- Malus écologique 2026 ---
        malus = get_malus_2026(prediction)
        st.subheader("💶 Malus écologique 2026")
        if malus == 0:
            st.success(f"✅ Aucun malus — {prediction:.1f} g/km est en dessous du seuil de 108 g/km")
        else:
            montant_formate = f"{malus:,}".replace(",", " ")
            st.metric(label="Montant du malus (barème 2026)", value=f"{montant_formate} €")
            if malus == 80_000:
                st.error("❌ Malus maximum atteint (192 g/km ou plus) — 80 000 €")
            elif malus >= 10_000:
                st.error(f"❌ Malus très élevé pour {int(prediction)} g/km")
            elif malus >= 1_000:
                st.warning(f"⚠️ Malus significatif pour {int(prediction)} g/km")
            else:
                st.warning(f"⚠️ Malus applicable dès {int(prediction)} g/km (seuil 2026 : 108 g/km)")
        st.caption("Source : L'Argus — barème applicable au 1er janvier 2026")

# -------------------------------
# FOOTER
# Défintion des infos qui seront affichées en bas de page
# -------------------------------
st.markdown("---")
st.markdown(
    '<p style="text-align: center; color: gray;">Projet Data Scientist | Prédiction des émissions CO2</p>',
    unsafe_allow_html=True
)
# %%
