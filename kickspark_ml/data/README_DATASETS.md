# Jeux de données Kaggle — KICKSPARK ML

Le pipeline `eda_and_train.py` exploite 3 jeux de données complémentaires :

1. **Base centrale (`project_management_risk.csv`)** — *Project Management Risk Raw (Kaggle)* :
   - Entraîne le classifieur principal (Succès vs Échec).
   - Enrichi avec la colonne `Country` (Afrique dont Tunisie/Maroc/Algérie/Égypte, Europe, Amérique, MENA) et `Region` pour couvrir un contexte mondial et supporter la conversion automatique des devises vers `USD`.

2. **Analyse détaillée des coûts (`cost_monitoring.csv`)** — *Cost Monitoring Dataset (Kaggle)* :
   - Entraîne les régresseurs secondaires (`actual_cost_usd` et `delay_days`) à partir de `labor_cost`, `material_cost`, `equipment_cost`, `labor_hours`, `efficiency_score` et `Planned_Budget_USD`.

3. **Validation géographique (`civil_engineering_global.csv`)** — *Civil Engineering Global Project Dataset (Kaggle)* :
   - Évalue la capacité de généralisation du modèle sur les continents Europe, Afrique et Amérique (`is_good`, `Project_Cost_USD`, `Years_Experience`, `Overtime_Hours`).

> **Fallback automatique** : Si vous ne placez pas vos propres CSV Kaggle dans ce dossier `data/`, le script `generate_datasets.py` crée automatiquement ces 3 fichiers CSV avec des distributions réalistes et des valeurs manquantes contrôlées afin que le projet soit immédiatement exécutable.
