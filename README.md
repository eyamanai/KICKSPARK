# KICKSPARK
MACHINE LEARNING &amp; ANALYSE PRÉDICTIVE
# KICKSPARK ML — Prédiction de Succès, Analyse des Coûts & Déploiement Web

**Mini-Projet Machine Learning — Institut Supérieur d'Informatique du Kef (ISI Kef)**  
**Filière L3 | Année Universitaire 2025–2026 |**

## 1. Architecture du projet (`kickspark_ml/`)

```text
kickspark_ml/
├── data/
│   ├── README_DATASETS.md
│   ├── generate_datasets.py             # Chargement Kaggle + fallback réaliste automatique
│   ├── project_management_risk.csv      # Dataset 1 : Succès / Échec + Country
│   ├── cost_monitoring.csv              # Dataset 2 : Ventilation coûts, variance, retards
│   └── civil_engineering_global.csv     # Dataset 3 : Généralisation Afrique/Europe/Amérique
├── model/
│   ├── success_model.pkl                # Pipeline Scikit-Learn (Classification Succès)
│   ├── cost_model.pkl                   # Pipelines Régression (Coût réel & Retard)
│   └── metrics.json                     # Métriques réelles (Accuracy, Precision, Recall, F1, RMSE, AUC)
├── outputs/
│   └── plots/                           # 8 graphiques EDA, comparaison, ROC, résidus & généralisation
├── api/
│   ├── app.py                           # API Flask (/health, /metrics, /predict)
│   └── test_api.py                      # Tests automatisés de l'API
├── web/
│   ├── index.html, style.css, conf.js   # Page d'accueil KICKSPARK
│   ├── index2.html, style2.css, conf2.js# Formulaire Diagnostic Global de Projet
│   └── index3.html, style3.css, conf3.js# Tableau de bord résultats + simulations interactives
├── report/
│   ├── rapport_mini_projet.md           # Trame complète du rapport en 6 sections
│   ├── generate_report_pdf.py           # Générateur automatique du PDF
│   └── rapport_mini_projet.pdf          # Rapport final prêt pour Classroom
├── eda_and_train.py                     # Étapes 1, 2 et 3 (EDA + Entraînement + Évaluation)
├── requirements.txt                     # Dépendances Python
└── README.md
```

---

## 2. Installation & Exécution pas à pas

### Étape 1 — Installer les dépendances Python
```bash
pip install -r requirements.txt
```

### Étape 2 — Analyse exploratoire (EDA), comparaison et entraînement des modèles
```bash
python3 eda_and_train.py
```
Ce script :
- Charge les 3 datasets depuis `data/` (ou les génère automatiquement s'ils sont absents).
- Produit les 8 graphiques Seaborn/Matplotlib dans `outputs/plots/`.
- Compare 5 classifieurs (`Decision Tree`, `KNN`, `Logistic Regression`, `Random Forest`, `Gradient Boosting`) et 3 régresseurs (`Linear Regression`, `Random Forest Regressor`, `Gradient Boosting Regressor`).
- Exporte `model/success_model.pkl`, `model/cost_model.pkl` et `model/metrics.json`.

### Étape 3 — Tester l'API Flask
```bash
python3 api/test_api.py
```

### Étape 4 — Lancer l'API Flask (port 5000)
```bash
python3 api/app.py
```

### Étape 5 — Lancer l'application web KICKSPARK
Dans un second terminal :
```bash
cd web
python3 -m http.server 8000
```
Puis ouvrez `http://127.0.0.1:8000/index.html` dans votre navigateur.

---

## 3. Documentation de l'API Flask

### `GET /health`
Vérifie l'état de l'API et les modèles chargés :
```bash
curl http://127.0.0.1:5000/health
```

### `GET /metrics`
Retourne les métriques réelles d'évaluation issues de `model/metrics.json` :
```bash
curl http://127.0.0.1:5000/metrics
```

### `POST /predict`
**Format JSON d'entrée** (envoyé par `index2.html` via `conf2.js`) :
```json
{
  "name": "EcoSense Smart Air Monitor",
  "description": "Capteur IoT de qualité d'air pour cafés et bureaux.",
  "main_category": "Technology",
  "methodology": "Agile",
  "location": "Café / Entreprise",
  "category": "Medium",
  "resources": "High",
  "country": "TN",
  "currency": "TND",
  "team_size": 12,
  "human": "High",
  "goal": 35000,
  "variance": "Neutral",
  "efficiency": "High",
  "labor_cost": 16000,
  "material_cost": 9000,
  "equipment_cost": 6000,
  "labor_hours": 420,
  "launched": "2026-05-01",
  "deadline": "2026-06-05",
  "duration_days": 35,
  "experience": "quarter"
}
```

**Commande `curl` de test** :
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"name":"EcoSense","main_category":"Technology","methodology":"Agile","category":"Medium","resources":"High","country":"TN","currency":"TND","team_size":12,"human":"High","goal":35000,"variance":"Neutral","efficiency":"High","labor_cost":16000,"material_cost":9000,"equipment_cost":6000,"labor_hours":420,"duration_days":35,"experience":"quarter"}'
```

**Format JSON de sortie** :
- `success_probability` (int, 0–99) & `status_label`
- `currency_conversion` (`currency`, `rate_to_usd`, `goal_local`, `goal_usd`)
- `cost_analysis` (`predicted_actual_cost_local`, `overrun_pct`, `predicted_delay_days`)
- `key_variable_impacts` (4 axes avec deltas positifs/négatifs calculés localement sur le modèle)
- `strengths` (4 cartes dynamiques)
- `model_metrics` (`accuracy`, `precision`, `recall`, `f1_score`)
- `risk_factors` (Top 3 risques chiffrés)
- `optimization_suggestions` (3 leviers avec gain de probabilité estimé par le modèle ML)
