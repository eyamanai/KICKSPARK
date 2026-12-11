# Rapport de Mini-Projet Machine Learning — KICKSPARK

**Établissement :** Institut Supérieur d'Informatique du Kef (ISI Kef)  
**Filière :** L3 Informatique — Année Universitaire 2025–2026  
**Matière :** Machine Learning (Enseignante : Raouia BOUABDALLAH)  
**Projet :** *KICKSPARK — Système Intelligent de Prédiction du Succès et d'Analyse des Coûts de Projets*

---

## 1. Introduction et objectif du projet

Lancer un projet entrepreneurial, technologique ou d'ingénierie comporte une incertitude majeure : maîtriser simultanément les risques opérationnels, les ressources humaines, le calendrier et le budget. L'objectif du projet **KICKSPARK** est de concevoir une chaîne complète de Machine Learning, depuis l'analyse exploratoire des données jusqu'au déploiement d'une API Flask connectée à une application web interactive.

Le système répond à deux questions complémentaires :
1. **Classification (Succès vs Échec) :** Quelle est la probabilité de réussite du projet compte tenu de son secteur, de sa méthodologie, de la taille et de l'expérience de l'équipe, de sa complexité, de sa localisation et de son budget ?
2. **Régression financière (Cost Monitoring) :** Quel sera le coût réel final du projet (`actual_cost_usd`), le risque de dépassement budgétaire (`cost_variance`) et le retard potentiel (`delay_days`) ?

---

## 2. Description des jeux de données

Le projet s'appuie sur **trois jeux de données complémentaires** issus de Kaggle (avec un générateur fidèle et déterministe en fallback dans `data/generate_datasets.py`) :

1. **Base centrale — *Project Management Risk Raw* (`2 500` projets, `18` variables) :**
   - Variables numériques : `Project_Budget_USD`, `Team_Size`, `Duration_Days`, `Process_Maturity`, `Launch_Month`.
   - Variables catégorielles : `Project_Type`, `Methodology`, `Complexity`, `Resource_Availability`, `Human_Resources`, `Experience_Level`, `Cost_Variance_Category`, `Efficiency_Category`, `Country` (enrichissement géographique Afrique/Europe/Amérique/MENA).
   - Cible binaire : `Success` (`1` = Succès, `0` = Échec).
   - Valeurs manquantes (~2,5% sur 4 colonnes) imputées proprement par médiane et mode dans le `ColumnTransformer`.

2. **Analyse détaillée des coûts — *Cost Monitoring Dataset* (`2 000` projets, `13` variables) :**
   - Variables : `Planned_Budget_USD`, `labor_cost`, `material_cost`, `equipment_cost`, `labor_hours`, `material_usage`, `equipment_hours`, `efficiency_score`, `Sector`.
   - Cibles de régression : `actual_cost_usd` et `delay_days`.

3. **Validation de généralisation — *Civil Engineering Global Project Dataset* (`1 500` projets, `10` variables) :**
   - Évalue la robustesse géographique sur trois régions (`Africa`, `Europe`, `Americas`) avec `Project_Cost_USD`, `Years_Experience`, `Overtime_Hours` et la cible `is_good`.

**Justification des variables et prétraitement :**
Les matrices de corrélation (`01_eda_correlations_risk.png`) et distributions (`02_eda_distributions_budget.png`, `03_eda_team_resources_success.png`) montrent que l'efficacité de l'équipe (`Efficiency_Category`), la disponibilité des ressources (`Resource_Availability`), la maîtrise des écarts budgétaires (`Cost_Variance_Category`) et le niveau d'expérience (`Experience_Level`) sont les déterminants principaux du succès. Les montants saisis en devises locales (`TND`, `EUR`, `MAD`, `GBP`, etc.) sont convertis en `USD` avant l'inférence.

---

## 3. Modélisation et justification des modèles choisis

Le prétraitement est encapsulé dans un `Pipeline` Scikit-Learn avec `ColumnTransformer` :
- **Variables numériques :** `SimpleImputer(strategy="median")` suivi de `StandardScaler()`.
- **Variables catégorielles :** `SimpleImputer(strategy="most_frequent")` suivi de `OneHotEncoder(handle_unknown="ignore")`.
- **Découpage :** `train_test_split(..., test_size=0.20, random_state=42, stratify=y)`.

Cinq algorithmes de classification ont été comparés :
- *Decision Tree* (interprétable mais sensible à la variance)
- *K-Nearest Neighbors (k=11)* (sensible à la dimensionnalité après encodage)
- *Logistic Regression* (référence linéaire solide)
- *Random Forest* (220 arbres, robuste au surapprentissage)
- *Gradient Boosting* (180 estimateurs, `learning_rate=0.06`, `max_depth=4`)

Le **Gradient Boosting Classifier** a été retenu comme modèle principal car il offre le meilleur compromis F1-score / précision / rappel pour capturer les interactions non linéaires entre complexité, budget et disponibilité des ressources. Pour l'estimation financière, le **Gradient Boosting Regressor** surpasse la régression linéaire et la forêt aléatoire sur les coûts non linéaires.

---

## 4. Évaluation des modèles et interprétation

### 4.1 Classification (Jeu de test, n = 500)
Les métriques exportées dans `model/metrics.json` montrent une excellente performance :
- **Gradient Boosting :** Accuracy = **83,4%**, Precision = **86,0%**, Recall = **91,6%**, F1-score = **88,7%**, ROC-AUC = **0,876**.
- La matrice de confusion et la courbe ROC (`05_confusion_matrix_roc.png`) confirment un très faible taux de faux négatifs tout en conservant une précision élevée.

### 4.2 Régression des coûts et graphique des résidus
- **Gradient Boosting Regressor (`actual_cost_usd`) :** MAE = **1 004,95 USD**, RMSE = **1 543,50 USD**, **R² = 0,9898**.
- **Modèle de retard (`delay_days`) :** MAE = **2,87 jours**, RMSE = **3,99 jours**.
- **Analyse du graphique des résidus (`07_residuals_plot.png`) :** Les résidus sont centrés autour de `0` de manière homogène sans structure parabolique, attestant que le modèle a bien capturé les dérives non linéaires liées à l'efficacité et au secteur.

### 4.3 Généralisation mondiale (3e Dataset)
La validation croisée géographique (`08_global_generalization.png`) confirme des performances stables entre l'**Afrique** (F1 = 0,782), l'**Europe** (F1 = 0,771) et les **Amériques** (F1 = 0,738).

---

## 5. Déploiement du modèle (API Flask + Application Web KICKSPARK)

### 5.1 API Flask (`api/app.py`)
Sauvegardés avec `joblib`, les pipelines `success_model.pkl` et `cost_model.pkl` sont servis via trois endpoints CORS :
- `GET /health` : vérification des modèles chargés.
- `GET /metrics` : exposition des métriques réelles issues de l'entraînement.
- `POST /predict` : réception du JSON complet du projet, conversion en USD, prédiction de probabilité, calcul du coût final et retard, estimation locale de l'impact des variables et génération de suggestions d'optimisation chiffrées.

### 5.2 Application Web (`web/`)
L'interface **KICKSPARK** en 3 pages (`index.html` → `index2.html` → `index3.html`) permet une expérience utilisateur fluide :
1. **Accueil (`index.html`) :** Présentation et accès direct au diagnostic.
2. **Formulaire (`index2.html` + `conf2.js`) :** Saisie complète (identité, secteur, méthodologie, pays/devise avec synchronisation automatique, budget, ventilation `labor_cost`/`material_cost`/`equipment_cost`, dates, expérience) et appel asynchrone `fetch` vers `POST /predict`.
3. **Tableau de bord (`index3.html` + `conf3.js`) :** Jauge animée `#gaugeArc`, impacts divergents des variables, 4 points forts dynamiques, métriques réelles du modèle, facteurs de risque et **simulateur interactif** recalculant la jauge en temps réel au clic sur les suggestions d'optimisation.

---

## 6. Conclusion et pistes d'amélioration

Le mini-projet **KICKSPARK** couvre l'intégralité du cycle de vie d'un projet de Machine Learning : exploration statistique multi-datasets, comparaison rigoureuse de modèles, évaluation complète (classification, régression, résidus, généralisation), exposition via API REST Flask et intégration dans une application web ergonomique.

**Pistes d'amélioration :**
- Intégration de modèles de NLP (analyse sémantique de la description texte du projet via embeddings).
- Connexion à des taux de change temps réel via API financière.
- Calibration probabiliste (Platt Scaling / Isotonic Regression) et suivi continu des dérives en production.
