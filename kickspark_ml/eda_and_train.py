"""
KICKSPARK ML — Étapes 1, 2 et 3 : EDA, Comparaison de Modèles et Évaluation Complète
Mini-Projet Machine Learning — ISI Kef (Filière L3, AU 2025-2026)

Exécution :
    python3 eda_and_train.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from data.generate_datasets import load_or_generate_all  # noqa: E402

PLOTS_DIR = ROOT_DIR / "outputs" / "plots"
MODEL_DIR = ROOT_DIR / "model"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({
    "figure.dpi": 140,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


def describe_dataset(name: str, df: pd.DataFrame) -> dict:
    """Affiche et retourne les statistiques descriptives et valeurs manquantes d'un dataset."""
    print(f"\n{'=' * 72}")
    print(f"DATASET : {name}")
    print(f"Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    print("\nTypes de variables :")
    print(df.dtypes.to_string())
    missing = df.isna().sum()
    missing_nonzero = missing[missing > 0]
    print("\nValeurs manquantes :")
    if len(missing_nonzero) == 0:
        print("  Aucune valeur manquante.")
    else:
        print(missing_nonzero.to_string())
    print("\nStatistiques descriptives (numériques) :")
    print(df.describe().round(2).to_string())
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": {k: int(v) for k, v in missing.items() if v > 0},
    }


def run_step1_eda(df_risk: pd.DataFrame, df_cost: pd.DataFrame, df_global: pd.DataFrame) -> dict:
    """Étape 1 : Analyse exploratoire, corrélations et visualisations Seaborn/Matplotlib."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "project_management_risk": describe_dataset("1. Project Management Risk Raw (Kaggle + Country)", df_risk),
        "cost_monitoring": describe_dataset("2. Cost Monitoring Dataset (Kaggle)", df_cost),
        "civil_engineering_global": describe_dataset("3. Civil Engineering Global Dataset (Kaggle)", df_global),
    }

    # --- Plot 1 : Matrices de corrélation (Dataset 1 & Dataset 2) ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    risk_num = df_risk.copy()
    risk_num["Complexity_Num"] = risk_num["Complexity"].map({"Low": 1, "Medium": 2, "High": 3, "Very High": 4})
    risk_num["Resources_Num"] = risk_num["Resource_Availability"].map({"Low": 1, "Medium": 2, "High": 3})
    risk_num["Human_Num"] = risk_num["Human_Resources"].map({"Low": 1, "Medium": 2, "High": 3})
    risk_num["Experience_Num"] = risk_num["Experience_Level"].map({"Junior": 0, "Senior": 1})
    risk_num["Efficiency_Num"] = risk_num["Efficiency_Category"].map({"Low": 1, "Medium": 2, "High": 3})
    risk_num["Variance_Num"] = risk_num["Cost_Variance_Category"].map({
        "Negative": -1, "Neutral": 0, "Slight": 1, "High": 2, "Critical": 3
    })

    corr1_cols = [
        "Project_Budget_USD", "Team_Size", "Duration_Days", "Process_Maturity",
        "Complexity_Num", "Resources_Num", "Human_Num", "Experience_Num",
        "Efficiency_Num", "Variance_Num", "Success",
    ]
    sns.heatmap(
        risk_num[corr1_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        ax=axes[0],
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Corrélations — Project Management Risk (Dataset 1)")

    corr2_cols = [
        "Planned_Budget_USD", "labor_cost", "material_cost", "equipment_cost",
        "labor_hours", "efficiency_score", "cost_variance", "delay_days", "actual_cost_usd",
    ]
    sns.heatmap(
        df_cost[corr2_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=axes[1],
        cbar_kws={"shrink": 0.8},
    )
    axes[1].set_title("Corrélations — Cost Monitoring (Dataset 2)")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_eda_correlations_risk.png")
    plt.close(fig)

    # --- Plot 2 : Distributions Budgets & Coûts selon Succès ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    df_plot1 = df_risk.dropna(subset=["Project_Budget_USD"]).copy()
    df_plot1["Statut"] = df_plot1["Success"].map({1: "Succès", 0: "Échec"})

    sns.histplot(
        data=df_plot1,
        x="Project_Budget_USD",
        hue="Statut",
        bins=35,
        kde=True,
        palette={"Succès": "#10b981", "Échec": "#f55536"},
        ax=axes[0],
    )
    axes[0].set_title("Distribution du Budget (USD) selon le Statut du Projet")
    axes[0].set_xlabel("Budget du Projet (USD)")
    axes[0].set_ylabel("Nombre de projets")

    sns.boxplot(
        data=df_cost,
        x=pd.cut(df_cost["efficiency_score"].fillna(68), bins=[0, 50, 75, 100], labels=["Faible (<50)", "Moyen (50-75)", "Élevé (>75)"]),
        y="cost_variance",
        palette=["#f55536", "#facc15", "#6ee7b7"],
        ax=axes[1],
    )
    axes[1].axhline(0, color="#111827", linestyle="--", linewidth=1)
    axes[1].set_title("Écart Budgétaire (%) selon le Score d'Efficacité")
    axes[1].set_xlabel("Score d'Efficacité Équipe")
    axes[1].set_ylabel("Cost Variance (%)")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_eda_distributions_budget.png")
    plt.close(fig)

    # --- Plot 3 : Relations Équipe, Complexité, Ressources & Taux de Succès ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    sns.barplot(
        data=df_risk,
        x="Complexity",
        y="Success",
        order=["Low", "Medium", "High", "Very High"],
        palette="viridis",
        ax=axes[0],
        errorbar=None,
    )
    axes[0].set_title("Taux de Succès par Complexité")
    axes[0].set_ylabel("Taux de Succès")
    axes[0].set_ylim(0, 1)

    sns.barplot(
        data=df_risk,
        x="Resource_Availability",
        y="Success",
        hue="Experience_Level",
        order=["Low", "Medium", "High"],
        palette={"Junior": "#f55536", "Senior": "#7526e3"},
        ax=axes[1],
        errorbar=None,
    )
    axes[1].set_title("Succès : Disponibilité Ressources & Expérience")
    axes[1].set_ylabel("Taux de Succès")
    axes[1].set_ylim(0, 1)

    sns.violinplot(
        data=df_risk.dropna(subset=["Team_Size"]),
        x=df_risk.dropna(subset=["Team_Size"])["Success"].map({0: "Échec", 1: "Succès"}),
        y="Team_Size",
        palette={"Échec": "#f55536", "Succès": "#6ee7b7"},
        ax=axes[2],
    )
    axes[2].set_title("Taille d'Équipe selon le Statut")
    axes[2].set_xlabel("Statut du Projet")
    axes[2].set_ylabel("Taille de l'Équipe (pers.)")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_eda_team_resources_success.png")
    plt.close(fig)

    print("\n[Étape 1] Graphiques EDA sauvegardés dans outputs/plots/.")
    return summary


def run_step2_and_3_classification(df_risk: pd.DataFrame) -> tuple[Pipeline, dict]:
    """Étapes 2 & 3 : Prétraitement, comparaison de 5 modèles de classification, évaluation complète."""
    feature_cols_num = [
        "Project_Budget_USD",
        "Team_Size",
        "Duration_Days",
        "Process_Maturity",
        "Launch_Month",
    ]
    feature_cols_cat = [
        "Project_Type",
        "Methodology",
        "Complexity",
        "Resource_Availability",
        "Human_Resources",
        "Experience_Level",
        "Cost_Variance_Category",
        "Efficiency_Category",
        "Country",
    ]
    feature_cols = feature_cols_num + feature_cols_cat

    X = df_risk[feature_cols].copy()
    y = df_risk["Success"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                feature_cols_num,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                feature_cols_cat,
            ),
        ]
    )

    candidates = {
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=12, random_state=42),
        "KNN (k=11)": KNeighborsClassifier(n_neighbors=11, weights="distance"),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=220, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.06, max_depth=4, random_state=42
        ),
    }

    comparison_results = []
    trained_pipelines = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print(f"\n{'=' * 72}")
    print("ÉTAPE 2 & 3 : COMPARAISON DES MODÈLES DE CLASSIFICATION (Train 80% / Test 20%)")
    for name, clf in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean()
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)

        comparison_results.append({
            "model": name,
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
            "cv_f1": round(float(cv_f1), 4),
        })
        trained_pipelines[name] = pipe
        print(
            f"  {name:<20} | Acc={acc:.3f} | Prec={prec:.3f} | Rec={rec:.3f} | "
            f"F1={f1:.3f} | AUC={auc:.3f} | CV-F1={cv_f1:.3f}"
        )

    comp_df = pd.DataFrame(comparison_results).sort_values(by=["f1_score", "roc_auc"], ascending=False)
    best_name = comp_df.iloc[0]["model"]
    best_pipeline = trained_pipelines[best_name]
    best_metrics = comp_df.iloc[0].to_dict()
    print(f"\n>>> Meilleur modèle sélectionné : {best_name} (F1={best_metrics['f1_score']:.4f}, AUC={best_metrics['roc_auc']:.4f})")

    # --- Plot 4 : Comparaison des 5 modèles ---
    fig, ax = plt.subplots(figsize=(10, 5))
    melted = comp_df.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"])
    sns.barplot(data=melted, x="model", y="value", hue="variable", ax=ax, palette="Set2")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Comparaison des Modèles de Classification (Jeu de Test)")
    ax.set_xlabel("Modèle")
    ax.set_ylabel("Score")
    ax.legend(title="Métrique", loc="lower right")
    plt.xticks(rotation=12)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_model_comparison.png")
    plt.close(fig)

    # --- Plot 5 : Matrice de confusion + Courbe ROC du meilleur modèle ---
    y_pred_best = best_pipeline.predict(X_test)
    y_proba_best = best_pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred_best)
    fpr, tpr, _ = roc_curve(y_test, y_proba_best)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=["Échec (0)", "Succès (1)"],
        yticklabels=["Échec (0)", "Succès (1)"],
        ax=axes[0],
    )
    axes[0].set_title(f"Matrice de Confusion — {best_name}")
    axes[0].set_xlabel("Prédiction")
    axes[0].set_ylabel("Réalité")

    axes[1].plot(fpr, tpr, color="#7526e3", lw=2.5, label=f"ROC (AUC = {best_metrics['roc_auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], color="#9ca3af", linestyle="--", lw=1.5)
    axes[1].set_title(f"Courbe ROC — {best_name}")
    axes[1].set_xlabel("Taux de Faux Positifs (FPR)")
    axes[1].set_ylabel("Taux de Vrais Positifs (TPR)")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_confusion_matrix_roc.png")
    plt.close(fig)

    # --- Plot 6 : Importance des variables (agrégée par variable d'origine) ---
    rf_pipe = trained_pipelines.get("Random Forest", best_pipeline)
    if hasattr(best_pipeline.named_steps["classifier"], "feature_importances_"):
        imp_pipe = best_pipeline
    else:
        imp_pipe = rf_pipe

    ohe = imp_pipe.named_steps["preprocessor"].named_transformers_["cat"].named_steps["ohe"]
    encoded_names = list(feature_cols_num) + list(ohe.get_feature_names_out(feature_cols_cat))
    raw_importances = imp_pipe.named_steps["classifier"].feature_importances_

    grouped_imp = {col: 0.0 for col in feature_cols}
    for fname, val in zip(encoded_names, raw_importances):
        if fname in feature_cols_num:
            grouped_imp[fname] += float(val)
        else:
            for cat_col in feature_cols_cat:
                if fname.startswith(f"{cat_col}_"):
                    grouped_imp[cat_col] += float(val)
                    break

    imp_series = pd.Series(grouped_imp).sort_values(ascending=False)
    print("\nImportance agrégée des variables (Top 10) :")
    print(imp_series.head(10).round(4).to_string())

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(x=imp_series.head(10).values, y=imp_series.head(10).index, palette="rocket", ax=ax)
    ax.set_title(f"Importance des Variables Clés ({imp_pipe.named_steps['classifier'].__class__.__name__})")
    ax.set_xlabel("Importance relative")
    ax.set_ylabel("Variable")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "06_feature_importance.png")
    plt.close(fig)

    cls_report = {
        "best_model": best_name,
        "best_metrics": best_metrics,
        "confusion_matrix": cm.tolist(),
        "comparison": comparison_results,
        "feature_importances": {k: round(v, 4) for k, v in imp_series.items()},
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "feature_columns": feature_cols,
    }
    return best_pipeline, cls_report


def run_step2_and_3_regression(df_cost: pd.DataFrame) -> tuple[dict, dict]:
    """Entraîne et évalue les modèles de régression sur Cost Monitoring Dataset (coûts & retards)."""
    feature_cols_num = [
        "Planned_Budget_USD",
        "labor_cost",
        "material_cost",
        "equipment_cost",
        "labor_hours",
        "efficiency_score",
    ]
    feature_cols_cat = ["Sector"]
    feature_cols = feature_cols_num + feature_cols_cat

    X = df_cost[feature_cols].copy()
    y_cost = df_cost["actual_cost_usd"].astype(float)
    y_delay = df_cost["delay_days"].astype(float)

    X_train, X_test, yc_train, yc_test, yd_train, yd_test = train_test_split(
        X, y_cost, y_delay, test_size=0.20, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                feature_cols_num,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                feature_cols_cat,
            ),
        ]
    )

    reg_candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=180, max_depth=12, random_state=42, n_jobs=-1),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.06, max_depth=4, random_state=42
        ),
    }

    print(f"\n{'=' * 72}")
    print("MODÈLE SECONDAIRE DE RÉGRESSION — ANALYSE DES COÛTS (Cost Monitoring Dataset)")
    reg_results = []
    best_cost_pipe = None
    best_rmse = float("inf")
    best_reg_name = ""

    for name, reg in reg_candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("regressor", reg)])
        pipe.fit(X_train, yc_train)
        preds = pipe.predict(X_test)
        mae = mean_absolute_error(yc_test, preds)
        mse = mean_squared_error(yc_test, preds)
        rmse = np.sqrt(mse)
        r2 = r2_score(yc_test, preds)
        reg_results.append({
            "model": name,
            "mae": round(float(mae), 2),
            "mse": round(float(mse), 2),
            "rmse": round(float(rmse), 2),
            "r2": round(float(r2), 4),
        })
        print(f"  {name:<28} | MAE={mae:,.2f} | RMSE={rmse:,.2f} | R²={r2:.4f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_cost_pipe = pipe
            best_reg_name = name

    # Modèle de prédiction du retard (delay_days)
    delay_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42)),
    ])
    delay_pipe.fit(X_train, yd_train)
    yd_pred = np.clip(delay_pipe.predict(X_test), 0, 120)
    delay_mae = mean_absolute_error(yd_test, yd_pred)
    delay_rmse = np.sqrt(mean_squared_error(yd_test, yd_pred))
    print(f"\n  Modèle de Retard (delay_days) | MAE={delay_mae:.2f} jours | RMSE={delay_rmse:.2f} jours")

    # --- Plot 7 : Graphique des résidus + Prédit vs Réel ---
    best_preds = best_cost_pipe.predict(X_test)
    residuals = yc_test - best_preds

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(best_preds, residuals, alpha=0.5, color="#7526e3", edgecolors="white", linewidth=0.4)
    axes[0].axhline(0, color="#f55536", linestyle="--", linewidth=2)
    axes[0].set_title(f"Graphique des Résidus — {best_reg_name}")
    axes[0].set_xlabel("Coût Réel Prédit (USD)")
    axes[0].set_ylabel("Résidus (Réel - Prédit)")

    axes[1].scatter(yc_test, best_preds, alpha=0.5, color="#10b981", edgecolors="white", linewidth=0.4)
    lims = [min(yc_test.min(), best_preds.min()), max(yc_test.max(), best_preds.max())]
    axes[1].plot(lims, lims, color="#111827", linestyle="--", linewidth=1.8)
    axes[1].set_title(f"Coût Prédit vs Coût Réel (R² = {r2_score(yc_test, best_preds):.3f})")
    axes[1].set_xlabel("Coût Réel (USD)")
    axes[1].set_ylabel("Coût Prédit (USD)")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "07_residuals_plot.png")
    plt.close(fig)

    best_reg_metrics = next(r for r in reg_results if r["model"] == best_reg_name)
    cost_bundle = {
        "actual_cost_model": best_cost_pipe,
        "delay_model": delay_pipe,
        "feature_columns": feature_cols,
    }
    reg_report = {
        "best_model": best_reg_name,
        "best_metrics": best_reg_metrics,
        "delay_metrics": {
            "mae_days": round(float(delay_mae), 2),
            "rmse_days": round(float(delay_rmse), 2),
        },
        "comparison": reg_results,
    }
    return cost_bundle, reg_report


def run_step3_global_generalization(df_global: pd.DataFrame) -> dict:
    """Évaluation comparative et validation de généralisation sur le 3e dataset (Europe, Afrique, Amérique)."""
    print(f"\n{'=' * 72}")
    print("VALIDATION DE GÉNÉRALISATION — CIVIL ENGINEERING GLOBAL DATASET (3e Dataset)")

    num_cols = ["Project_Cost_USD", "Years_Experience", "Overtime_Hours", "Team_Size"]
    cat_cols = ["Region", "Complexity", "Resource_Availability"]

    X = df_global[num_cols + cat_cols].copy()
    y = df_global["is_good"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    pipe = Pipeline([
        (
            "pre",
            ColumnTransformer([
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
            ]),
        ),
        ("clf", RandomForestClassifier(n_estimators=180, max_depth=10, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    regional_scores = []
    eval_df = X_test.copy()
    eval_df["y_true"] = y_test.values
    eval_df["y_pred"] = y_pred
    eval_df["y_prob"] = y_prob

    for region, grp in eval_df.groupby("Region"):
        acc = accuracy_score(grp["y_true"], grp["y_pred"])
        f1 = f1_score(grp["y_true"], grp["y_pred"], zero_division=0)
        auc = roc_auc_score(grp["y_true"], grp["y_prob"]) if len(grp["y_true"].unique()) > 1 else 0.0
        regional_scores.append({
            "region": region,
            "samples": int(len(grp)),
            "accuracy": round(float(acc), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(float(auc), 4),
        })
        print(f"  Région {region:<10} (n={len(grp):>3}) | Accuracy={acc:.3f} | F1={f1:.3f} | AUC={auc:.3f}")

    reg_df = pd.DataFrame(regional_scores)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    melted = reg_df.melt(id_vars="region", value_vars=["accuracy", "f1_score", "roc_auc"])
    sns.barplot(data=melted, x="region", y="value", hue="variable", palette=["#6ee7b7", "#7526e3", "#f55536"], ax=ax)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Validation de Généralisation Mondiale (Europe, Afrique, Amériques)")
    ax.set_xlabel("Région Géographique")
    ax.set_ylabel("Score")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "08_global_generalization.png")
    plt.close(fig)

    return {
        "global_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "global_f1": round(float(f1_score(y_test, y_pred)), 4),
        "global_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "by_region": regional_scores,
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df_risk, df_cost, df_global, sources = load_or_generate_all()
    print("Sources des données :", sources)

    eda_summary = run_step1_eda(df_risk, df_cost, df_global)
    success_pipeline, cls_report = run_step2_and_3_classification(df_risk)
    cost_bundle, reg_report = run_step2_and_3_regression(df_cost)
    gen_report = run_step3_global_generalization(df_global)

    # Sauvegarde des modèles avec Joblib
    joblib.dump(success_pipeline, MODEL_DIR / "success_model.pkl")
    joblib.dump(cost_bundle, MODEL_DIR / "cost_model.pkl")

    metrics_payload = {
        "sources": sources,
        "eda_summary": eda_summary,
        "classification": cls_report,
        "regression": reg_report,
        "generalization": gen_report,
    }

    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 72}")
    print("ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS :")
    print(f" - Modèle classification : {MODEL_DIR / 'success_model.pkl'}")
    print(f" - Modèle régression     : {MODEL_DIR / 'cost_model.pkl'}")
    print(f" - Métriques JSON        : {MODEL_DIR / 'metrics.json'}")
    print(f" - Graphiques EDA & Eval : {PLOTS_DIR}")


if __name__ == "__main__":
    main()
