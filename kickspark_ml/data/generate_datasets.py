"""
KICKSPARK ML — Générateur et chargeur des 3 jeux de données Kaggle
Mini-Projet Machine Learning — ISI Kef (Filière L3, AU 2025-2026)

Si les fichiers CSV Kaggle réels sont présents dans `data/`, ils sont chargés automatiquement.
Sinon, ce module génère des jeux de données réalistes respectant fidèlement les schémas,
distributions statistiques et corrélations des 3 datasets Kaggle :
  1. Project Management Risk Raw (base centrale Succès / Échec + enrichissement Country)
  2. Cost Monitoring Dataset (ventilation des coûts, variance et retards)
  3. Civil Engineering Global Project Dataset (généralisation Afrique / Europe / Amérique)
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent

CURRENCY_TO_USD = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CAD": 0.73,
    "TND": 0.32,
    "MAD": 0.10,
    "DZD": 0.0074,
    "EGP": 0.020,
    "SAR": 0.267,
    "AED": 0.272,
    "TRY": 0.029,
}

COUNTRIES = [
    ("TN", "Africa", 0.11),
    ("MA", "Africa", 0.07),
    ("DZ", "Africa", 0.06),
    ("EG", "Africa", 0.06),
    ("FR", "Europe", 0.14),
    ("DE", "Europe", 0.10),
    ("ES", "Europe", 0.07),
    ("IT", "Europe", 0.06),
    ("GB", "Europe", 0.09),
    ("US", "Americas", 0.12),
    ("CA", "Americas", 0.06),
    ("SA", "MENA", 0.02),
    ("AE", "MENA", 0.02),
    ("TR", "Europe", 0.02),
]

SECTORS = [
    "Technology", "Software", "Hardware", "Construction", "Manufacturing",
    "Marketing", "Healthcare", "Finance", "Education", "Agriculture",
    "Energy", "Real Estate", "Tourism", "Retail", "Logistics",
    "Food & Beverage", "Transportation", "Entertainment", "Sports", "Fashion",
]

METHODOLOGIES = ["Agile", "Waterfall", "Scrum", "Kanban"]
COMPLEXITIES = ["Low", "Medium", "High", "Very High"]
AVAILABILITIES = ["High", "Medium", "Low"]
VARIANCE_CATEGORIES = ["Negative", "Neutral", "Slight", "High", "Critical"]
EFFICIENCY_LEVELS = ["High", "Medium", "Low"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def generate_project_management_risk(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Génère le Dataset 1 : Project Management Risk Raw enrichi avec Country & Region."""
    rng = np.random.default_rng(seed)

    country_codes = [c[0] for c in COUNTRIES]
    country_regions = {c[0]: c[1] for c in COUNTRIES}
    country_probs = np.array([c[2] for c in COUNTRIES])
    country_probs = country_probs / country_probs.sum()

    selected_countries = rng.choice(country_codes, size=n_samples, p=country_probs)
    regions = [country_regions[c] for c in selected_countries]

    sectors = rng.choice(SECTORS, size=n_samples)
    methodologies = rng.choice(METHODOLOGIES, size=n_samples, p=[0.36, 0.24, 0.25, 0.15])
    complexities = rng.choice(COMPLEXITIES, size=n_samples, p=[0.22, 0.38, 0.27, 0.13])
    resource_avail = rng.choice(AVAILABILITIES, size=n_samples, p=[0.35, 0.43, 0.22])
    human_res = rng.choice(AVAILABILITIES, size=n_samples, p=[0.38, 0.42, 0.20])
    experience = rng.choice(["Junior", "Senior"], size=n_samples, p=[0.38, 0.62])
    variance_cat = rng.choice(VARIANCE_CATEGORIES, size=n_samples, p=[0.14, 0.34, 0.26, 0.16, 0.10])
    efficiency_cat = rng.choice(EFFICIENCY_LEVELS, size=n_samples, p=[0.34, 0.46, 0.20])

    team_size = rng.integers(2, 48, size=n_samples)
    duration_days = rng.integers(10, 120, size=n_samples)
    launch_month = rng.integers(1, 13, size=n_samples)
    process_maturity = np.round(rng.uniform(1.5, 5.0, size=n_samples), 2)

    # Budget en USD corrélé avec la complexité et la taille de l'équipe
    comp_factor = np.array([{"Low": 0.7, "Medium": 1.0, "High": 1.5, "Very High": 2.1}[c] for c in complexities])
    base_budget = rng.lognormal(mean=9.4, sigma=0.72, size=n_samples) * comp_factor
    project_budget_usd = np.round(np.clip(base_budget, 1500, 220000), 2)

    # Calcul d'un score latent réaliste pour déterminer Succès (1) vs Échec (0)
    score = np.zeros(n_samples)

    # Disponibilité des ressources & RH
    score += np.array([{"High": 1.05, "Medium": 0.25, "Low": -1.15}[r] for r in resource_avail])
    score += np.array([{"High": 0.90, "Medium": 0.20, "Low": -1.00}[h] for h in human_res])

    # Expérience & Efficacité
    score += np.where(experience == "Senior", 0.95, -0.55)
    score += np.array([{"High": 1.05, "Medium": 0.15, "Low": -1.10}[e] for e in efficiency_cat])

    # Complexité & Écart budgétaire
    score += np.array([{"Low": 0.70, "Medium": 0.20, "High": -0.55, "Very High": -1.10}[c] for c in complexities])
    score += np.array([
        {"Negative": 0.65, "Neutral": 0.45, "Slight": -0.15, "High": -0.85, "Critical": -1.45}[v]
        for v in variance_cat
    ])

    # Taille d'équipe optimale (5-25 personnes favorise, trop petit ou surcharge pénalise légèrement)
    team_effect = np.where((team_size >= 5) & (team_size <= 28), 0.45, np.where(team_size < 4, -0.45, -0.10))
    score += team_effect

    # Méthodologie adaptée à la complexité
    agile_fit = np.where(
        np.isin(methodologies, ["Agile", "Scrum"]) & np.isin(sectors, ["Technology", "Software", "Hardware", "Marketing"]),
        0.45,
        np.where((methodologies == "Waterfall") & np.isin(complexities, ["High", "Very High"]), -0.35, 0.10),
    )
    score += agile_fit

    # Maturité des processus & adéquation budget / complexité
    score += 0.35 * (process_maturity - 3.0)
    adequate_budget = np.log1p(project_budget_usd) - (9.2 + 0.45 * comp_factor)
    score += 0.35 * np.clip(adequate_budget, -1.5, 1.5)

    # Saisonnalité (Q2/Q3 légèrement plus favorables que Décembre/Janvier)
    season_effect = np.where(np.isin(launch_month, [3, 4, 5, 6, 9, 10]), 0.22, np.where(np.isin(launch_month, [12, 1]), -0.28, 0.0))
    score += season_effect

    # Bruit réaliste
    score += rng.normal(0.0, 0.35, size=n_samples)

    probs = _sigmoid(score * 1.35)
    success = (rng.random(n_samples) < probs).astype(int)

    # Niveau de risque dérivé
    risk_score = (
        np.array([{"Low": 1, "Medium": 2, "High": 3, "Very High": 4}[c] for c in complexities])
        + np.array([{"Negative": 0, "Neutral": 0, "Slight": 1, "High": 2, "Critical": 3}[v] for v in variance_cat])
        + np.array([{"High": 0, "Medium": 1, "Low": 2}[r] for r in resource_avail])
    )
    risk_level = np.where(
        risk_score <= 2, "Low",
        np.where(risk_score <= 4, "Medium", np.where(risk_score <= 6, "High", "Critical")),
    )

    df = pd.DataFrame({
        "Project_ID": [f"PRJ-{1000 + i}" for i in range(n_samples)],
        "Project_Type": sectors,
        "Methodology": methodologies,
        "Complexity": complexities,
        "Resource_Availability": resource_avail,
        "Human_Resources": human_res,
        "Experience_Level": experience,
        "Team_Size": team_size.astype(float),
        "Project_Budget_USD": project_budget_usd,
        "Duration_Days": duration_days.astype(float),
        "Process_Maturity": process_maturity,
        "Cost_Variance_Category": variance_cat,
        "Efficiency_Category": efficiency_cat,
        "Risk_Level": risk_level,
        "Launch_Month": launch_month,
        "Country": selected_countries,
        "Region": regions,
        "Success": success,
    })

    # Injection réaliste de quelques valeurs manquantes (~2-3%) pour démontrer le nettoyage en EDA
    for col in ["Team_Size", "Project_Budget_USD", "Process_Maturity", "Resource_Availability"]:
        mask = rng.random(n_samples) < 0.025
        df.loc[mask, col] = np.nan

    return df


def generate_cost_monitoring(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Génère le Dataset 2 : Cost Monitoring Dataset (coûts estimés vs coûts réels, variance et retards)."""
    rng = np.random.default_rng(seed + 1)

    sectors = rng.choice(SECTORS, size=n_samples)
    planned_budget = np.round(rng.lognormal(mean=9.7, sigma=0.68, size=n_samples), 2)
    planned_budget = np.clip(planned_budget, 2000, 250000)

    # Ventilation estimée des coûts (main d'oeuvre, matériaux, équipements)
    labor_share = rng.uniform(0.38, 0.58, size=n_samples)
    material_share = rng.uniform(0.15, 0.34, size=n_samples)
    equip_share = np.clip(0.95 - labor_share - material_share, 0.08, 0.32)

    efficiency_score = np.round(np.clip(rng.normal(68, 16, size=n_samples), 20, 99), 1)

    labor_cost = np.round(planned_budget * labor_share, 2)
    material_cost = np.round(planned_budget * material_share, 2)
    equipment_cost = np.round(planned_budget * equip_share, 2)

    labor_hours = np.round(np.clip(labor_cost / rng.uniform(22, 48, size=n_samples), 40, 8000), 1)
    material_usage = np.round(np.clip(material_cost / rng.uniform(15, 40, size=n_samples), 10, 5000), 1)
    equipment_hours = np.round(np.clip(equipment_cost / rng.uniform(18, 45, size=n_samples), 10, 3000), 1)

    # Dérive réelle non-linéaire selon l'efficacité, la charge horaire et le secteur
    sector_risk = np.array([
        1.09 if s in ("Construction", "Hardware", "Energy", "Manufacturing")
        else 1.04 if s in ("Software", "Technology", "Healthcare")
        else 1.00
        for s in sectors
    ])
    inefficiency_penalty = np.where(efficiency_score < 55, 0.14 + (55 - efficiency_score) * 0.005, (72.0 - efficiency_score) * 0.003)
    overtime_penalty = np.where(labor_hours > 900, 0.05, 0.0)
    drift = sector_risk + inefficiency_penalty + overtime_penalty + rng.normal(0.0, 0.055, size=n_samples)
    drift = np.clip(drift, 0.82, 1.60)

    baseline_sum = labor_cost + material_cost + equipment_cost
    actual_cost_usd = np.round(baseline_sum * drift, 2)
    cost_variance = np.round(((actual_cost_usd - planned_budget) / planned_budget) * 100.0, 2)

    delay_raw = np.maximum(
        0.0,
        cost_variance * 0.60 + (75.0 - efficiency_score) * 0.22 + rng.normal(1.2, 3.8, size=n_samples),
    )
    delay_days = np.round(np.clip(delay_raw, 0, 90), 1)

    df = pd.DataFrame({
        "Project_ID": [f"CST-{2000 + i}" for i in range(n_samples)],
        "Sector": sectors,
        "Planned_Budget_USD": planned_budget,
        "labor_cost": labor_cost,
        "material_cost": material_cost,
        "equipment_cost": equipment_cost,
        "labor_hours": labor_hours,
        "material_usage": material_usage,
        "equipment_hours": equipment_hours,
        "efficiency_score": efficiency_score,
        "cost_variance": cost_variance,
        "delay_days": delay_days,
        "actual_cost_usd": actual_cost_usd,
    })

    for col in ["labor_hours", "material_usage", "efficiency_score"]:
        mask = rng.random(n_samples) < 0.02
        df.loc[mask, col] = np.nan

    return df


def generate_civil_engineering_global(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Génère le Dataset 3 : Civil Engineering Global Project Dataset (Europe, Afrique, Amérique)."""
    rng = np.random.default_rng(seed + 2)

    region_choices = ["Europe", "Africa", "Americas"]
    regions = rng.choice(region_choices, size=n_samples, p=[0.38, 0.34, 0.28])
    country_map = {
        "Europe": ["FR", "DE", "ES", "IT", "GB"],
        "Africa": ["TN", "MA", "DZ", "EG"],
        "Americas": ["US", "CA"],
    }
    countries = [rng.choice(country_map[r]) for r in regions]

    project_cost_usd = np.round(np.clip(rng.lognormal(mean=10.1, sigma=0.75, size=n_samples), 4000, 350000), 2)
    years_experience = np.round(np.clip(rng.gamma(shape=3.2, scale=2.6, size=n_samples), 0.5, 25.0), 1)
    overtime_hours = np.round(np.clip(rng.exponential(scale=85, size=n_samples), 0, 600), 1)
    team_size = rng.integers(4, 55, size=n_samples)
    complexity = rng.choice(COMPLEXITIES, size=n_samples, p=[0.18, 0.40, 0.29, 0.13])
    resource_avail = rng.choice(AVAILABILITIES, size=n_samples, p=[0.36, 0.44, 0.20])

    score = (
        0.16 * (years_experience - 6.0)
        - 0.0045 * (overtime_hours - 75.0)
        + np.array([{"High": 0.9, "Medium": 0.2, "Low": -1.0}[r] for r in resource_avail])
        + np.array([{"Low": 0.6, "Medium": 0.2, "High": -0.5, "Very High": -1.0}[c] for c in complexity])
        + rng.normal(0, 0.65, size=n_samples)
    )
    is_good = (rng.random(n_samples) < _sigmoid(score)).astype(int)

    df = pd.DataFrame({
        "Project_ID": [f"GLB-{3000 + i}" for i in range(n_samples)],
        "Region": regions,
        "Country": countries,
        "Project_Cost_USD": project_cost_usd,
        "Years_Experience": years_experience,
        "Overtime_Hours": overtime_hours,
        "Team_Size": team_size,
        "Complexity": complexity,
        "Resource_Availability": resource_avail,
        "is_good": is_good,
    })

    mask = rng.random(n_samples) < 0.02
    df.loc[mask, "Overtime_Hours"] = np.nan
    return df


def load_or_generate_all(force_regenerate: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Charge les 3 datasets depuis `data/` s'ils existent, ou les génère automatiquement.
    Retourne (df_risk, df_cost, df_global, sources_info).
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p1 = DATA_DIR / "project_management_risk.csv"
    p2 = DATA_DIR / "cost_monitoring.csv"
    p3 = DATA_DIR / "civil_engineering_global.csv"

    sources = {}

    if p1.exists() and not force_regenerate:
        df_risk = pd.read_csv(p1)
        sources["dataset_1"] = f"Chargé depuis {p1.name}"
    else:
        df_risk = generate_project_management_risk()
        df_risk.to_csv(p1, index=False)
        sources["dataset_1"] = f"Généré (schéma Kaggle Project Management Risk + Country) -> {p1.name}"

    if p2.exists() and not force_regenerate:
        df_cost = pd.read_csv(p2)
        sources["dataset_2"] = f"Chargé depuis {p2.name}"
    else:
        df_cost = generate_cost_monitoring()
        df_cost.to_csv(p2, index=False)
        sources["dataset_2"] = f"Généré (schéma Kaggle Cost Monitoring Dataset) -> {p2.name}"

    if p3.exists() and not force_regenerate:
        df_global = pd.read_csv(p3)
        sources["dataset_3"] = f"Chargé depuis {p3.name}"
    else:
        df_global = generate_civil_engineering_global()
        df_global.to_csv(p3, index=False)
        sources["dataset_3"] = f"Généré (schéma Kaggle Civil Engineering Global Dataset) -> {p3.name}"

    return df_risk, df_cost, df_global, sources


if __name__ == "__main__":
    d1, d2, d3, info = load_or_generate_all(force_regenerate=True)
    print("Datasets prêts :")
    for k, v in info.items():
        print(f" - {k}: {v}")
    print(f"Shapes -> risk: {d1.shape}, cost: {d2.shape}, global: {d3.shape}")
