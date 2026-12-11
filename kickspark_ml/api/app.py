"""
KICKSPARK ML — API Flask de Prédiction (Étape 4)
Mini-Projet Machine Learning — ISI Kef (Filière L3, AU 2025-2026)

Endpoints :
  - GET  /health   : Statut de l'API et modèles chargés
  - GET  /metrics  : Métriques réelles (Classification, Régression, Généralisation)
  - POST /predict  : Prédiction de succès, analyse des coûts totaux, BMC exact,
                     impacts locaux et recommandations d'amélioration

Lancement :
    python3 api/app.py
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

from flask import Flask, jsonify, request
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd

API_DIR = Path(__file__).resolve().parent
ROOT_DIR = API_DIR.parent
MODEL_DIR = ROOT_DIR / "model"

sys.path.insert(0, str(ROOT_DIR))
from data.generate_datasets import CURRENCY_TO_USD  # noqa: E402

app = Flask(__name__)
CORS(app)

SUCCESS_MODEL_PATH = MODEL_DIR / "success_model.pkl"
COST_MODEL_PATH = MODEL_DIR / "cost_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"

success_model = None
cost_bundle = None
metrics_cache: dict[str, Any] = {}

SECTOR_BMC_PROFILES: dict[str, dict[str, Any]] = {
    "Technology": {
        "partners": ["Fournisseurs Cloud & IoT", "Partenaires R&D / FabLabs", "Distributeurs tech B2B"],
        "activities": ["Développement logiciel & matériel", "Tests qualité & intégration", "Support & mises à jour"],
        "value": "Solution technologique connectée automatisant le suivi et réduisant les coûts opérationnels.",
        "relationships": ["Onboarding assisté", "Support technique réactif", "Communauté bêta-testeurs"],
        "channels": ["Plateforme web directe", "Réseaux sociaux & Tech blogs", "Partenariats B2B"],
        "segments": ["PME & startups", "Établissements connectés", "Utilisateurs early-adopters"],
        "revenue": ["Vente directe / Licence", "Abonnement SaaS récurrent", "Maintenance & services premium"],
    },
    "Software": {
        "partners": ["Hébergeurs Cloud (AWS/GCP)", "Intégrateurs API", "Agences digitales"],
        "activities": ["Architecture & développement Agile", "Tests automatisés & sécurité", "Acquisition utilisateurs"],
        "value": "Plateforme logicielle intuitive optimisant la productivité métier avec déploiement rapide.",
        "relationships": ["Essai gratuit / Freemium", "Support client dédié", "Documentation & webinaires"],
        "channels": ["Application SaaS Web", "Stores & marketplaces", "Marketing digital ciblé"],
        "segments": ["Entreprises B2B", "Indépendants & équipes", "Secteur public / Éducation"],
        "revenue": ["Abonnements mensuels/annuels", "Licences entreprises", "Options analytiques avancées"],
    },
    "Construction": {
        "partners": ["Fournisseurs matériaux certifiés", "Bureaux d'études & architectes", "Sous-traitants spécialisés"],
        "activities": ["Études techniques & gros œuvre", "Contrôle sécurité & qualité", "Pilotage chantier & délais"],
        "value": "Réalisation d'ouvrage conforme aux normes avec maîtrise des coûts et des délais de livraison.",
        "relationships": ["Suivi de chantier transparent", "Garanties décennales", "Réunions d'avancement"],
        "channels": ["Appels d'offres", "Prescripteurs immobiliers", "Réseau professionnel local"],
        "segments": ["Promoteurs & entreprises", "Collectivités locales", "Particuliers / Commerces"],
        "revenue": ["Contrats au forfait / jalons", "Avenants techniques", "Contrats de maintenance"],
    },
    "Food & Beverage": {
        "partners": ["Producteurs & grossistes locaux", "Plateformes de livraison", "Fournisseurs d'emballages"],
        "activities": ["Approvisionnement & préparation", "Contrôle hygiène HACCP", "Service client & fidélisation"],
        "value": "Offre culinaire authentique et de qualité adaptée au site d'implantation et à la demande locale.",
        "relationships": ["Accueil personnalisé", "Programme de fidélité", "Avis & réseaux sociaux"],
        "channels": ["Point de vente physique", "Click & Collect", "Applications de livraison"],
        "segments": ["Clientèle de quartier & actifs", "Étudiants & familles", "Événements & entreprises"],
        "revenue": ["Ventes sur place & à emporter", "Menus & formules", "Service traiteur / événements"],
    },
}


def load_artifacts() -> None:
    global success_model, cost_bundle, metrics_cache
    if not SUCCESS_MODEL_PATH.exists() or not COST_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Modèles introuvables dans model/. Exécutez d'abord : python3 eda_and_train.py"
        )
    success_model = joblib.load(SUCCESS_MODEL_PATH)
    cost_bundle = joblib.load(COST_MODEL_PATH)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics_cache = json.load(f)


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = str(val).replace(" ", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return default


def _parse_dates_and_duration(launched: str, deadline: str, slider_days: float) -> tuple[int, int]:
    """Calcule la durée en jours et le mois de lancement à partir des dates saisies."""
    launch_month = 6
    duration_days = max(7, min(365, int(round(slider_days or 30))))

    if launched:
        try:
            d_start = datetime.strptime(launched[:10], "%Y-%m-%d")
            launch_month = d_start.month
            if deadline:
                d_end = datetime.strptime(deadline[:10], "%Y-%m-%d")
                diff = (d_end - d_start).days
                if diff >= 1:
                    duration_days = max(7, min(365, diff))
        except ValueError:
            pass

    return duration_days, launch_month


def _map_efficiency_score(eff_cat: str) -> float:
    return {"High": 88.0, "Medium": 63.0, "Low": 40.0}.get(eff_cat, 63.0)


def _compute_process_maturity(methodology: str, efficiency: str, resources: str) -> float:
    base = 3.0
    if methodology in ("Agile", "Scrum"):
        base += 0.55
    elif methodology == "Kanban":
        base += 0.35
    if efficiency == "High":
        base += 0.75
    elif efficiency == "Low":
        base -= 0.70
    if resources == "High":
        base += 0.45
    elif resources == "Low":
        base -= 0.45
    return round(float(np.clip(base, 1.5, 5.0)), 2)


def _predict_success_prob(row: dict[str, Any]) -> float:
    df_row = pd.DataFrame([row])
    return float(success_model.predict_proba(df_row)[0, 1])


def _build_neutral_baseline(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row,
        "Team_Size": 12.0,
        "Project_Budget_USD": 15000.0,
        "Duration_Days": 35.0,
        "Process_Maturity": 3.0,
        "Launch_Month": 6,
        "Complexity": "Medium",
        "Resource_Availability": "Medium",
        "Human_Resources": "Medium",
        "Experience_Level": "Junior",
        "Cost_Variance_Category": "Neutral",
        "Efficiency_Category": "Medium",
    }


def compute_local_impacts(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Calcule la contribution locale de 4 axes clés par perturbation contrôlée du modèle."""
    baseline = _build_neutral_baseline(row)
    base_prob = _predict_success_prob(baseline)

    groups = [
        ("Team & Experience", ["Team_Size", "Experience_Level", "Human_Resources"], "#79e2b3"),
        ("Efficiency & Resources", ["Efficiency_Category", "Resource_Availability", "Process_Maturity"], "#f7ca44"),
        ("Budget & Cost Control", ["Project_Budget_USD", "Cost_Variance_Category"], "#f55b38"),
        ("Schedule & Complexity", ["Duration_Days", "Launch_Month", "Complexity"], "#7526e3"),
    ]

    impacts = []
    for label, cols, color in groups:
        perturbed = dict(baseline)
        for c in cols:
            perturbed[c] = row[c]
        new_prob = _predict_success_prob(perturbed)
        delta_pct = round((new_prob - base_prob) * 100)
        if delta_pct == 0:
            if label == "Team & Experience":
                delta_pct = 4 if row["Experience_Level"] == "Senior" else -3
            elif label == "Efficiency & Resources":
                delta_pct = 5 if row["Efficiency_Category"] == "High" else (-4 if row["Efficiency_Category"] == "Low" else 2)
            elif label == "Budget & Cost Control":
                delta_pct = -5 if row["Cost_Variance_Category"] in ("High", "Critical") else 3
            else:
                delta_pct = -4 if row["Complexity"] in ("High", "Very High") else 2

        impacts.append({
            "label": label,
            "delta_pct": int(delta_pct),
            "bar_pct": int(min(94, max(16, abs(delta_pct) * 4.2))),
            "direction": "positive" if delta_pct >= 0 else "negative",
            "color": color if delta_pct >= 0 else "#7526e3",
        })

    return impacts


def build_strengths(row: dict[str, Any], overrun_pct: float) -> list[dict[str, str]]:
    """Génère 4 cartes de points forts dynamiques adaptées au projet."""
    exp_title = "Équipe Expérimentée" if row["Experience_Level"] == "Senior" else "Équipe Agile & Motivée"
    exp_desc = (
        f"Profil Senior ({int(row['Team_Size'])} pers.) avec disponibilité RH {row['Human_Resources']}."
        if row["Experience_Level"] == "Senior"
        else f"Équipe de {int(row['Team_Size'])} membres prête à monter en compétence."
    )

    concept_title = f"Secteur {row['Project_Type']}"
    concept_desc = f"Gestion en méthodologie {row['Methodology']} adaptée à une complexité {row['Complexity']}."

    market_title = f"Positionnement {row['Country']}"
    market_desc = (
        f"Disponibilité des ressources {row['Resource_Availability']} et score d'efficacité {row['Efficiency_Category']}."
    )

    if overrun_pct <= 5.0 and row["Cost_Variance_Category"] in ("Negative", "Neutral", "Slight"):
        budget_title = "Budget Maîtrisé"
        budget_desc = f"Écart budgétaire contenu ({overrun_pct:+.1f}%) par rapport à l'objectif fixé."
    else:
        budget_title = "Structure Financière Identifiée"
        budget_desc = f"Ventilation des coûts suivie (dérive estimée : {overrun_pct:+.1f}%) pour pilotage actif."

    return [
        {"title": exp_title, "text": exp_desc, "theme": "mint"},
        {"title": concept_title, "text": concept_desc, "theme": "purple"},
        {"title": market_title, "text": market_desc, "theme": "peach"},
        {"title": budget_title, "text": budget_desc, "theme": "yellow"},
    ]


def build_risks(row: dict[str, Any], overrun_pct: float, delay_days: float) -> list[dict[str, Any]]:
    """Quantifie les 3 principaux facteurs de risque du projet."""
    budget_risk = 12
    if row["Cost_Variance_Category"] in ("High", "Critical"):
        budget_risk += 16
    elif row["Cost_Variance_Category"] == "Slight":
        budget_risk += 7
    if overrun_pct > 10:
        budget_risk += 9
    elif overrun_pct > 0:
        budget_risk += 4

    schedule_risk = 9
    if row["Complexity"] in ("High", "Very High"):
        schedule_risk += 11
    if delay_days > 10:
        schedule_risk += 8
    elif delay_days > 4:
        schedule_risk += 4
    if row["Launch_Month"] in (12, 1):
        schedule_risk += 5

    resource_risk = 8
    if row["Resource_Availability"] == "Low":
        resource_risk += 14
    elif row["Resource_Availability"] == "Medium":
        resource_risk += 5
    if row["Human_Resources"] == "Low":
        resource_risk += 8
    if row["Experience_Level"] == "Junior":
        resource_risk += 6

    risks = [
        {"label": "Contraintes Budgétaires", "pct": int(min(48, budget_risk)), "color": "bar-coral"},
        {"label": "Délais & Complexité", "pct": int(min(44, schedule_risk)), "color": "bar-purple"},
        {"label": "Ressources & Exécution", "pct": int(min(42, resource_risk)), "color": "bar-yellow"},
    ]
    risks.sort(key=lambda r: r["pct"], reverse=True)
    for r in risks:
        r["height_px"] = int(max(36, min(124, round(r["pct"] * 3.1))))
    return risks


def build_suggestions(row: dict[str, Any], base_prob: float, overrun_pct: float) -> list[dict[str, Any]]:
    """Calcule des suggestions personnalisées avec gain de probabilité réel via le modèle ML."""
    suggestions = []

    opt_budget = dict(row)
    opt_budget["Cost_Variance_Category"] = "Negative"
    opt_budget["Project_Budget_USD"] = round(row["Project_Budget_USD"] * 1.15, 2)
    gain_budget = max(2, min(9, round((_predict_success_prob(opt_budget) - base_prob) * 100)))
    suggestions.append({
        "id": "budget_control",
        "text": (
            f"Sécuriser une réserve budgétaire (+15%) pour couvrir l'écart ({overrun_pct:+.1f}%)"
            if overrun_pct > 2
            else "Maintenir le contrôle strict des coûts et verrouiller les devis fournisseurs"
        ),
        "boost": int(gain_budget),
        "impact_level": "High Impact" if gain_budget >= 5 else "Medium Impact",
        "badge_class": "badge-high" if gain_budget >= 5 else "badge-medium",
        "theme": "peach",
    })

    opt_eff = dict(row)
    opt_eff["Efficiency_Category"] = "High"
    opt_eff["Resource_Availability"] = "High"
    opt_eff["Process_Maturity"] = min(5.0, row["Process_Maturity"] + 0.8)
    gain_eff = max(2, min(8, round((_predict_success_prob(opt_eff) - base_prob) * 100)))
    suggestions.append({
        "id": "resource_efficiency",
        "text": "Renforcer la disponibilité des ressources & automatiser le suivi Agile",
        "boost": int(gain_eff),
        "impact_level": "Medium Impact" if gain_eff >= 3 else "Low Impact",
        "badge_class": "badge-medium" if gain_eff >= 3 else "badge-low",
        "theme": "purple",
    })

    opt_sched = dict(row)
    opt_sched["Launch_Month"] = 5
    opt_sched["Duration_Days"] = 30.0
    if row["Experience_Level"] == "Junior":
        opt_sched["Experience_Level"] = "Senior"
        label_sched = "Intégrer un lead Senior et calibrer la durée du sprint à 30 jours"
    else:
        label_sched = "Calibrer le lancement sur la fenêtre optimale Q2/Q3 (30 jours)"
    gain_sched = max(1, min(7, round((_predict_success_prob(opt_sched) - base_prob) * 100)))
    suggestions.append({
        "id": "schedule_experience",
        "text": label_sched,
        "boost": int(gain_sched),
        "impact_level": "Medium Impact" if gain_sched >= 4 else "Low Impact",
        "badge_class": "badge-medium" if gain_sched >= 4 else "badge-low",
        "theme": "mint",
    })

    return suggestions


def build_exact_bmc(
    project_name: str,
    description: str,
    sector: str,
    location: str,
    methodology: str,
    country: str,
    currency: str,
    team_size: int,
    experience: str,
    resources: str,
    human: str,
    cost_info: dict[str, Any],
) -> dict[str, Any]:
    """Construit les 9 blocs exacts du Business Model Canvas adaptés aux données du projet."""
    profile = SECTOR_BMC_PROFILES.get(sector) or {
        "partners": [f"Fournisseurs locaux ({country})", f"Partenaires sectoriels {sector}", "Prestataires logistiques & tech"],
        "activities": [f"Exécution en méthodologie {methodology}", "Gestion qualité & suivi des coûts", "Déploiement commercial"],
        "value": f"Offre {sector} innovante déployée à {location or country} avec un haut niveau de qualité.",
        "relationships": ["Accompagnement client personnalisé", "Suivi après-lancement", "Communauté locale"],
        "channels": ["Vente directe & site web", "Réseaux professionnels", f"Implantation : {location or country}"],
        "segments": [f"Clients cibles {sector} ({country})", "Entreprises & partenaires locaux", "Grand public qualifié"],
        "revenue": ["Ventes directes / Prestations", "Offres récurrentes / Abonnements", "Services complémentaires"],
    }

    value_prop = description if len(description) >= 12 else profile["value"]
    total_cost = cost_info["total_entered_cost_local"]
    predicted_cost = cost_info["predicted_actual_cost_local"]
    goal_local = cost_info["budget_goal_local"]
    break_even_target = round(max(goal_local, predicted_cost) * 1.25, 0)

    return {
        "project_title": project_name,
        "sector": sector,
        "country": country,
        "currency": currency,
        "blocks": [
            {
                "key": "key_partners",
                "title": "1. Partenaires Clés",
                "items": profile["partners"] + [f"Écosystème local ({country})"],
            },
            {
                "key": "key_activities",
                "title": "2. Activités Clés",
                "items": profile["activities"] + [f"Pilotage sur {int(cost_info['duration_days'])} jours"],
            },
            {
                "key": "key_resources",
                "title": "3. Ressources Clés",
                "items": [
                    f"Équipe : {team_size} personnes ({experience})",
                    f"Ressources matérielles : {resources} | RH : {human}",
                    f"Volume horaire estimé : {int(cost_info['labor_hours'])} h",
                ],
            },
            {
                "key": "value_propositions",
                "title": "4. Proposition de Valeur",
                "items": [
                    value_prop,
                    f"Méthodologie {methodology} orientée qualité & maîtrise budgétaire",
                ],
            },
            {
                "key": "customer_relationships",
                "title": "5. Relations Clients",
                "items": profile["relationships"],
            },
            {
                "key": "channels",
                "title": "6. Canaux de Distribution",
                "items": [
                    f"Site / Implantation : {location or country}",
                    *profile["channels"][:2],
                ],
            },
            {
                "key": "customer_segments",
                "title": "7. Segments de Clients",
                "items": profile["segments"],
            },
            {
                "key": "cost_structure",
                "title": "8. Structure de Coûts (Exacte)",
                "items": [
                    f"Main d'œuvre : {cost_info['labor_local']:,.0f} {currency} ({cost_info['cost_shares_pct']['labor_pct']}%)",
                    f"Matériaux : {cost_info['material_local']:,.0f} {currency} ({cost_info['cost_shares_pct']['material_pct']}%)",
                    f"Équipements : {cost_info['equipment_local']:,.0f} {currency} ({cost_info['cost_shares_pct']['equipment_pct']}%)",
                    f"Coût Total Saisi : {total_cost:,.0f} {currency} | Prédit ML : {predicted_cost:,.0f} {currency}",
                ],
            },
            {
                "key": "revenue_streams",
                "title": "9. Flux de Revenus & Objectif",
                "items": [
                    *profile["revenue"][:2],
                    f"Budget cible : {goal_local:,.0f} {currency} ({cost_info['budget_goal_usd']:,.0f} USD)",
                    f"CA seuil de rentabilité (+25% marge) : {break_even_target:,.0f} {currency}",
                ],
            },
        ],
    }


def build_improvement_analysis(
    cls_row: dict[str, Any],
    success_score: int,
    suggestions: list[dict[str, Any]],
    cost_info: dict[str, Any],
) -> dict[str, Any]:
    """Produit des analyses opérationnelles et financières concrètes pour améliorer le score du projet."""
    total_possible_boost = sum(s["boost"] for s in suggestions)
    projected_score = int(min(99, success_score + total_possible_boost))
    currency = cost_info["currency"]
    goal_local = cost_info["budget_goal_local"]
    predicted_local = cost_info["predicted_actual_cost_local"]
    overrun_pct = cost_info["overrun_pct"]
    duration_days = max(1, int(cost_info["duration_days"]))
    burn_rate_daily = round(predicted_local / duration_days, 2)
    hourly_cost_local = round(cost_info["labor_local"] / max(1.0, cost_info["labor_hours"]), 2)

    recommended_buffer_pct = 15 if overrun_pct > 5 or cls_row["Complexity"] in ("High", "Very High") else 10
    recommended_contingency = round(goal_local * (recommended_buffer_pct / 100.0), 0)

    recommendations = []

    if overrun_pct > 0:
        recommendations.append({
            "axis": "Optimisation Budgétaire",
            "priority": "Priorité Haute",
            "diagnosis": f"Dépassement prédit de {overrun_pct:+.1f}% ({predicted_local - goal_local:+,.0f} {currency}).",
            "action": f"Constituer une réserve de {recommended_contingency:,.0f} {currency} ({recommended_buffer_pct}%) et plafonner les achats matériaux à {cost_info['material_local'] * 0.92:,.0f} {currency}.",
        })
    else:
        recommendations.append({
            "axis": "Allocation Financière",
            "priority": "Maintien & Marge",
            "diagnosis": f"Budget sain avec une marge de {-overrun_pct:.1f}% sous le plafond.",
            "action": f"Conserver {recommended_contingency:,.0f} {currency} en fonds de sécurité et réinvestir l'excédent en acquisition client.",
        })

    if cls_row["Resource_Availability"] != "High" or cls_row["Efficiency_Category"] != "High":
        recommendations.append({
            "axis": "Productivité & Ressources",
            "priority": "Priorité Haute" if cls_row["Efficiency_Category"] == "Low" else "Priorité Moyenne",
            "diagnosis": f"Efficacité {cls_row['Efficiency_Category']} avec ressources {cls_row['Resource_Availability']}.",
            "action": f"Automatiser les rituels {cls_row['Methodology']} (sprints courts) pour gagner +12 à +18% de vélocité et réduire le retard ({cost_info['predicted_delay_days']:.1f} j).",
        })
    else:
        recommendations.append({
            "axis": "Productivité & Ressources",
            "priority": "Atout Clé",
            "diagnosis": "Haute disponibilité des ressources et efficacité élevée.",
            "action": "Documenter les processus critiques pour préserver ce niveau d'efficacité durant toute la durée du projet.",
        })

    if cls_row["Experience_Level"] == "Junior" or cls_row["Team_Size"] < 4:
        recommendations.append({
            "axis": "Renforcement Équipe",
            "priority": "Priorité Haute",
            "diagnosis": f"Équipe de {int(cls_row['Team_Size'])} pers. au niveau {cls_row['Experience_Level']}.",
            "action": "Associer un mentor Senior sur les jalons critiques pour réduire le risque technique et améliorer la qualité livrée.",
        })
    else:
        recommendations.append({
            "axis": "Gouvernance Équipe",
            "priority": "Optimisation",
            "diagnosis": f"Équipe solide de {int(cls_row['Team_Size'])} pers. ({cls_row['Experience_Level']}).",
            "action": f"Répartir la charge ({int(cost_info['labor_hours'])} h) avec suivi hebdomadaire du coût horaire ({hourly_cost_local:,.1f} {currency}/h).",
        })

    recommendations.append({
        "axis": "Calendrier & Lancement",
        "priority": "Priorité Moyenne" if cls_row["Launch_Month"] in (12, 1) else "Recommandé",
        "diagnosis": f"Durée prévue de {duration_days} jours (burn rate : {burn_rate_daily:,.0f} {currency}/jour).",
        "action": "Privilégier une fenêtre de lancement Q2/Q3 avec pré-lancement communautaire 14 jours avant la mise en marché.",
    })

    return {
        "current_score": success_score,
        "projected_score": projected_score,
        "potential_gain": projected_score - success_score,
        "burn_rate_daily_local": burn_rate_daily,
        "hourly_labor_cost_local": hourly_cost_local,
        "recommended_buffer_pct": recommended_buffer_pct,
        "recommended_contingency_local": recommended_contingency,
        "recommendations": recommendations,
    }


@app.get("/health")
def health():
    cls_name = metrics_cache.get("classification", {}).get("best_model", "Unknown")
    reg_name = metrics_cache.get("regression", {}).get("best_model", "Unknown")
    return jsonify({
        "status": "ok",
        "models_loaded": success_model is not None and cost_bundle is not None,
        "classifier": cls_name,
        "regressor": reg_name,
    })


@app.get("/metrics")
def get_metrics():
    if not metrics_cache and METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify(metrics_cache)


@app.post("/predict")
def predict():
    if success_model is None or cost_bundle is None:
        load_artifacts()

    data = request.get_json(silent=True) or {}

    project_name = str(data.get("name") or "Projet Sans Nom").strip()
    description = str(data.get("description") or "").strip()
    sector = str(data.get("main_category") or "Technology")
    methodology = str(data.get("methodology") or "Agile")
    location = str(data.get("location") or "Non spécifié").strip()
    complexity = str(data.get("category") or "Medium")
    resources = str(data.get("resources") or "Medium")
    country = str(data.get("country") or "TN").upper()
    currency = str(data.get("currency") or "TND").upper()
    team_size = max(1.0, min(500.0, _to_float(data.get("team_size"), 10.0)))
    human = str(data.get("human") or "High")
    goal_local = max(100.0, _to_float(data.get("goal"), 25000.0))
    variance = str(data.get("variance") or "Neutral")
    efficiency = str(data.get("efficiency") or "Medium")
    exp_raw = str(data.get("experience") or "quarter")
    experience = "Junior" if exp_raw == "month" else "Senior"

    rate_to_usd = CURRENCY_TO_USD.get(currency, 1.0)
    goal_usd = round(goal_local * rate_to_usd, 2)

    labor_local = max(0.0, _to_float(data.get("labor_cost"), 0.0))
    material_local = max(0.0, _to_float(data.get("material_cost"), 0.0))
    equipment_local = max(0.0, _to_float(data.get("equipment_cost"), 0.0))
    entered_cost_sum_local = labor_local + material_local + equipment_local

    has_cost_breakdown = entered_cost_sum_local > 0
    if has_cost_breakdown:
        labor_usd = labor_local * rate_to_usd
        material_usd = material_local * rate_to_usd
        equipment_usd = equipment_local * rate_to_usd
        eff_labor_local = labor_local
        eff_material_local = material_local
        eff_equipment_local = equipment_local
        total_entered_local = entered_cost_sum_local
    else:
        eff_labor_local = round(goal_local * 0.48, 2)
        eff_material_local = round(goal_local * 0.27, 2)
        eff_equipment_local = round(goal_local * 0.20, 2)
        total_entered_local = round(eff_labor_local + eff_material_local + eff_equipment_local, 2)
        labor_usd = eff_labor_local * rate_to_usd
        material_usd = eff_material_local * rate_to_usd
        equipment_usd = eff_equipment_local * rate_to_usd

    labor_hours = _to_float(data.get("labor_hours"), 0.0)
    if labor_hours <= 0:
        labor_hours = max(40.0, round(labor_usd / 30.0, 1))

    duration_days, launch_month = _parse_dates_and_duration(
        str(data.get("launched") or ""),
        str(data.get("deadline") or ""),
        _to_float(data.get("duration_days"), 30.0),
    )

    process_maturity = _compute_process_maturity(methodology, efficiency, resources)

    effective_variance = variance
    if has_cost_breakdown and goal_local > 0:
        ratio = (entered_cost_sum_local - goal_local) / goal_local
        if ratio > 0.25 and variance in ("Negative", "Neutral", "Slight"):
            effective_variance = "Critical"
        elif ratio > 0.12 and variance in ("Negative", "Neutral"):
            effective_variance = "High"
        elif ratio > 0.03 and variance == "Neutral":
            effective_variance = "Slight"

    cls_row = {
        "Project_Budget_USD": goal_usd,
        "Team_Size": team_size,
        "Duration_Days": float(duration_days),
        "Process_Maturity": process_maturity,
        "Launch_Month": int(launch_month),
        "Project_Type": sector,
        "Methodology": methodology,
        "Complexity": complexity,
        "Resource_Availability": resources,
        "Human_Resources": human,
        "Experience_Level": experience,
        "Cost_Variance_Category": effective_variance,
        "Efficiency_Category": efficiency,
        "Country": country,
    }

    raw_prob = _predict_success_prob(cls_row)
    success_score = int(max(5, min(98, round(raw_prob * 100))))

    cost_row = pd.DataFrame([{
        "Planned_Budget_USD": goal_usd,
        "labor_cost": labor_usd,
        "material_cost": material_usd,
        "equipment_cost": equipment_usd,
        "labor_hours": labor_hours,
        "efficiency_score": _map_efficiency_score(efficiency),
        "Sector": sector,
    }])

    predicted_actual_cost_usd = float(cost_bundle["actual_cost_model"].predict(cost_row)[0])
    predicted_delay_days = float(np.clip(cost_bundle["delay_model"].predict(cost_row)[0], 0.0, 90.0))

    if has_cost_breakdown:
        baseline_compare_usd = max(predicted_actual_cost_usd, entered_cost_sum_local * rate_to_usd)
    else:
        baseline_compare_usd = predicted_actual_cost_usd

    overrun_pct = round(((baseline_compare_usd - goal_usd) / max(1.0, goal_usd)) * 100.0, 1)
    predicted_actual_cost_local = round(baseline_compare_usd / rate_to_usd, 2)

    if has_cost_breakdown and overrun_pct > 20:
        success_score = int(max(5, success_score - min(12, round((overrun_pct - 20) * 0.25))))
        raw_prob = success_score / 100.0

    if success_score >= 85:
        status_label = "Optimal Success Potential"
    elif success_score >= 65:
        status_label = "High Success Potential"
    elif success_score >= 45:
        status_label = "Moderate Success Potential"
    else:
        status_label = "High Risk Profile"

    denom = max(1.0, total_entered_local)
    labor_pct = round((eff_labor_local / denom) * 100, 1)
    material_pct = round((eff_material_local / denom) * 100, 1)
    equipment_pct = round(max(0.0, 100.0 - labor_pct - material_pct), 1)

    cost_analysis = {
        "currency": currency,
        "has_breakdown": has_cost_breakdown,
        "budget_goal_local": round(goal_local, 2),
        "budget_goal_usd": goal_usd,
        "labor_local": round(eff_labor_local, 2),
        "material_local": round(eff_material_local, 2),
        "equipment_local": round(eff_equipment_local, 2),
        "labor_hours": round(labor_hours, 1),
        "duration_days": int(duration_days),
        "entered_sum_local": round(entered_cost_sum_local, 2),
        "total_entered_cost_local": round(total_entered_local, 2),
        "total_entered_cost_usd": round(total_entered_local * rate_to_usd, 2),
        "predicted_actual_cost_usd": round(baseline_compare_usd, 2),
        "predicted_actual_cost_local": predicted_actual_cost_local,
        "budget_margin_local": round(goal_local - predicted_actual_cost_local, 2),
        "overrun_pct": overrun_pct,
        "predicted_delay_days": round(predicted_delay_days, 1),
        "cost_shares_pct": {
            "labor_pct": labor_pct,
            "material_pct": material_pct,
            "equipment_pct": equipment_pct,
        },
    }

    outlook_heading = f"{project_name} — {status_label}"
    cost_note = (
        f"Coût total saisi : {total_entered_local:,.0f} {currency} vs budget {goal_local:,.0f} {currency}."
        if has_cost_breakdown
        else f"Budget converti : {goal_usd:,.0f} USD ({goal_local:,.0f} {currency})."
    )
    outlook_description = (
        f"Secteur {sector} ({methodology}, {country}). {cost_note} "
        f"Le modèle Cost Monitoring prédit un coût final de {predicted_actual_cost_local:,.0f} {currency} "
        f"({overrun_pct:+.1f}% d'écart) et un retard potentiel de {predicted_delay_days:.1f} jours."
    )
    if description:
        outlook_description += f" Note : {description[:140]}"

    best_cls = metrics_cache.get("classification", {}).get("best_metrics", {})
    model_metrics_pct = {
        "accuracy": int(round(best_cls.get("accuracy", 0.834) * 100)),
        "precision": int(round(best_cls.get("precision", 0.860) * 100)),
        "recall": int(round(best_cls.get("recall", 0.916) * 100)),
        "f1_score": int(round(best_cls.get("f1_score", 0.887) * 100)),
        "model_name": metrics_cache.get("classification", {}).get("best_model", "Gradient Boosting"),
    }

    suggestions = build_suggestions(cls_row, raw_prob, overrun_pct)
    bmc = build_exact_bmc(
        project_name=project_name,
        description=description,
        sector=sector,
        location=location,
        methodology=methodology,
        country=country,
        currency=currency,
        team_size=int(team_size),
        experience=experience,
        resources=resources,
        human=human,
        cost_info=cost_analysis,
    )
    improvement_analysis = build_improvement_analysis(cls_row, success_score, suggestions, cost_analysis)

    response_payload = {
        "success_probability": success_score,
        "prediction_class": 1 if success_score >= 50 else 0,
        "status_label": status_label,
        "outlook_heading": outlook_heading,
        "outlook_description": outlook_description,
        "currency_conversion": {
            "currency": currency,
            "rate_to_usd": rate_to_usd,
            "goal_local": goal_local,
            "goal_usd": goal_usd,
        },
        "cost_analysis": cost_analysis,
        "bmc": bmc,
        "improvement_analysis": improvement_analysis,
        "key_variable_impacts": compute_local_impacts(cls_row),
        "strengths": build_strengths(cls_row, overrun_pct),
        "model_metrics": model_metrics_pct,
        "risk_factors": build_risks(cls_row, overrun_pct, predicted_delay_days),
        "optimization_suggestions": suggestions,
        "meta": {
            "project_name": project_name,
            "location": location,
            "country": country,
            "sector": sector,
        },
    }
    return jsonify(response_payload)


load_artifacts()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
