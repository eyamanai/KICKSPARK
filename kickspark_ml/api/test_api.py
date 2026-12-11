"""
KICKSPARK ML — Script de test complet de l'API Flask
Teste /health, /metrics et /predict (profils favorables, risqués et multi-devises)
en utilisant le test_client Flask intégré (sans nécessiter de serveur externe)
ou contre une API en cours d'exécution via HTTP.

Exécution :
    python3 api/test_api.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

API_DIR = Path(__file__).resolve().parent
ROOT_DIR = API_DIR.parent
sys.path.insert(0, str(ROOT_DIR))

from api.app import app  # noqa: E402


SAMPLE_PAYLOAD_FAVORABLE = {
    "name": "EcoSense Smart Air Monitor",
    "description": "Capteur IoT de qualité d'air pour cafés et bureaux à Tunis.",
    "main_category": "Technology",
    "methodology": "Agile",
    "location": "Entreprise / Café",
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
    "experience": "quarter",
}

SAMPLE_PAYLOAD_RISKY = {
    "name": "MegaBridge Infrastructure",
    "description": "Projet complexe avec ressources limitées et fort dépassement prévu.",
    "main_category": "Construction",
    "methodology": "Waterfall",
    "location": "Chantier industriel",
    "category": "Very High",
    "resources": "Low",
    "country": "FR",
    "currency": "EUR",
    "team_size": 3,
    "human": "Low",
    "goal": 20000,
    "variance": "Critical",
    "efficiency": "Low",
    "labor_cost": 18000,
    "material_cost": 8000,
    "equipment_cost": 5000,
    "labor_hours": 1100,
    "launched": "2026-12-10",
    "deadline": "2027-01-15",
    "duration_days": 36,
    "experience": "month",
}


def run_tests() -> None:
    client = app.test_client()

    # 1. GET /health
    r_health = client.get("/health")
    assert r_health.status_code == 200, f"/health failed: {r_health.status_code}"
    health_data = r_health.get_json()
    assert health_data["status"] == "ok" and health_data["models_loaded"] is True
    print("[OK] GET /health ->", health_data)

    # 2. GET /metrics
    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    metrics_data = r_metrics.get_json()
    assert "classification" in metrics_data and "regression" in metrics_data
    print("[OK] GET /metrics -> Best classifier:", metrics_data["classification"]["best_model"])

    # 3. POST /predict (Favorable TND)
    r_fav = client.post("/predict", json=SAMPLE_PAYLOAD_FAVORABLE)
    assert r_fav.status_code == 200
    fav_data = r_fav.get_json()
    assert 0 <= fav_data["success_probability"] <= 100
    assert fav_data["currency_conversion"]["currency"] == "TND"
    assert fav_data["cost_analysis"]["total_entered_cost_local"] == 31000.0
    assert len(fav_data["bmc"]["blocks"]) == 9
    assert len(fav_data["improvement_analysis"]["recommendations"]) == 4
    assert len(fav_data["key_variable_impacts"]) == 4
    assert len(fav_data["strengths"]) == 4
    assert len(fav_data["risk_factors"]) == 3
    assert len(fav_data["optimization_suggestions"]) == 3
    print(f"[OK] POST /predict (Favorable) -> {fav_data['success_probability']}% ({fav_data['status_label']}), Coût total={fav_data['cost_analysis']['total_entered_cost_local']} TND, BMC={len(fav_data['bmc']['blocks'])} blocs")

    # 4. POST /predict (Risqué EUR)
    r_risk = client.post("/predict", json=SAMPLE_PAYLOAD_RISKY)
    assert r_risk.status_code == 200
    risk_data = r_risk.get_json()
    assert risk_data["success_probability"] < fav_data["success_probability"], (
        f"Expected risky score ({risk_data['success_probability']}) < favorable ({fav_data['success_probability']})"
    )
    print(f"[OK] POST /predict (Risqué)    -> {risk_data['success_probability']}% ({risk_data['status_label']})")

    print("\nExemple JSON complet retourné par POST /predict :")
    print(json.dumps(fav_data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_tests()
