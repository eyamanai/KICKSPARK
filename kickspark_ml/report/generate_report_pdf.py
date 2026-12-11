"""
KICKSPARK ML — Générateur automatique du rapport PDF final
Génère `report/rapport_mini_projet.pdf` en intégrant les vraies métriques (`model/metrics.json`)
et les graphiques générés dans `outputs/plots/`.

Utilise Chromium headless s'il est disponible pour un rendu A4 soigné,
avec fallback automatique vers Matplotlib PdfPages.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import shutil
import subprocess

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "model"
PLOTS_DIR = ROOT_DIR / "outputs" / "plots"
REPORT_DIR = ROOT_DIR / "report"


def _img_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html_report(metrics: dict) -> str:
    cls = metrics.get("classification", {})
    reg = metrics.get("regression", {})
    gen = metrics.get("generalization", {})
    best_cls = cls.get("best_metrics", {})
    best_reg = reg.get("best_metrics", {})
    delay_m = reg.get("delay_metrics", {})

    cls_rows = "".join(
        f"<tr><td><strong>{r['model']}</strong></td><td>{r['accuracy']*100:.1f}%</td>"
        f"<td>{r['precision']*100:.1f}%</td><td>{r['recall']*100:.1f}%</td>"
        f"<td>{r['f1_score']*100:.1f}%</td><td>{r['roc_auc']:.3f}</td></tr>"
        for r in cls.get("comparison", [])
    )

    reg_rows = "".join(
        f"<tr><td><strong>{r['model']}</strong></td><td>{r['mae']:,.2f} $</td>"
        f"<td>{r['rmse']:,.2f} $</td><td>{r['r2']:.4f}</td></tr>"
        for r in reg.get("comparison", [])
    )

    gen_rows = "".join(
        f"<tr><td><strong>{r['region']}</strong></td><td>{r['samples']}</td>"
        f"<td>{r['accuracy']*100:.1f}%</td><td>{r['f1_score']*100:.1f}%</td><td>{r['roc_auc']:.3f}</td></tr>"
        for r in gen.get("by_region", [])
    )

    plots = {
        "p1": _img_to_data_uri(PLOTS_DIR / "01_eda_correlations_risk.png"),
        "p2": _img_to_data_uri(PLOTS_DIR / "02_eda_distributions_budget.png"),
        "p4": _img_to_data_uri(PLOTS_DIR / "04_model_comparison.png"),
        "p5": _img_to_data_uri(PLOTS_DIR / "05_confusion_matrix_roc.png"),
        "p7": _img_to_data_uri(PLOTS_DIR / "07_residuals_plot.png"),
        "p8": _img_to_data_uri(PLOTS_DIR / "08_global_generalization.png"),
    }

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8" />
<title>Rapport Mini-Projet ML — KICKSPARK</title>
<style>
  @page {{ size: A4; margin: 18mm 16mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #111827; line-height: 1.5; font-size: 10.5pt; }}
  .cover-header {{ border: 2px solid #4314d4; border-radius: 10px; padding: 14px 18px; margin-bottom: 18px; background: #faf7ff; }}
  .meta-grid {{ display: flex; justify-content: space-between; font-size: 9.5pt; color: #374151; margin-bottom: 8px; }}
  h1 {{ color: #4314d4; font-size: 20pt; margin: 6px 0 4px; }}
  .subtitle {{ color: #f55536; font-weight: 700; font-size: 11.5pt; margin: 0; }}
  h2 {{ color: #4314d4; font-size: 13.5pt; border-bottom: 2px solid #e5e7eb; padding-bottom: 4px; margin-top: 20px; page-break-after: avoid; }}
  h3 {{ color: #1f2937; font-size: 11pt; margin-top: 12px; page-break-after: avoid; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 14px; font-size: 9.5pt; }}
  th, td {{ border: 1px solid #d1d5db; padding: 6px 8px; text-align: left; }}
  th {{ background: #f3f4f6; color: #111827; }}
  .kpi-row {{ display: flex; gap: 10px; margin: 10px 0; }}
  .kpi {{ flex: 1; border: 1px solid #e5e7eb; border-radius: 8px; padding: 8px 10px; background: #f9fafb; }}
  .kpi strong {{ display: block; font-size: 13pt; color: #4314d4; }}
  .fig {{ text-align: center; margin: 10px 0 14px; page-break-inside: avoid; }}
  .fig img {{ max-width: 100%; max-height: 240px; border: 1px solid #e5e7eb; border-radius: 6px; }}
  .fig-cap {{ font-size: 8.8pt; color: #4b5563; margin-top: 4px; font-style: italic; }}
  code {{ background: #f3f4f6; padding: 1px 5px; border-radius: 4px; font-size: 9pt; }}
</style>
</head>
<body>
  <div class="cover-header">
    <div class="meta-grid">
      <span><strong>Institut Supérieur d'Informatique du Kef (ISI Kef)</strong> — Filière L3</span>
      <span><strong>AU : 2025–2026</strong> | Matière : Machine Learning</span>
    </div>
    <h1>Mini-Projet ML : KICKSPARK</h1>
    <p class="subtitle">Prédiction du Succès, Analyse des Coûts et Déploiement API Flask &amp; Web</p>
    <p style="margin:6px 0 0;font-size:9.5pt;">Enseignante : <strong>Raouia BOUABDALLAH</strong></p>
  </div>

  <h2>1. Introduction et objectif du projet</h2>
  <p>
    <strong>KICKSPARK</strong> est une solution complète de Machine Learning destinée à évaluer la viabilité
    d'un projet avant son lancement. Le système combine un modèle principal de classification binaire
    (<em>Succès vs Échec</em>) et un modèle secondaire de régression financière (<em>Cost Monitoring</em>) afin
    d'estimer la probabilité de succès, le coût réel final, le risque de dépassement budgétaire et les
    optimisations actionnables via une interface web connectée à une API Flask.
  </p>

  <h2>2. Description des jeux de données</h2>
  <p>Trois jeux de données complémentaires inspirés de Kaggle sont exploités (avec génération reproductible de secours dans <code>data/generate_datasets.py</code>) :</p>
  <ul>
    <li><strong>Dataset 1 — Project Management Risk Raw (2 500 lignes, 18 colonnes) :</strong> budget converti en USD, taille d'équipe, disponibilité des ressources, complexité, expérience, méthodologie, écart budgétaire, efficacité et enrichissement géographique <code>Country</code>/<code>Region</code>.</li>
    <li><strong>Dataset 2 — Cost Monitoring Dataset (2 000 lignes, 13 colonnes) :</strong> ventilation <code>labor_cost</code>, <code>material_cost</code>, <code>equipment_cost</code>, <code>labor_hours</code>, <code>efficiency_score</code>, <code>actual_cost_usd</code> et <code>delay_days</code>.</li>
    <li><strong>Dataset 3 — Civil Engineering Global Dataset (1 500 lignes, 10 colonnes) :</strong> validation de généralisation sur l'Afrique, l'Europe et les Amériques (cible <code>is_good</code>).</li>
  </ul>
  <div class="fig">
    <img src="{plots['p1']}" alt="Matrices de corrélation" />
    <div class="fig-cap">Figure 1 : Matrices de corrélation des variables (Datasets 1 et 2).</div>
  </div>
  <div class="fig">
    <img src="{plots['p2']}" alt="Distributions budgets et coûts" />
    <div class="fig-cap">Figure 2 : Distribution des budgets USD selon le succès et impact de l'efficacité sur la variance des coûts.</div>
  </div>

  <h2>3. Modélisation et justification des modèles choisis</h2>
  <p>
    Les données sont traitées par un <code>Pipeline</code> Scikit-Learn encapsulant un <code>ColumnTransformer</code> :
    imputation médiane + standardisation (<code>StandardScaler</code>) pour les variables numériques, imputation par le mode
    + encodage <code>OneHotEncoder(handle_unknown="ignore")</code> pour les variables catégorielles, puis séparation
    stratifiée <strong>80% apprentissage / 20% test</strong> (<code>random_state=42</code>).
  </p>
  <table>
    <thead><tr><th>Modèle de Classification</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>ROC-AUC</th></tr></thead>
    <tbody>{cls_rows}</tbody>
  </table>
  <p>
    Le modèle <strong>{cls.get('best_model', 'Gradient Boosting')}</strong> est retenu comme classifieur principal grâce au meilleur score
    F1 ({best_cls.get('f1_score', 0)*100:.1f}%) et à sa capacité à modéliser les interactions non linéaires entre efficacité, ressources et complexité.
  </p>
  <div class="fig">
    <img src="{plots['p4']}" alt="Comparaison des modèles" />
    <div class="fig-cap">Figure 3 : Comparaison comparative des 5 classifieurs sur le jeu de test.</div>
  </div>

  <h2>4. Évaluation des modèles et interprétation</h2>
  <div class="kpi-row">
    <div class="kpi"><span>Accuracy (Test)</span><strong>{best_cls.get('accuracy', 0)*100:.1f}%</strong></div>
    <div class="kpi"><span>Precision</span><strong>{best_cls.get('precision', 0)*100:.1f}%</strong></div>
    <div class="kpi"><span>Recall</span><strong>{best_cls.get('recall', 0)*100:.1f}%</strong></div>
    <div class="kpi"><span>F1-score</span><strong>{best_cls.get('f1_score', 0)*100:.1f}%</strong></div>
  </div>
  <div class="fig">
    <img src="{plots['p5']}" alt="Matrice de confusion et courbe ROC" />
    <div class="fig-cap">Figure 4 : Matrice de confusion et courbe ROC du modèle retenu.</div>
  </div>

  <h3>Analyse financière (Régression des coûts) &amp; Graphique des résidus</h3>
  <table>
    <thead><tr><th>Modèle de Régression</th><th>MAE</th><th>RMSE</th><th>R²</th></tr></thead>
    <tbody>{reg_rows}</tbody>
  </table>
  <p>
    Le modèle <strong>{reg.get('best_model', 'Gradient Boosting Regressor')}</strong> atteint un R² de <strong>{best_reg.get('r2', 0):.4f}</strong>
    (RMSE = {best_reg.get('rmse', 0):,.2f} $), tandis que le prédicteur de retard obtient une MAE de <strong>{delay_m.get('mae_days', 0):.2f} jours</strong>.
    Sur le graphique des résidus (Figure 5), les erreurs sont distribuées symétriquement autour de 0, confirmant l'absence de biais systématique.
  </p>
  <div class="fig">
    <img src="{plots['p7']}" alt="Graphique des résidus" />
    <div class="fig-cap">Figure 5 : Graphique des résidus et dispersion Coût Prédit vs Coût Réel.</div>
  </div>

  <h3>Validation de généralisation mondiale (3e Dataset)</h3>
  <table>
    <thead><tr><th>Région</th><th>Échantillons (Test)</th><th>Accuracy</th><th>F1-score</th><th>ROC-AUC</th></tr></thead>
    <tbody>{gen_rows}</tbody>
  </table>
  <div class="fig">
    <img src="{plots['p8']}" alt="Généralisation mondiale" />
    <div class="fig-cap">Figure 6 : Performance de généralisation sur l'Afrique, l'Europe et les Amériques.</div>
  </div>

  <h2>5. Déploiement du modèle (API Flask + Application Web)</h2>
  <ul>
    <li><strong>Sauvegarde &amp; API (`api/app.py`) :</strong> Les pipelines sont sérialisés avec <code>joblib</code> (<code>model/success_model.pkl</code>, <code>model/cost_model.pkl</code>) et exposés via Flask + <code>flask-cors</code> sur <code>/health</code>, <code>/metrics</code> et <code>POST /predict</code> (avec conversion automatique des devises vers USD, impacts locaux et suggestions chiffrées).</li>
    <li><strong>Interface Web KICKSPARK (`web/`) :</strong> L'application conserve l'identité visuelle complète sur 3 pages : accueil (<code>index.html</code>), formulaire multi-sections de diagnostic (<code>index2.html</code> + <code>conf2.js</code>) et tableau de bord dynamique avec simulation interactive en temps réel (<code>index3.html</code> + <code>conf3.js</code>).</li>
  </ul>

  <h2>6. Conclusion et pistes d'amélioration</h2>
  <p>
    Le projet KICKSPARK démontre l'intégration complète d'une chaîne Data Science en production : analyse exploratoire multi-sources,
    comparaison rigoureuse de modèles, évaluation statistique complète, exposition REST Flask et interface web intuitive.
    Les perspectives futures incluent l'analyse sémantique par NLP de la description du projet et la connexion à des taux de change en temps réel.
  </p>
</body>
</html>
"""


def main() -> None:
    with open(MODEL_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    html_path = REPORT_DIR / "rapport_mini_projet.html"
    pdf_path = REPORT_DIR / "rapport_mini_projet.pdf"
    html_content = build_html_report(metrics)
    html_path.write_text(html_content, encoding="utf-8")

    chromium_bin = (
        shutil.which("chromium")
        or shutil.which("google-chrome")
        or "/ms-playwright/chrome-headless-shell-linux64/chrome-headless-shell"
    )
    if Path(chromium_bin).exists():
        cmd = [
            chromium_bin,
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            f"--print-to-pdf={pdf_path}",
            "--no-pdf-header-footer",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and pdf_path.exists():
            print(f"[OK] PDF généré via Chromium : {pdf_path} ({pdf_path.stat().st_size} octets)")
            return

    # Fallback Matplotlib PdfPages si Chromium n'est pas présent
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.1, 0.9, "Mini-Projet Machine Learning — KICKSPARK (ISI Kef)", fontsize=16, fontweight="bold")
        fig.text(0.1, 0.85, "Voir report/rapport_mini_projet.md pour le texte complet.", fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)
        for img_path in sorted(PLOTS_DIR.glob("*.png")):
            fig, ax = plt.subplots(figsize=(11, 7))
            ax.imshow(plt.imread(img_path))
            ax.axis("off")
            ax.set_title(img_path.name)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"[OK] PDF généré via Matplotlib fallback : {pdf_path}")


if __name__ == "__main__":
    main()
