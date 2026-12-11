document.addEventListener("DOMContentLoaded", () => {
  let baselineScore = 84;
  const CIRCUMFERENCE = 2 * Math.PI * 74; // r = 74 -> 464.96

  const gaugeArc = document.getElementById("gaugeArc");
  const gaugePercent = document.getElementById("gaugePercent");
  const gaugeStatus = document.getElementById("gaugeStatus");
  const outlookHeading = document.getElementById("outlookHeading");
  const outlookDescription = document.getElementById("outlookDescription");
  const impactChart = document.getElementById("impactChart");
  const strengthsGrid = document.getElementById("strengthsGrid");
  const metricAccuracy = document.getElementById("metricAccuracy");
  const metricPrecision = document.getElementById("metricPrecision");
  const metricRecall = document.getElementById("metricRecall");
  const metricF1 = document.getElementById("metricF1");
  const metricsSubtitle = document.getElementById("metricsSubtitle");
  const riskBarsChart = document.getElementById("riskBarsChart");
  const riskList = document.getElementById("riskList");
  const suggestionsList = document.getElementById("suggestionsList");

  // Extended Cost, BMC & Improvement DOM elements
  const costTotalSubtitle = document.getElementById("costTotalSubtitle");
  const costStatusPill = document.getElementById("costStatusPill");
  const totalCostValue = document.getElementById("totalCostValue");
  const totalCostSub = document.getElementById("totalCostSub");
  const budgetGoalValue = document.getElementById("budgetGoalValue");
  const budgetGoalSub = document.getElementById("budgetGoalSub");
  const predictedCostValue = document.getElementById("predictedCostValue");
  const predictedOverrunSub = document.getElementById("predictedOverrunSub");
  const predictedDelayValue = document.getElementById("predictedDelayValue");
  const laborHoursSub = document.getElementById("laborHoursSub");
  const costBreakdownLegend = document.getElementById("costBreakdownLegend");
  const barLabor = document.getElementById("barLabor");
  const barMaterial = document.getElementById("barMaterial");
  const barEquipment = document.getElementById("barEquipment");
  const bmcSubtitle = document.getElementById("bmcSubtitle");
  const bmcGrid = document.getElementById("bmcGrid");
  const impCurrentScore = document.getElementById("impCurrentScore");
  const impProjectedScore = document.getElementById("impProjectedScore");
  const burnRateValue = document.getElementById("burnRateValue");
  const hourlyCostValue = document.getElementById("hourlyCostValue");
  const contingencyValue = document.getElementById("contingencyValue");
  const improvementGrid = document.getElementById("improvementGrid");

  const userMenuBtn = document.getElementById("userMenuBtn");
  const userDropdown = document.getElementById("userDropdown");
  const resetSimBtn = document.getElementById("resetSimBtn");
  const printReportBtn = document.getElementById("printReportBtn");
  const downloadZipLink = document.getElementById("downloadZipLink");

  function getMetricsEndpoint() {
    const isFile = window.location.protocol === "file:";
    const isStandaloneLocal =
      (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost") &&
      window.location.port !== "3000";
    if (isFile || isStandaloneLocal) {
      return "http://127.0.0.1:5000/metrics";
    }
    return "/metrics";
  }

  if (downloadZipLink && window.location.protocol !== "file:" && (window.location.port === "3000" || window.location.hostname.includes("run.app"))) {
    downloadZipLink.hidden = false;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(num) {
    return Math.round(Number(num) || 0)
      .toString()
      .replace(/\B(?=(\d{3})+(?!\d))/g, " ");
  }

  function updateGauge(score) {
    const clampedScore = Math.max(0, Math.min(99, Math.round(score)));
    const offset = CIRCUMFERENCE * (1 - clampedScore / 100);

    if (gaugeArc) gaugeArc.style.strokeDashoffset = offset.toFixed(2);
    if (gaugePercent) gaugePercent.textContent = `${clampedScore}%`;

    if (gaugeStatus) {
      if (clampedScore >= 85) {
        gaugeStatus.innerHTML = "Optimal Success<br />Potential";
      } else if (clampedScore >= 65) {
        gaugeStatus.innerHTML = "High Success<br />Potential";
      } else if (clampedScore >= 45) {
        gaugeStatus.innerHTML = "Moderate Success<br />Potential";
      } else {
        gaugeStatus.innerHTML = "High Risk<br />Profile";
      }
    }
  }

  function bindSuggestionEvents() {
    const suggestionRows = document.querySelectorAll(".suggestion-row");
    suggestionRows.forEach((row) => {
      function toggleSuggestion() {
        const isPressed = row.getAttribute("aria-pressed") === "true";
        row.setAttribute("aria-pressed", String(!isPressed));

        let totalBoost = 0;
        document.querySelectorAll(".suggestion-row").forEach((item) => {
          if (item.getAttribute("aria-pressed") === "true") {
            totalBoost += Number(item.dataset.boost) || 0;
          }
        });

        updateGauge(baselineScore + totalBoost);
      }

      row.addEventListener("click", toggleSuggestion);
      row.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          toggleSuggestion();
        }
      });
    });
  }

  function getStrengthIcon(theme) {
    if (theme === "mint") {
      return {
        circleClass: "bg-mint-soft",
        svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 3L5 6V11.5C5 16.2 8 20.4 12 21.8C16 20.4 19 16.2 19 11.5V6L12 3Z" fill="#16A34A"/><path d="M9.2 11.5L12 14.3L14.8 11.5" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`
      };
    }
    if (theme === "purple") {
      return {
        circleClass: "bg-purple-soft",
        svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M14.5 4.5C17.2 4.2 19.5 4.8 19.5 4.8C19.5 4.8 20.1 7.1 19.8 9.8C19.4 12.6 17.5 14.8 15.2 16.4L11.8 18.8L9.6 16.6L6.6 17.4L7.4 14.4L5.2 12.2L7.6 8.8C9.2 6.5 11.4 4.8 14.5 4.5Z" fill="#7526E3"/><circle cx="14.5" cy="9.5" r="1.6" fill="#FFFFFF"/><path d="M5.5 18.5L8 16" stroke="#7526E3" stroke-width="2" stroke-linecap="round"/></svg>`
      };
    }
    if (theme === "peach") {
      return {
        circleClass: "bg-peach-soft",
        svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M4 15.5L9.5 10L13 13.5L19.5 7" stroke="#F55B38" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/><path d="M15 7H19.5V11.5" stroke="#F55B38" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/><path d="M4 18.5H20" stroke="#F55B38" stroke-width="1.8" stroke-linecap="round"/></svg>`
      };
    }
    return {
      circleClass: "bg-yellow-soft",
      svg: `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><circle cx="12" cy="12" r="8.5" fill="#FACC15"/><text x="12" y="15.5" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="800" font-family="Plus Jakarta Sans, sans-serif">$</text></svg>`
    };
  }

  function getSuggestionIcon(theme) {
    if (theme === "peach") {
      return {
        bgClass: "bg-peach-soft",
        svg: `<svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><rect x="3" y="4.5" width="14" height="11" rx="2" stroke="#F55B38" stroke-width="1.6"/><path d="M6.5 11.5L9 9L11 11L13.8 8.2" stroke="#F55B38" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`
      };
    }
    if (theme === "purple") {
      return {
        bgClass: "bg-purple-soft",
        svg: `<svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M10 3L4.5 5.3V9.6C4.5 13.3 6.8 16.6 10 17.7C13.2 16.6 15.5 13.3 15.5 9.6V5.3L10 3Z" stroke="#7526E3" stroke-width="1.6" stroke-linejoin="round"/><path d="M8 9.8L10 11.8L12 9.8" stroke="#7526E3" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`
      };
    }
    return {
      bgClass: "bg-mint-soft",
      svg: `<svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><rect x="8" y="3.5" width="4" height="3.5" rx="0.8" stroke="#16A34A" stroke-width="1.5"/><rect x="4" y="13" width="4" height="3.5" rx="0.8" stroke="#16A34A" stroke-width="1.5"/><rect x="12" y="13" width="4" height="3.5" rx="0.8" stroke="#16A34A" stroke-width="1.5"/><path d="M10 7V10M6 13V10H14V13" stroke="#16A34A" stroke-width="1.5" stroke-linecap="round"/></svg>`
    };
  }

  function renderCostSection(ca) {
    if (!ca) return;
    const curr = ca.currency || "TND";
    const totalLocal = ca.total_entered_cost_local ?? ca.entered_sum_local ?? 0;
    const totalUsd = ca.total_entered_cost_usd ?? 0;
    const goalLocal = ca.budget_goal_local ?? 25000;
    const goalUsd = ca.budget_goal_usd ?? 8000;
    const predLocal = ca.predicted_actual_cost_local ?? totalLocal;
    const overrun = Number(ca.overrun_pct ?? 0);
    const delay = Number(ca.predicted_delay_days ?? 0);

    if (costTotalSubtitle) {
      costTotalSubtitle.textContent = ca.has_breakdown
        ? `Somme exacte des coûts saisis (${fmtNum(totalLocal)} ${curr}) comparée au budget (${fmtNum(goalLocal)} ${curr}) et au coût final prédit.`
        : `Ventilation proportionnelle estimée sur la base de ${fmtNum(goalLocal)} ${curr} (${fmtNum(goalUsd)} USD).`;
    }
    if (costStatusPill) {
      costStatusPill.className = "status-tag " + (overrun > 12 ? "tag-coral" : overrun > 2 ? "tag-yellow" : "tag-mint");
      costStatusPill.textContent = overrun > 12
        ? `Risque Dépassement (${overrun > 0 ? "+" : ""}${overrun}%)`
        : overrun > 2
          ? `Léger Écart (${overrun > 0 ? "+" : ""}${overrun}%)`
          : `Budget Maîtrisé (${overrun > 0 ? "+" : ""}${overrun}%)`;
    }

    if (totalCostValue) totalCostValue.textContent = `${fmtNum(totalLocal)} ${curr}`;
    if (totalCostSub) totalCostSub.textContent = `Équiv. ${fmtNum(totalUsd)} USD`;
    if (budgetGoalValue) budgetGoalValue.textContent = `${fmtNum(goalLocal)} ${curr}`;
    if (budgetGoalSub) budgetGoalSub.textContent = `Équiv. ${fmtNum(goalUsd)} USD`;
    if (predictedCostValue) predictedCostValue.textContent = `${fmtNum(predLocal)} ${curr}`;
    if (predictedOverrunSub) predictedOverrunSub.textContent = `Écart : ${overrun >= 0 ? "+" : ""}${overrun}% (Marge : ${fmtNum(goalLocal - predLocal)} ${curr})`;
    if (predictedDelayValue) predictedDelayValue.textContent = `${delay.toFixed(1)} jours`;
    if (laborHoursSub) laborHoursSub.textContent = `${fmtNum(ca.labor_hours || 400)} h sur ${ca.duration_days || 30} jours`;

    const shares = ca.cost_shares_pct || { labor_pct: 50, material_pct: 28, equipment_pct: 22 };
    if (costBreakdownLegend) {
      costBreakdownLegend.innerHTML = `
        <span class="legend-item"><i class="dot dot-purple"></i>Main d'œuvre : ${fmtNum(ca.labor_local)} ${curr} (${shares.labor_pct}%)</span>
        <span class="legend-item"><i class="dot dot-coral"></i>Matériaux : ${fmtNum(ca.material_local)} ${curr} (${shares.material_pct}%)</span>
        <span class="legend-item"><i class="dot dot-mint"></i>Équipements : ${fmtNum(ca.equipment_local)} ${curr} (${shares.equipment_pct}%)</span>
      `;
    }
    if (barLabor) barLabor.style.width = `${shares.labor_pct}%`;
    if (barMaterial) barMaterial.style.width = `${shares.material_pct}%`;
    if (barEquipment) barEquipment.style.width = `${shares.equipment_pct}%`;
  }

  function renderBmcSection(bmc) {
    if (!bmcGrid || !bmc || !Array.isArray(bmc.blocks)) return;
    if (bmcSubtitle) {
      bmcSubtitle.textContent = `Business Model Canvas exact pour ${bmc.project_title || "le projet"} — Secteur ${bmc.sector || ""} (${bmc.country || ""}, ${bmc.currency || ""}).`;
    }
    bmcGrid.innerHTML = bmc.blocks
      .map((blk) => {
        const itemsHtml = (blk.items || []).map((it) => `<li>${escapeHtml(it)}</li>`).join("");
        return `
          <article class="bmc-block bmc-${escapeHtml(blk.key)}">
            <h3 class="bmc-block-title">${escapeHtml(blk.title)}</h3>
            <ul class="bmc-block-list">${itemsHtml}</ul>
          </article>
        `;
      })
      .join("");
  }

  function renderImprovementSection(imp, curr) {
    if (!imp) return;
    const currency = curr || "TND";
    if (impCurrentScore) impCurrentScore.textContent = `${imp.current_score}%`;
    if (impProjectedScore) impProjectedScore.textContent = `${imp.projected_score}% (+${imp.potential_gain}%)`;
    if (burnRateValue) burnRateValue.textContent = `${fmtNum(imp.burn_rate_daily_local)} ${currency}/jour`;
    if (hourlyCostValue) hourlyCostValue.textContent = `${Number(imp.hourly_labor_cost_local || 0).toFixed(1)} ${currency}/h`;
    if (contingencyValue) contingencyValue.textContent = `${fmtNum(imp.recommended_contingency_local)} ${currency} (${imp.recommended_buffer_pct}%)`;

    if (improvementGrid && Array.isArray(imp.recommendations)) {
      improvementGrid.innerHTML = imp.recommendations
        .map(
          (rec) => `
            <div class="imp-card">
              <div class="imp-card-top">
                <span class="imp-axis">${escapeHtml(rec.axis)}</span>
                <span class="imp-priority">${escapeHtml(rec.priority)}</span>
              </div>
              <p class="imp-diag">${escapeHtml(rec.diagnosis)}</p>
              <p class="imp-action">${escapeHtml(rec.action)}</p>
            </div>
          `
        )
        .join("");
    }
  }

  function getDefaultExtendedData() {
    const costAnalysis = {
      currency: "TND",
      has_breakdown: true,
      budget_goal_local: 25000,
      budget_goal_usd: 8000,
      labor_local: 12000,
      material_local: 6750,
      equipment_local: 5000,
      labor_hours: 400,
      duration_days: 30,
      total_entered_cost_local: 23750,
      total_entered_cost_usd: 7600,
      predicted_actual_cost_local: 25674,
      overrun_pct: 2.7,
      predicted_delay_days: 4.2,
      cost_shares_pct: { labor_pct: 50.5, material_pct: 28.4, equipment_pct: 21.1 }
    };
    const bmc = {
      project_title: "Projet Démo KICKSPARK",
      sector: "Technology",
      country: "TN",
      currency: "TND",
      blocks: [
        { key: "key_partners", title: "1. Partenaires Clés", items: ["Fournisseurs Cloud & IoT", "Partenaires R&D", "Écosystème local (TN)"] },
        { key: "key_activities", title: "2. Activités Clés", items: ["Développement Agile", "Contrôle qualité", "Pilotage sur 30 jours"] },
        { key: "key_resources", title: "3. Ressources Clés", items: ["Équipe : 10 personnes (Senior)", "Ressources Medium | RH High", "400 h estimées"] },
        { key: "value_propositions", title: "4. Proposition de Valeur", items: ["Solution innovante optimisant les coûts opérationnels.", "Méthodologie Agile maîtrisée"] },
        { key: "customer_relationships", title: "5. Relations Clients", items: ["Onboarding assisté", "Support réactif", "Communauté"] },
        { key: "channels", title: "6. Canaux de Distribution", items: ["Plateforme web directe", "Réseaux sociaux", "Partenariats B2B"] },
        { key: "customer_segments", title: "7. Segments de Clients", items: ["PME & startups", "Établissements connectés", "Early-adopters"] },
        { key: "cost_structure", title: "8. Structure de Coûts (Exacte)", items: ["Main d'œuvre : 12 000 TND (50.5%)", "Matériaux : 6 750 TND (28.4%)", "Équipements : 5 000 TND (21.1%)", "Coût Total : 23 750 TND | Prédit ML : 25 674 TND"] },
        { key: "revenue_streams", title: "9. Flux de Revenus & Objectif", items: ["Vente directe / Licence", "Abonnement SaaS", "Budget cible : 25 000 TND", "Seuil rentabilité (+25%) : 32 093 TND"] }
      ]
    };
    const improvement = {
      current_score: 84,
      projected_score: 94,
      potential_gain: 10,
      burn_rate_daily_local: 856,
      hourly_labor_cost_local: 30,
      recommended_buffer_pct: 10,
      recommended_contingency_local: 2500,
      recommendations: [
        { axis: "Optimisation Budgétaire", priority: "Maintien & Marge", diagnosis: "Léger écart prédit de +2.7%.", action: "Constituer une réserve de 2 500 TND (10%) pour sécuriser les achats." },
        { axis: "Productivité & Ressources", priority: "Priorité Moyenne", diagnosis: "Efficacité moyenne sur les ressources.", action: "Standardiser les sprints Agile de 7 jours pour réduire le retard." },
        { axis: "Gouvernance Équipe", priority: "Optimisation", diagnosis: "Équipe Senior de 10 membres.", action: "Suivre hebdomadairement les 400 h de charge." },
        { axis: "Calendrier & Lancement", priority: "Recommandé", diagnosis: "Durée de 30 jours (856 TND/jour).", action: "Activer un pré-lancement 14 jours avant la mise en marché." }
      ]
    };
    return { costAnalysis, bmc, improvement };
  }

  function renderPredictionResult(result) {
    baselineScore = Number(result.success_probability) || 84;
    updateGauge(baselineScore);

    if (outlookHeading && result.outlook_heading) {
      outlookHeading.textContent = result.outlook_heading;
    }
    if (outlookDescription && result.outlook_description) {
      outlookDescription.textContent = result.outlook_description;
    }

    if (impactChart && Array.isArray(result.key_variable_impacts)) {
      const barColors = ["bar-mint", "bar-yellow", "bar-coral", "bar-purple"];
      impactChart.innerHTML = result.key_variable_impacts
        .map((item, idx) => {
          const isNeg = item.direction === "negative" || item.delta_pct < 0;
          const deltaText = item.delta_pct >= 0 ? `+${item.delta_pct}%` : `${item.delta_pct}%`;
          const barClass = isNeg ? "bar-purple" : barColors[idx % barColors.length];
          const negBar = isNeg ? `<div class="var-bar ${barClass}" style="width: ${item.bar_pct}%"></div>` : "";
          const posBar = !isNeg ? `<div class="var-bar ${barClass}" style="width: ${item.bar_pct}%"></div>` : "";
          return `
            <div class="diverging-row" role="listitem">
              <span class="var-name">${escapeHtml(item.label)}</span>
              <div class="var-track">
                <div class="var-neg-zone">${negBar}</div>
                <div class="var-axis"></div>
                <div class="var-pos-zone">${posBar}</div>
              </div>
              <span class="var-delta">${escapeHtml(deltaText)}</span>
            </div>
          `;
        })
        .join("");
    }

    if (strengthsGrid && Array.isArray(result.strengths)) {
      strengthsGrid.innerHTML = result.strengths
        .map((st) => {
          const icon = getStrengthIcon(st.theme);
          return `
            <div class="strength-item">
              <div class="strength-icon-circle ${icon.circleClass}">${icon.svg}</div>
              <h3 class="strength-heading">${escapeHtml(st.title)}</h3>
              <p class="strength-text">${escapeHtml(st.text)}</p>
            </div>
          `;
        })
        .join("");
    }

    if (result.model_metrics) {
      const m = result.model_metrics;
      if (metricAccuracy) metricAccuracy.textContent = `${m.accuracy}%`;
      if (metricPrecision) metricPrecision.textContent = `${m.precision}%`;
      if (metricRecall) metricRecall.textContent = `${m.recall}%`;
      if (metricF1) metricF1.textContent = `${m.f1_score}%`;
      if (metricsSubtitle && m.model_name) {
        metricsSubtitle.textContent = `ML model performance (${m.model_name}) evaluated on test split.`;
      }
    }

    if (riskBarsChart && riskList && Array.isArray(result.risk_factors)) {
      riskBarsChart.innerHTML = result.risk_factors
        .map(
          (r) =>
            `<div class="risk-bar ${escapeHtml(r.color)}" style="height: ${Number(r.height_px) || 60}px" title="${escapeHtml(r.label)}: ${r.pct}%"></div>`
        )
        .join("");
      riskList.innerHTML = result.risk_factors
        .map(
          (r) =>
            `<li><span>${escapeHtml(r.label)}</span><strong>(${r.pct}%)</strong></li>`
        )
        .join("");
    }

    if (suggestionsList && Array.isArray(result.optimization_suggestions)) {
      suggestionsList.innerHTML = result.optimization_suggestions
        .map((s) => {
          const icon = getSuggestionIcon(s.theme);
          return `
            <li class="suggestion-row" data-boost="${Number(s.boost) || 2}" role="button" tabindex="0" aria-pressed="false">
              <div class="suggestion-left">
                <span class="suggestion-icon ${icon.bgClass}">${icon.svg}</span>
                <span class="suggestion-text">${escapeHtml(s.text)} (+${Number(s.boost) || 2}%)</span>
              </div>
              <span class="impact-badge ${escapeHtml(s.badge_class || "badge-medium")}">${escapeHtml(s.impact_level || "Impact")}</span>
            </li>
          `;
        })
        .join("");
    }

    const fallbackExt = getDefaultExtendedData();
    renderCostSection(result.cost_analysis || fallbackExt.costAnalysis);
    renderBmcSection(result.bmc || fallbackExt.bmc);
    renderImprovementSection(result.improvement_analysis || fallbackExt.improvement, result.cost_analysis?.currency);
  }

  async function loadDegradedMetrics() {
    try {
      const res = await fetch(getMetricsEndpoint());
      if (!res.ok) return;
      const metrics = await res.json();
      const best = metrics?.classification?.best_metrics;
      if (best) {
        if (metricAccuracy) metricAccuracy.textContent = `${Math.round(best.accuracy * 100)}%`;
        if (metricPrecision) metricPrecision.textContent = `${Math.round(best.precision * 100)}%`;
        if (metricRecall) metricRecall.textContent = `${Math.round(best.recall * 100)}%`;
        if (metricF1) metricF1.textContent = `${Math.round(best.f1_score * 100)}%`;
        if (metricsSubtitle && metrics.classification.best_model) {
          metricsSubtitle.textContent = `ML model performance (${metrics.classification.best_model}) evaluated on test split.`;
        }
      }
    } catch {
      // Mode dégradé silencieux
    }
  }

  const stored = sessionStorage.getItem("kickspark_result");
  if (stored) {
    try {
      const parsed = JSON.parse(stored);
      renderPredictionResult(parsed);
    } catch (e) {
      console.warn("Erreur lecture sessionStorage :", e);
      const fallbackExt = getDefaultExtendedData();
      updateGauge(baselineScore);
      renderCostSection(fallbackExt.costAnalysis);
      renderBmcSection(fallbackExt.bmc);
      renderImprovementSection(fallbackExt.improvement, "TND");
      loadDegradedMetrics();
    }
  } else {
    const fallbackExt = getDefaultExtendedData();
    updateGauge(baselineScore);
    renderCostSection(fallbackExt.costAnalysis);
    renderBmcSection(fallbackExt.bmc);
    renderImprovementSection(fallbackExt.improvement, "TND");
    loadDegradedMetrics();
  }

  bindSuggestionEvents();

  if (userMenuBtn && userDropdown) {
    userMenuBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      const isOpen = !userDropdown.hidden;
      userDropdown.hidden = isOpen;
      userMenuBtn.setAttribute("aria-expanded", String(!isOpen));
    });
  }

  if (resetSimBtn) {
    resetSimBtn.addEventListener("click", () => {
      document.querySelectorAll(".suggestion-row").forEach((row) => row.setAttribute("aria-pressed", "false"));
      updateGauge(baselineScore);
      if (userDropdown) userDropdown.hidden = true;
      if (userMenuBtn) userMenuBtn.setAttribute("aria-expanded", "false");
    });
  }

  if (printReportBtn) {
    printReportBtn.addEventListener("click", () => {
      if (userDropdown) userDropdown.hidden = true;
      if (userMenuBtn) userMenuBtn.setAttribute("aria-expanded", "false");
      window.print();
    });
  }

  document.addEventListener("click", () => {
    if (userDropdown && !userDropdown.hidden) {
      userDropdown.hidden = true;
      if (userMenuBtn) userMenuBtn.setAttribute("aria-expanded", "false");
    }
  });
});
