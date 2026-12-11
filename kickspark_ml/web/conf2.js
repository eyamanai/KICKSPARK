document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("diagnosticForm");
  if (!form) return;

  const goalInput = document.getElementById("goalInput");
  const goalSlider = document.getElementById("goalSlider");
  const goalCurrencyCode = document.getElementById("goalCurrencyCode");
  const durationSlider = document.getElementById("durationSlider");
  const durationValue = document.getElementById("durationValue");
  const launchedDateInput = document.getElementById("launchedDateInput");
  const deadlineDateInput = document.getElementById("deadlineDateInput");
  const segmentButtons = document.querySelectorAll(".segment-btn");
  const resetBtn = document.getElementById("resetBtn");
  const secondaryRow = document.getElementById("secondaryRow");
  const launchBtn = document.getElementById("launchAnalysisBtn");
  const launchBtnLabel = document.getElementById("launchBtnLabel");
  const formStatusMsg = document.getElementById("formStatusMsg");

  const formState = {
    main_category: "Technology",
    methodology: "Agile",
    category: "Medium",
    resources: "Medium",
    country: "TN",
    currency: "TND",
    human: "High",
    variance: "Neutral",
    efficiency: "Medium",
    experience: "quarter"
  };

  function getApiEndpoint() {
    const isFile = window.location.protocol === "file:";
    const isStandaloneLocal =
      (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost") &&
      window.location.port !== "3000";
    if (isFile || isStandaloneLocal) {
      return "http://127.0.0.1:5000/predict";
    }
    return "/predict";
  }

  function formatSpacedNumber(num) {
    return Math.round(num)
      .toString()
      .replace(/\B(?=(\d{3})+(?!\d))/g, " ");
  }

  function updateSliderTrack(slider) {
    if (!slider) return;
    const min = Number(slider.min) || 0;
    const max = Number(slider.max) || 100;
    const val = Number(slider.value) || min;
    const percent = Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100));
    slider.style.background = `linear-gradient(to right, #F55536 0%, #F55536 ${percent}%, #7CE0BE ${percent}%, #7CE0BE 100%)`;
  }

  updateSliderTrack(goalSlider);
  updateSliderTrack(durationSlider);

  if (goalSlider) {
    goalSlider.addEventListener("input", () => {
      goalInput.value = formatSpacedNumber(goalSlider.value);
      updateSliderTrack(goalSlider);
    });
  }

  if (goalInput) {
    goalInput.addEventListener("input", () => {
      const rawDigits = goalInput.value.replace(/\D/g, "");
      if (!rawDigits) return;
      const numericVal = Math.min(60000, Math.max(1000, Number(rawDigits)));
      if (goalSlider) goalSlider.value = numericVal;
      updateSliderTrack(goalSlider);
    });

    goalInput.addEventListener("blur", () => {
      const rawDigits = goalInput.value.replace(/\D/g, "");
      const numericVal = rawDigits
        ? Math.max(1000, Number(rawDigits))
        : 25000;
      goalInput.value = formatSpacedNumber(numericVal);
      if (goalSlider) {
        goalSlider.value = Math.min(60000, numericVal);
        updateSliderTrack(goalSlider);
      }
    });
  }

  if (durationSlider) {
    durationSlider.addEventListener("input", () => {
      durationValue.textContent = `${durationSlider.value} jours`;
      updateSliderTrack(durationSlider);
    });
  }

  function syncDatesToDuration() {
    if (!launchedDateInput?.value || !deadlineDateInput?.value) return;
    const start = new Date(launchedDateInput.value);
    const end = new Date(deadlineDateInput.value);
    const diffDays = Math.round((end.getTime() - start.getTime()) / (1000 * 60 * 60 * 24));
    if (diffDays >= 7) {
      const clamped = Math.min(60, diffDays);
      if (durationSlider) {
        durationSlider.value = String(clamped);
        updateSliderTrack(durationSlider);
      }
      if (durationValue) {
        durationValue.textContent = `${diffDays} jours`;
      }
    }
  }

  launchedDateInput?.addEventListener("change", syncDatesToDuration);
  deadlineDateInput?.addEventListener("change", syncDatesToDuration);

  /* ---------------- Custom selects ---------------- */
  const customSelects = document.querySelectorAll(".custom-select");

  function closeAllSelects(except = null) {
    customSelects.forEach((select) => {
      if (select !== except) {
        select.classList.remove("open");
        const trigger = select.querySelector(".select-trigger");
        if (trigger) trigger.setAttribute("aria-expanded", "false");
      }
    });
  }

  function selectOption(select, option, syncCurrency = true) {
    const trigger = select.querySelector(".select-trigger");
    const valueEl = select.querySelector(".select-value");
    const options = select.querySelectorAll(".select-dropdown li");
    const selectType = select.dataset.select;

    options.forEach((opt) => opt.setAttribute("aria-selected", "false"));
    option.setAttribute("aria-selected", "true");

    const label = option.dataset.label || option.textContent.trim();
    const val = option.dataset.value || label;

    if (valueEl) valueEl.textContent = label;
    if (selectType) formState[selectType] = val;

    if (selectType === "currency" && goalCurrencyCode) {
      goalCurrencyCode.textContent = val;
    }

    if (syncCurrency && selectType === "country" && option.dataset.currency) {
      const currencySelect = document.querySelector('.custom-select[data-select="currency"]');
      const targetCurrOption = currencySelect?.querySelector(
        `.select-dropdown li[data-value="${option.dataset.currency}"]`
      );
      if (currencySelect && targetCurrOption) {
        selectOption(currencySelect, targetCurrOption, false);
      }
    }

    select.classList.remove("open");
    if (trigger) trigger.setAttribute("aria-expanded", "false");
  }

  customSelects.forEach((select) => {
    const trigger = select.querySelector(".select-trigger");
    const options = select.querySelectorAll(".select-dropdown li");

    if (!trigger) return;

    trigger.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = select.classList.contains("open");
      closeAllSelects(select);
      select.classList.toggle("open", !isOpen);
      trigger.setAttribute("aria-expanded", String(!isOpen));
    });

    options.forEach((option) => {
      option.addEventListener("click", (e) => {
        e.stopPropagation();
        selectOption(select, option, true);
      });
    });
  });

  document.addEventListener("click", () => closeAllSelects());

  if (secondaryRow) {
    const openCurrencySelect = () => {
      const currencySelect = document.querySelector('.custom-select[data-select="currency"]');
      const currencyBtn = document.getElementById("currencyBtn");
      if (currencySelect && currencyBtn) {
        closeAllSelects(currencySelect);
        currencySelect.classList.add("open");
        currencyBtn.setAttribute("aria-expanded", "true");
        currencyBtn.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    };
    secondaryRow.addEventListener("click", openCurrencySelect);
    secondaryRow.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openCurrencySelect();
      }
    });
  }

  /* ---------------- Segmented toggle ---------------- */
  segmentButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      segmentButtons.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-pressed", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-pressed", "true");
      formState.experience = btn.dataset.period || "quarter";
    });
  });

  /* ---------------- Reset ---------------- */
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      form.reset();
      if (formStatusMsg) {
        formStatusMsg.hidden = true;
        formStatusMsg.textContent = "";
      }

      if (goalInput) goalInput.value = "25 000";
      if (goalSlider) {
        goalSlider.value = "25000";
        updateSliderTrack(goalSlider);
      }
      if (durationSlider) {
        durationSlider.value = "30";
        updateSliderTrack(durationSlider);
      }
      if (durationValue) durationValue.textContent = "30 jours";
      if (goalCurrencyCode) goalCurrencyCode.textContent = "TND";

      const defaults = {
        main_category: "Technology",
        methodology: "Agile",
        category: "Medium",
        resources: "Medium",
        country: "TN",
        currency: "TND",
        human: "High",
        variance: "Neutral",
        efficiency: "Medium"
      };

      customSelects.forEach((select) => {
        const key = select.dataset.select;
        const targetVal = defaults[key];
        const defaultOpt =
          select.querySelector(`.select-dropdown li[data-value="${targetVal}"]`) ||
          select.querySelector(".select-dropdown li");
        if (defaultOpt) selectOption(select, defaultOpt, false);
      });

      segmentButtons.forEach((b) => {
        const isDefault = b.dataset.period === "quarter";
        b.classList.toggle("active", isDefault);
        b.setAttribute("aria-pressed", String(isDefault));
      });
      formState.experience = "quarter";
    });
  }

  function buildOfflineFallback(payload) {
    let score = 68;
    if (payload.experience === "quarter") score += 10; else score -= 8;
    if (payload.resources === "High") score += 9;
    if (payload.resources === "Low") score -= 12;
    if (payload.efficiency === "High") score += 8;
    if (payload.efficiency === "Low") score -= 10;
    if (payload.variance === "High" || payload.variance === "Critical") score -= 12;
    if (payload.category === "Very High") score -= 8;
    score = Math.max(12, Math.min(96, score));

    const rates = { USD: 1.0, EUR: 1.08, GBP: 1.27, CAD: 0.73, TND: 0.32, MAD: 0.1, DZD: 0.0074, EGP: 0.02, SAR: 0.267, AED: 0.272, TRY: 0.029 };
    const rate = rates[payload.currency] || 1.0;
    const enteredSum = (payload.labor_cost || 0) + (payload.material_cost || 0) + (payload.equipment_cost || 0);
    const hasBreakdown = enteredSum > 0;
    const laborLocal = hasBreakdown ? payload.labor_cost : Math.round(payload.goal * 0.48);
    const materialLocal = hasBreakdown ? payload.material_cost : Math.round(payload.goal * 0.27);
    const equipmentLocal = hasBreakdown ? payload.equipment_cost : Math.round(payload.goal * 0.20);
    const totalLocal = laborLocal + materialLocal + equipmentLocal;
    const predictedLocal = Math.round(totalLocal * (payload.efficiency === "Low" ? 1.15 : 1.04));
    const overrunPct = Number((((predictedLocal - payload.goal) / Math.max(1, payload.goal)) * 100).toFixed(1));
    const denom = Math.max(1, totalLocal);
    const laborPct = Number(((laborLocal / denom) * 100).toFixed(1));
    const materialPct = Number(((materialLocal / denom) * 100).toFixed(1));
    const equipmentPct = Number(Math.max(0, 100 - laborPct - materialPct).toFixed(1));
    const hours = payload.labor_hours > 0 ? payload.labor_hours : 400;
    const days = payload.duration_days || 30;
    const curr = payload.currency || "TND";
    const expLabel = payload.experience === "quarter" ? "Senior" : "Junior";

    return {
      is_fallback: true,
      success_probability: score,
      status_label: score >= 85 ? "Optimal Success Potential" : score >= 65 ? "High Success Potential" : "Moderate Success Potential",
      outlook_heading: `${payload.name || "Projet"} — Analyse hors-ligne`,
      outlook_description: `Mode aperçu hors-ligne pour ${payload.main_category} (${payload.country}, coût total ${totalLocal} ${curr} vs budget ${payload.goal} ${curr}, écart ${overrunPct}%).`,
      cost_analysis: {
        currency: curr,
        has_breakdown: hasBreakdown,
        budget_goal_local: payload.goal,
        budget_goal_usd: Math.round(payload.goal * rate),
        labor_local: laborLocal,
        material_local: materialLocal,
        equipment_local: equipmentLocal,
        labor_hours: hours,
        duration_days: days,
        total_entered_cost_local: totalLocal,
        total_entered_cost_usd: Math.round(totalLocal * rate),
        predicted_actual_cost_local: predictedLocal,
        overrun_pct: overrunPct,
        predicted_delay_days: overrunPct > 10 ? 9.5 : 3.5,
        cost_shares_pct: { labor_pct: laborPct, material_pct: materialPct, equipment_pct: equipmentPct }
      },
      bmc: {
        project_title: payload.name || "Projet KICKSPARK",
        sector: payload.main_category,
        country: payload.country,
        currency: curr,
        blocks: [
          { key: "key_partners", title: "1. Partenaires Clés", items: [`Fournisseurs ${payload.main_category}`, `Partenaires locaux (${payload.country})`, "Prestataires logistiques"] },
          { key: "key_activities", title: "2. Activités Clés", items: [`Gestion ${payload.methodology}`, "Suivi qualité & coûts", `Livraison sur ${days} jours`] },
          { key: "key_resources", title: "3. Ressources Clés", items: [`Équipe : ${payload.team_size} pers. (${expLabel})`, `Ressources : ${payload.resources} | RH : ${payload.human}`, `Charge : ${hours} h`] },
          { key: "value_propositions", title: "4. Proposition de Valeur", items: [payload.description || `Solution ${payload.main_category} performante et maîtrisée.`, `Implantation : ${payload.location || payload.country}`] },
          { key: "customer_relationships", title: "5. Relations Clients", items: ["Onboarding personnalisé", "Support dédié", "Suivi qualité"] },
          { key: "channels", title: "6. Canaux de Distribution", items: [`Site / Lieu : ${payload.location || payload.country}`, "Plateforme digitale", "Réseau B2B"] },
          { key: "customer_segments", title: "7. Segments de Clients", items: [`Marché ${payload.main_category} (${payload.country})`, "Entreprises & particuliers"] },
          { key: "cost_structure", title: "8. Structure de Coûts (Exacte)", items: [`Main d'œuvre : ${laborLocal} ${curr} (${laborPct}%)`, `Matériaux : ${materialLocal} ${curr} (${materialPct}%)`, `Équipements : ${equipmentLocal} ${curr} (${equipmentPct}%)`, `Coût Total : ${totalLocal} ${curr} | Prédit : ${predictedLocal} ${curr}`] },
          { key: "revenue_streams", title: "9. Flux de Revenus & Objectif", items: ["Ventes directes / Contrats", "Revenus récurrents", `Budget cible : ${payload.goal} ${curr}`, `Seuil rentabilité (+25%) : ${Math.round(Math.max(payload.goal, predictedLocal) * 1.25)} ${curr}`] }
        ]
      },
      improvement_analysis: {
        current_score: score,
        projected_score: Math.min(99, score + 10),
        potential_gain: Math.min(99 - score, 10),
        burn_rate_daily_local: Math.round(predictedLocal / Math.max(1, days)),
        hourly_labor_cost_local: Number((laborLocal / Math.max(1, hours)).toFixed(1)),
        recommended_buffer_pct: overrunPct > 5 ? 15 : 10,
        recommended_contingency_local: Math.round(payload.goal * (overrunPct > 5 ? 0.15 : 0.10)),
        recommendations: [
          { axis: "Optimisation Budgétaire", priority: overrunPct > 0 ? "Priorité Haute" : "Maintien", diagnosis: `Écart estimé de ${overrunPct}%.`, action: "Prévoir une réserve de sécurité de 10-15% et verrouiller les devis." },
          { axis: "Productivité & Ressources", priority: "Priorité Moyenne", diagnosis: `Ressources ${payload.resources}, efficacité ${payload.efficiency}.`, action: `Structurer les livrables en cycles ${payload.methodology} hebdomadaires.` },
          { axis: "Gouvernance Équipe", priority: "Optimisation", diagnosis: `${payload.team_size} membres (${expLabel}).`, action: `Contrôler l'avancement des ${hours} heures prévues chaque semaine.` },
          { axis: "Calendrier & Lancement", priority: "Recommandé", diagnosis: `Horizon ${days} jours.`, action: "Cibler un lancement Q2/Q3 avec phase pilote préalable." }
        ]
      },
      key_variable_impacts: [
        { label: "Team & Experience", delta_pct: payload.experience === "quarter" ? 12 : -7, bar_pct: 64, direction: payload.experience === "quarter" ? "positive" : "negative", color: "#79e2b3" },
        { label: "Efficiency & Resources", delta_pct: payload.resources === "Low" ? -9 : 10, bar_pct: 55, direction: payload.resources === "Low" ? "negative" : "positive", color: "#f7ca44" },
        { label: "Budget & Cost Control", delta_pct: overrunPct > 10 ? -8 : 6, bar_pct: 42, direction: overrunPct > 10 ? "negative" : "positive", color: "#f55b38" },
        { label: "Schedule & Complexity", delta_pct: payload.category === "Very High" ? -8 : 3, bar_pct: 34, direction: payload.category === "Very High" ? "negative" : "positive", color: "#7526e3" }
      ],
      strengths: [
        { title: "Équipe Expérimentée", text: `Équipe de ${payload.team_size} membres (${expLabel}).`, theme: "mint" },
        { title: `Secteur ${payload.main_category}`, text: `Méthodologie ${payload.methodology} sur complexité ${payload.category}.`, theme: "purple" },
        { title: `Pays ${payload.country}`, text: `Ressources ${payload.resources} et efficacité ${payload.efficiency}.`, theme: "peach" },
        { title: "Suivi Budgétaire", text: `Coût total ${totalLocal} ${curr} / budget ${payload.goal} ${curr}.`, theme: "yellow" }
      ],
      model_metrics: { accuracy: 83, precision: 86, recall: 92, f1_score: 89, model_name: "Gradient Boosting" },
      risk_factors: [
        { label: "Contraintes Budgétaires", pct: overrunPct > 5 ? 24 : 14, color: "bar-coral", height_px: 88 },
        { label: "Délais & Complexité", pct: 16, color: "bar-purple", height_px: 64 },
        { label: "Ressources & Exécution", pct: 11, color: "bar-yellow", height_px: 46 }
      ],
      optimization_suggestions: [
        { id: "budget", text: "Sécuriser une marge budgétaire (+15%) et figer les devis", boost: 5, impact_level: "High Impact", badge_class: "badge-high", theme: "peach" },
        { id: "resources", text: "Renforcer la disponibilité des ressources clés", boost: 3, impact_level: "Medium Impact", badge_class: "badge-medium", theme: "purple" },
        { id: "duration", text: "Calibrer la durée du lancement sur 30 jours (Q2/Q3)", boost: 2, impact_level: "Low Impact", badge_class: "badge-low", theme: "mint" }
      ]
    };
  }

  /* ---------------- Submit to Flask ML API ---------------- */
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (formStatusMsg) {
      formStatusMsg.hidden = true;
      formStatusMsg.textContent = "";
    }

    const parsedGoal = Number(goalInput?.value.replace(/\s+/g, "")) || 25000;
    const payload = {
      ...formState,
      name: document.getElementById("projectNameInput")?.value.trim() || "Projet KICKSPARK",
      description: document.getElementById("projectDescriptionInput")?.value.trim() || "",
      location: document.getElementById("locationInput")?.value.trim() || "",
      team_size: Number(document.getElementById("teamSizeInput")?.value) || 10,
      goal: parsedGoal,
      labor_cost: Number(document.getElementById("laborCostInput")?.value) || 0,
      material_cost: Number(document.getElementById("materialCostInput")?.value) || 0,
      equipment_cost: Number(document.getElementById("equipmentCostInput")?.value) || 0,
      labor_hours: Number(document.getElementById("laborHoursInput")?.value) || 0,
      launched: launchedDateInput?.value || "",
      deadline: deadlineDateInput?.value || "",
      duration_days: Number(durationSlider?.value) || 30
    };

    const originalLabel = launchBtnLabel ? launchBtnLabel.textContent : "Lancer l’analyse parfaite";
    if (launchBtn) {
      launchBtn.disabled = true;
      launchBtn.style.opacity = "0.85";
    }
    if (launchBtnLabel) launchBtnLabel.textContent = "Analyse ML en cours...";

    try {
      const response = await fetch(getApiEndpoint(), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }

      const result = await response.json();
      sessionStorage.setItem("kickspark_input", JSON.stringify(payload));
      sessionStorage.setItem("kickspark_result", JSON.stringify(result));
      window.location.href = "index3.html";
    } catch (err) {
      console.warn("API Flask indisponible, bascule vers le mode dégradé :", err);
      const fallbackResult = buildOfflineFallback(payload);
      sessionStorage.setItem("kickspark_input", JSON.stringify(payload));
      sessionStorage.setItem("kickspark_result", JSON.stringify(fallbackResult));
      window.location.href = "index3.html";
    } finally {
      if (launchBtn) {
        launchBtn.disabled = false;
        launchBtn.style.opacity = "1";
      }
      if (launchBtnLabel) launchBtnLabel.textContent = originalLabel;
    }
  });
});
