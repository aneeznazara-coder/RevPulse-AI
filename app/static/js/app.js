/* RevPulse AI — Interactive Dashboard Client (Zero external chart deps) */
(() => {
  "use strict";

  const state = {
    overview: null,
    mlLab: null,
    dealsLoaded: false,
    mlLoaded: false,
    askLoaded: false,
    lastAskResult: null,
    simTimer: null,
  };

  // ---------- Formatters ----------
  const fmtMoney = (v) => {
    const n = Number(v || 0);
    const abs = Math.abs(n);
    const sign = n < 0 ? "-" : "";
    if (abs >= 1_000_000) return `${sign}$${(abs / 1_000_000).toFixed(2)}M`;
    if (abs >= 1_000) return `${sign}$${Math.round(abs / 1_000)}K`;
    return `${sign}$${Math.round(abs)}`;
  };
  const fmtMoneyFull = (v) =>
    new Intl.NumberFormat("en-US", {
      style: "currency",
      currency: "USD",
      maximumFractionDigits: 0,
    }).format(Number(v || 0));

  const fmtPct = (v, digits = 1) => `${Number(v || 0).toFixed(digits)}%`;
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const shortMonth = (ym) => {
    const [y, m] = String(ym).split("-");
    const names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    return `${names[Number(m) - 1] || m} '${String(y).slice(2)}`;
  };

  function showToast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.remove("show"), 2100);
  }

  async function apiGet(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    return data;
  }

  // ---------- Navigation ----------
  const VIEW_TITLES = {
    overview: "Revenue Overview & Forecast",
    deals: "Deal-Risk Radar",
    ask: "Ask CRM — Read-Only Text-to-SQL",
    simulator: "What-If Forecast Simulator",
    mllab: "ML Lab & Model Evaluation",
  };

  function switchView(view) {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    document.querySelectorAll(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${view}`));
    document.getElementById("page-title").textContent = VIEW_TITLES[view] || "RevPulse AI";
    document.getElementById("sidebar").classList.remove("open");

    if (view === "deals" && !state.dealsLoaded) loadDeals();
    if (view === "ask" && !state.askLoaded) initAskView();
    if (view === "simulator") runSimulation();
    if (view === "mllab" && !state.mlLoaded) loadMLLab();
  }

  // ---------- Overview & Forecast Chart ----------
  async function loadOverview() {
    const data = await apiGet("/api/overview");
    state.overview = data;
    const k = data.kpis;
    const mh = data.model_highlights;

    // Sidebar & topbar chips
    document.getElementById("sidebar-date").textContent = data.as_of_date;
    document.getElementById("sidebar-quarter").textContent = data.quarter_label;
    document.getElementById("sidebar-deals").textContent = k.total_deals_dataset.toLocaleString();
    document.getElementById("sidebar-risk-count").textContent = k.high_risk_count;
    document.getElementById("sidebar-anomalies").textContent = k.anomaly_count;
    document.getElementById("chip-rmse").textContent = fmtMoney(mh.forecast_rmse);
    document.getElementById("chip-auc").textContent = mh.risk_roc_auc.toFixed(3);

    // KPI Cards
    document.getElementById("kpi-q4-forecast").textContent = fmtMoney(k.q4_ai_forecast);
    const gapCls = k.q4_gap >= 0 ? "delta-pos" : "delta-neg";
    const gapSign = k.q4_gap >= 0 ? "+" : "";
    document.getElementById("kpi-q4-sub").innerHTML =
      `<span class="${gapCls}">${fmtPct(k.q4_attainment_pct)} of quota</span> <span>${gapSign}${fmtMoney(k.q4_gap)} gap</span>`;

    document.getElementById("kpi-q4-quota-label").textContent = `Quota ${fmtMoney(k.q4_quota)}`;
    document.getElementById("kpi-q4-booked").textContent = fmtMoney(k.q4_booked_mtd);
    const yoyCls = k.yoy_growth_pct >= 0 ? "delta-pos" : "delta-neg";
    document.getElementById("kpi-q4-booked-sub").innerHTML =
      `<span class="${yoyCls}">${k.yoy_growth_pct >= 0 ? "+" : ""}${fmtPct(k.yoy_growth_pct)} YoY</span> <span>proj. vs Q4 2025</span>`;

    document.getElementById("kpi-open-count").textContent = `${k.open_deals} deals`;
    document.getElementById("kpi-pipeline").textContent = fmtMoney(k.total_pipeline);
    document.getElementById("kpi-pipeline-sub").innerHTML =
      `AI-weighted: <strong>${fmtMoney(k.weighted_pipeline)}</strong> (${fmtPct(k.avg_win_prob_pct)} avg win)`;

    document.getElementById("kpi-risk-badge").textContent = `${k.high_risk_count} flagged`;
    document.getElementById("kpi-high-risk").textContent = fmtMoney(k.high_risk_revenue);
    document.getElementById("kpi-high-risk-sub").innerHTML =
      `<span class="delta-warn">${k.anomaly_count} anomalies</span> detected by IsolationForest`;

    // Model strip under chart
    const rmseImprove = (((mh.baseline_rmse - mh.forecast_rmse) / Math.max(mh.baseline_rmse, 1)) * 100).toFixed(1);
    document.getElementById("overview-model-strip").innerHTML = `
      <span>Forecast: <strong>${esc(mh.forecast_model)}</strong></span>
      <span>Holdout RMSE: <strong>${fmtMoneyFull(mh.forecast_rmse)}</strong> (${rmseImprove}% lower vs baseline)</span>
      <span>R²: <strong>${mh.forecast_r2.toFixed(3)}</strong></span>
      <span>Risk Model: <strong>${esc(mh.risk_model)}</strong> (AUC <strong>${mh.risk_roc_auc.toFixed(3)}</strong> · 5-fold CV <strong>${mh.risk_cv_auc.toFixed(3)}</strong>)</span>
    `;

    renderForecastChart();
    renderStageFunnel(data.stage_funnel);
    renderOverviewRiskTable(data.top_risk_alerts);
    renderSegmentTable(data.segment_breakdown);
    renderRegionChart(data.region_performance);
  }

  function renderForecastChart() {
    if (!state.overview) return;
    const timeline = state.overview.timeline;
    const showCI = document.getElementById("toggle-ci").checked;
    const showQuota = document.getElementById("toggle-quota").checked;
    const showNaive = document.getElementById("toggle-naive").checked;

    const wrap = document.getElementById("forecast-chart-wrap");
    const tooltip = document.getElementById("forecast-tooltip");
    const existingSvg = wrap.querySelector("svg");
    if (existingSvg) existingSvg.remove();

    const W = 980;
    const H = 310;
    const pad = { top: 20, right: 24, bottom: 38, left: 68 };
    const cw = W - pad.left - pad.right;
    const ch = H - pad.top - pad.bottom;

    const vals = [];
    timeline.forEach((d) => {
      if (d.actual_revenue != null) vals.push(d.actual_revenue);
      if (d.forecast_ensemble != null) vals.push(d.forecast_ensemble);
      if (showQuota && d.quota_target != null) vals.push(d.quota_target);
      if (showNaive && d.forecast_naive != null) vals.push(d.forecast_naive);
      if (showCI && d.ci_95_high != null) vals.push(d.ci_95_high);
    });
    const yMin = 0;
    const yMax = Math.max(...vals, 1000) * 1.1;

    const xOf = (i) => pad.left + (i / Math.max(1, timeline.length - 1)) * cw;
    const yOf = (v) => pad.top + ch - ((v - yMin) / (yMax - yMin)) * ch;

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const el = (tag, attrs = {}, parent = svg) => {
      const node = document.createElementNS(svgNS, tag);
      Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
      parent.appendChild(node);
      return node;
    };

    // Gridlines + Y labels
    const ticks = 5;
    for (let t = 0; t <= ticks; t++) {
      const v = (yMax / ticks) * t;
      const y = yOf(v);
      el("line", { x1: pad.left, x2: W - pad.right, y1: y, y2: y, stroke: "#e2e8f0", "stroke-width": 1 });
      const lbl = el("text", { x: pad.left - 10, y: y + 4, "text-anchor": "end", fill: "#64748b", "font-size": 11, "font-family": "JetBrains Mono, monospace" });
      lbl.textContent = fmtMoney(v);
    }

    // Forecast start divider (Dec 2026)
    const fcStartIdx = timeline.findIndex((d) => d.is_partial_month || d.is_future);
    if (fcStartIdx >= 0) {
      const dx = xOf(fcStartIdx);
      el("rect", { x: dx, y: pad.top, width: W - pad.right - dx, height: ch, fill: "rgba(29,78,216,0.03)" });
      el("line", { x1: dx, x2: dx, y1: pad.top, y2: pad.top + ch, stroke: "#94a3b8", "stroke-width": 1, "stroke-dasharray": "4 4" });
      const tag = el("text", { x: dx + 6, y: pad.top + 13, fill: "#475569", "font-size": 10.5, "font-weight": 600 });
      tag.textContent = "Forecast Horizon";
    }

    // 95% and 80% CI bands
    if (showCI) {
      const ciPts = timeline.map((d, i) => ({ d, i })).filter((x) => x.d.ci_95_low != null);
      if (ciPts.length >= 2) {
        const path95 =
          ciPts.map((p, k) => `${k === 0 ? "M" : "L"}${xOf(p.i).toFixed(1)},${yOf(p.d.ci_95_high).toFixed(1)}`).join(" ") +
          " " +
          ciPts.slice().reverse().map((p) => `L${xOf(p.i).toFixed(1)},${yOf(p.d.ci_95_low).toFixed(1)}`).join(" ") + " Z";
        el("path", { d: path95, fill: "rgba(29, 78, 216, 0.09)" });

        const path80 =
          ciPts.map((p, k) => `${k === 0 ? "M" : "L"}${xOf(p.i).toFixed(1)},${yOf(p.d.ci_80_high).toFixed(1)}`).join(" ") +
          " " +
          ciPts.slice().reverse().map((p) => `L${xOf(p.i).toFixed(1)},${yOf(p.d.ci_80_low).toFixed(1)}`).join(" ") + " Z";
        el("path", { d: path80, fill: "rgba(29, 78, 216, 0.16)" });
      }
    }

    // Quota line
    if (showQuota) {
      const qp = timeline.map((d, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(d.quota_target).toFixed(1)}`).join(" ");
      el("path", { d: qp, fill: "none", stroke: "#059669", "stroke-width": 1.8, "stroke-dasharray": "5 4" });
    }

    // Naive baseline line
    if (showNaive) {
      const np = timeline.map((d, i) => ({ d, i })).filter((x) => x.d.forecast_naive != null);
      if (np.length >= 2) {
        const dStr = np.map((p, k) => `${k === 0 ? "M" : "L"}${xOf(p.i).toFixed(1)},${yOf(p.d.forecast_naive).toFixed(1)}`).join(" ");
        el("path", { d: dStr, fill: "none", stroke: "#94a3b8", "stroke-width": 1.7, "stroke-dasharray": "3 3" });
      }
    }

    // Actual revenue solid line (completed months)
    const actPts = timeline.map((d, i) => ({ d, i })).filter((x) => x.d.actual_revenue != null && !x.d.is_partial_month);
    if (actPts.length >= 2) {
      const aPath = actPts.map((p, k) => `${k === 0 ? "M" : "L"}${xOf(p.i).toFixed(1)},${yOf(p.d.actual_revenue).toFixed(1)}`).join(" ");
      el("path", { d: aPath, fill: "none", stroke: "#0f172a", "stroke-width": 2.4, "stroke-linejoin": "round", "stroke-linecap": "round" });
    }

    // AI Ensemble line (connect last completed month into forecast seamlessly)
    const lastActual = actPts[actPts.length - 1];
    const futPts = timeline.map((d, i) => ({ d, i })).filter((x) => (x.d.is_partial_month || x.d.is_future) && x.d.forecast_ensemble != null);
    if (lastActual && futPts.length) {
      const fLine = [
        `M${xOf(lastActual.i).toFixed(1)},${yOf(lastActual.d.actual_revenue).toFixed(1)}`,
        ...futPts.map((p) => `L${xOf(p.i).toFixed(1)},${yOf(p.d.forecast_ensemble).toFixed(1)}`),
      ].join(" ");
      el("path", { d: fLine, fill: "none", stroke: "#1d4ed8", "stroke-width": 2.5, "stroke-dasharray": "6 3", "stroke-linejoin": "round" });
    }

    // Backtest holdout dots
    timeline.forEach((d, i) => {
      if (d.is_holdout && d.forecast_ensemble != null) {
        el("circle", { cx: xOf(i), cy: yOf(d.forecast_ensemble), r: 3.4, fill: "#ffffff", stroke: "#1d4ed8", "stroke-width": 1.8 });
      }
      if (d.actual_revenue != null && !d.is_partial_month) {
        el("circle", { cx: xOf(i), cy: yOf(d.actual_revenue), r: 2.8, fill: "#0f172a" });
      }
      if ((d.is_partial_month || d.is_future) && d.forecast_ensemble != null) {
        el("circle", { cx: xOf(i), cy: yOf(d.forecast_ensemble), r: 3.6, fill: "#1d4ed8" });
      }
    });

    // X-axis labels (every 3rd month + last)
    timeline.forEach((d, i) => {
      if (i % 3 === 0 || i === timeline.length - 1) {
        const lbl = el("text", { x: xOf(i), y: H - 14, "text-anchor": "middle", fill: "#64748b", "font-size": 10.5 });
        lbl.textContent = shortMonth(d.month);
      }
    });

    // Interactive hover vertical cursor & hit zones
    const cursorLine = el("line", { x1: 0, x2: 0, y1: pad.top, y2: pad.top + ch, stroke: "#cbd5e1", "stroke-width": 1.2, opacity: 0 });
    const colW = cw / Math.max(1, timeline.length - 1);
    timeline.forEach((d, i) => {
      const cx = xOf(i);
      const hit = el("rect", { x: cx - colW / 2, y: pad.top, width: colW, height: ch, fill: "transparent", style: "cursor:crosshair" });
      hit.addEventListener("mouseenter", () => {
        cursorLine.setAttribute("x1", cx);
        cursorLine.setAttribute("x2", cx);
        cursorLine.setAttribute("opacity", "1");
        const lines = [`<strong>${shortMonth(d.month)} (${d.quarter})</strong>`];
        if (d.actual_revenue != null) lines.push(`Actual${d.is_partial_month ? " MTD" : ""}: ${fmtMoneyFull(d.actual_revenue)}`);
        if (d.forecast_ensemble != null) lines.push(`AI Forecast: ${fmtMoneyFull(d.forecast_ensemble)}`);
        if (showQuota && d.quota_target != null) lines.push(`Quota: ${fmtMoneyFull(d.quota_target)}`);
        if (showCI && d.ci_80_low != null) lines.push(`80% CI: ${fmtMoney(d.ci_80_low)} – ${fmtMoney(d.ci_80_high)}`);
        tooltip.innerHTML = lines.join("<br>");
        tooltip.classList.add("visible");
        const wrapRect = wrap.getBoundingClientRect();
        const px = (cx / W) * wrapRect.width;
        const left = px > wrapRect.width * 0.66 ? px - 190 : px + 14;
        tooltip.style.left = `${Math.max(8, left)}px`;
        tooltip.style.top = `24px`;
      });
      hit.addEventListener("mouseleave", () => {
        cursorLine.setAttribute("opacity", "0");
        tooltip.classList.remove("visible");
      });
    });

    wrap.insertBefore(svg, tooltip);
  }

  function renderStageFunnel(stages) {
    const container = document.getElementById("stage-funnel");
    const maxAmt = Math.max(...stages.map((s) => s.total_amount), 1);
    container.innerHTML = stages
      .map((s) => {
        const wTotal = (s.total_amount / maxAmt) * 100;
        const wWeight = (s.weighted_amount / maxAmt) * 100;
        return `
          <div class="funnel-row">
            <div class="funnel-head">
              <span class="funnel-stage">${esc(s.stage)} <span class="sub-cell">(${s.deal_count} deals · avg ${s.avg_days}d)</span></span>
              <span class="funnel-stats mono"><strong>${fmtMoney(s.total_amount)}</strong> · wtd ${fmtMoney(s.weighted_amount)}</span>
            </div>
            <div class="funnel-track">
              <div class="funnel-fill" style="width:${wTotal.toFixed(1)}%; opacity:0.28"></div>
              <div class="funnel-fill-sub" style="width:${wWeight.toFixed(1)}%"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderOverviewRiskTable(rows) {
    const tbody = document.getElementById("overview-risk-tbody");
    tbody.innerHTML = rows
      .map(
        (d) => `
      <tr class="clickable" data-deal-id="${esc(d.deal_id)}">
        <td style="padding:10px 8px;">
          <div class="account-cell">${esc(d.account_name)} ${d.is_anomaly ? '<span class="badge badge-anomaly" style="margin-left:3px; padding:1px 6px; font-size:10px;">Outlier</span>' : ""}</div>
          <div class="sub-cell">${esc(d.stage)} · ${esc(d.segment)} · ${esc(d.rep_name)}</div>
        </td>
        <td class="num mono nowrap" style="padding:10px 8px;">${fmtMoney(d.amount)}</td>
        <td class="num mono nowrap" style="padding:10px 8px;">${fmtPct(d.ai_win_probability * 100, 0)}</td>
        <td style="font-size:11.5px; padding:10px 8px; max-width:165px; white-space:normal;">${esc(d.top_risk_factor)}</td>
        <td class="num" style="padding:10px 8px;"><span class="badge badge-high mono">${d.risk_score}</span></td>
      </tr>`
      )
      .join("");
    bindDealRowClicks(tbody);
  }

  function renderSegmentTable(rows) {
    const tbody = document.getElementById("segment-tbody");
    tbody.innerHTML = rows
      .map(
        (s) => `
      <tr>
        <td class="account-cell">${esc(s.segment)}</td>
        <td class="num mono">${s.deal_count}</td>
        <td class="num mono">${fmtMoney(s.total_amount)}</td>
        <td class="num mono" style="color:var(--positive)">${fmtMoney(s.weighted_amount)}</td>
        <td class="num mono" style="color:var(--danger)">${fmtMoney(s.high_risk_amount)}</td>
      </tr>`
      )
      .join("");
  }

  function renderRegionChart(rows) {
    renderBarChartSVG("region-chart-wrap", rows, {
      x: "region",
      y: "win_rate_pct",
      label: "Win Rate (%)",
      format: "percent",
      color: "#1d4ed8",
      height: 205,
    });
  }

  // ---------- Generic Clean SVG Bar / Line Chart ----------
  function renderBarChartSVG(containerId, rows, spec) {
    const wrap = document.getElementById(containerId);
    wrap.innerHTML = "";
    if (!rows || !rows.length) {
      wrap.innerHTML = '<div class="empty-state">No numeric data to chart.</div>';
      return;
    }
    const W = 680;
    const H = spec.height || 230;
    const pad = { top: 22, right: 20, bottom: 48, left: 62 };
    const cw = W - pad.left - pad.right;
    const ch = H - pad.top - pad.bottom;

    const fmtVal = (v) => {
      if (spec.format === "currency") return fmtMoney(v);
      if (spec.format === "percent") return `${Number(v).toFixed(1)}%`;
      return Number(v).toFixed(Number(v) % 1 === 0 ? 0 : 1);
    };

    const y2Key = spec.y2 && rows[0][spec.y2] !== undefined ? spec.y2 : null;
    const allVals = rows.flatMap((r) => [Number(r[spec.y] || 0), y2Key ? Number(r[y2Key] || 0) : 0]);
    const yMax = Math.max(...allVals, 1) * 1.16;
    const yOf = (v) => pad.top + ch - (Math.max(0, v) / yMax) * ch;

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const el = (tag, attrs = {}) => {
      const node = document.createElementNS(svgNS, tag);
      Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
      svg.appendChild(node);
      return node;
    };

    for (let t = 0; t <= 4; t++) {
      const v = (yMax / 4) * t;
      const y = yOf(v);
      el("line", { x1: pad.left, x2: W - pad.right, y1: y, y2: y, stroke: "#e2e8f0", "stroke-width": 1 });
      const lbl = el("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", fill: "#64748b", "font-size": 10.5, "font-family": "JetBrains Mono, monospace" });
      lbl.textContent = fmtVal(v);
    }

    if (spec.type === "line") {
      const xOf = (i) => pad.left + (i / Math.max(1, rows.length - 1)) * cw;
      const d1 = rows.map((r, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(Number(r[spec.y] || 0)).toFixed(1)}`).join(" ");
      el("path", { d: d1, fill: "none", stroke: spec.color || "#1d4ed8", "stroke-width": 2.4 });
      if (y2Key) {
        const d2 = rows.map((r, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(Number(r[y2Key] || 0)).toFixed(1)}`).join(" ");
        el("path", { d: d2, fill: "none", stroke: "#059669", "stroke-width": 2, "stroke-dasharray": "5 4" });
      }
      rows.forEach((r, i) => {
        el("circle", { cx: xOf(i), cy: yOf(Number(r[spec.y] || 0)), r: 3.3, fill: spec.color || "#1d4ed8" });
        if (rows.length <= 12 || i % 2 === 0) {
          const lx = el("text", { x: xOf(i), y: H - 20, "text-anchor": "middle", fill: "#64748b", "font-size": 10 });
          lx.textContent = String(r[spec.x]).slice(0, 10);
        }
      });
    } else {
      const showRows = rows.slice(0, 12);
      const slot = cw / Math.max(1, showRows.length);
      const barW = y2Key ? Math.min(34, slot * 0.28) : Math.min(44, slot * 0.56);
      const barGap = y2Key ? 10 : 0;
      showRows.forEach((r, i) => {
        const cx = pad.left + slot * i + slot / 2;
        const v1 = Number(r[spec.y] || 0);
        const y1 = yOf(v1);
        const x1 = y2Key ? cx - barW - barGap / 2 : cx - barW / 2;
        el("rect", { x: x1, y: y1, width: barW, height: Math.max(2, pad.top + ch - y1), rx: 4, fill: spec.color || "#1d4ed8" });

        const valLbl = el("text", { x: x1 + barW / 2, y: y1 - 6, "text-anchor": "middle", fill: "#334155", "font-size": 9.5, "font-family": "JetBrains Mono, monospace" });
        valLbl.textContent = fmtVal(v1);

        if (y2Key) {
          const v2 = Number(r[y2Key] || 0);
          const y2 = yOf(v2);
          const x2 = cx + barGap / 2;
          el("rect", { x: x2, y: y2, width: barW, height: Math.max(2, pad.top + ch - y2), rx: 4, fill: "#059669" });
          const valLbl2 = el("text", { x: x2 + barW / 2, y: y2 - 6, "text-anchor": "middle", fill: "#047857", "font-size": 9.5, "font-weight": 600, "font-family": "JetBrains Mono, monospace" });
          valLbl2.textContent = fmtVal(v2);
        }

        const rawLabel = String(r[spec.x] ?? "");
        const shortLbl = rawLabel.length > 13 ? rawLabel.slice(0, 12) + "…" : rawLabel;
        const lx = el("text", { x: cx, y: H - 22, "text-anchor": "middle", fill: "#64748b", "font-size": 10 });
        lx.textContent = shortLbl;
      });
    }

    wrap.appendChild(svg);
  }

  // ---------- Deal-Risk Radar ----------
  async function loadDeals() {
    const params = new URLSearchParams({
      segment: document.getElementById("filter-segment").value,
      region: document.getElementById("filter-region").value,
      stage: document.getElementById("filter-stage").value,
      risk_tier: document.getElementById("filter-tier").value,
      sort_by: document.getElementById("filter-sort").value,
      anomaly_only: document.getElementById("filter-anomaly").checked ? "true" : "false",
      search: document.getElementById("deal-search").value.trim(),
    });
    const data = await apiGet(`/api/deals?${params.toString()}`);
    state.dealsLoaded = true;
    const s = data.summary;
    document.getElementById("deals-summary-chip").innerHTML =
      `<strong>${s.count}</strong> deals · ${fmtMoney(s.total_amount)} pipe · <strong style="color:var(--danger)">${fmtMoney(s.high_risk_amount)}</strong> high-risk`;

    const tbody = document.getElementById("deals-tbody");
    if (!data.deals.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-state">No deals match your current filters.</td></tr>';
      return;
    }

    tbody.innerHTML = data.deals
      .map((d) => {
        const badgeCls = d.risk_tier === "High" ? "badge-high" : d.risk_tier === "Medium" ? "badge-medium" : "badge-low";
        const barColor = d.risk_tier === "High" ? "#dc2626" : d.risk_tier === "Medium" ? "#d97706" : "#059669";
        const pct = Math.round(d.ai_win_probability * 100);
        return `
        <tr class="clickable" data-deal-id="${esc(d.deal_id)}">
          <td>
            <div class="account-cell">${esc(d.account_name)} ${d.is_anomaly ? '<span class="badge badge-anomaly" style="margin-left:4px">Anomaly</span>' : ""}</div>
            <div class="sub-cell">${esc(d.deal_id)} · ${esc(d.rep_name)} · ${esc(d.region)}</div>
          </td>
          <td>
            <div>${esc(d.stage)}</div>
            <div class="sub-cell">${esc(d.segment)} · ${esc(d.product_line)}</div>
          </td>
          <td class="num mono"><strong>${fmtMoney(d.amount)}</strong><div class="sub-cell">-${d.discount_pct}% disc</div></td>
          <td class="num mono nowrap">${esc(d.close_date)}<div class="sub-cell">${esc(d.close_quarter)}</div></td>
          <td class="num mono nowrap">${Math.round(d.days_in_stage)}d <span class="sub-cell">/ ${d.days_since_last_activity}d</span></td>
          <td class="num">
            <div class="prob-bar-wrap">
              <div class="prob-track"><div class="prob-fill" style="width:${pct}%; background:${barColor}"></div></div>
              <span class="mono" style="min-width:34px">${pct}%</span>
            </div>
          </td>
          <td class="num"><span class="badge ${badgeCls} mono">${d.risk_tier} · ${d.risk_score}</span></td>
        </tr>`;
      })
      .join("");
    bindDealRowClicks(tbody);
  }

  function bindDealRowClicks(container) {
    container.querySelectorAll("tr[data-deal-id]").forEach((tr) => {
      tr.addEventListener("click", () => openDealDrawer(tr.dataset.dealId));
    });
  }

  // ---------- Deal Inspection Slide-Out Drawer ----------
  async function openDealDrawer(dealId) {
    const backdrop = document.getElementById("drawer-backdrop");
    const drawer = document.getElementById("deal-drawer");
    backdrop.classList.add("open");
    drawer.classList.add("open");
    document.getElementById("drawer-body").innerHTML = '<div class="empty-state">Loading deal intelligence…</div>';

    const { deal, risk_factors, activities } = await apiGet(`/api/deals/${encodeURIComponent(dealId)}`);
    const tierCls = deal.risk_tier === "High" ? "badge-high" : deal.risk_tier === "Medium" ? "badge-medium" : "badge-low";

    document.getElementById("drawer-deal-id").textContent = deal.deal_id;
    const rb = document.getElementById("drawer-risk-badge");
    rb.className = `badge ${tierCls} mono`;
    rb.textContent = `${deal.risk_tier} Risk · ${deal.risk_score}/100`;
    document.getElementById("drawer-anom-badge").style.display = deal.is_anomaly ? "inline-flex" : "none";
    document.getElementById("drawer-title").textContent = deal.account_name;
    document.getElementById("drawer-subtitle").textContent =
      `${deal.segment} · ${deal.region} · ${deal.stage} · Owner: ${deal.rep_name}`;

    const maxImpact = Math.max(...risk_factors.map((f) => Math.abs(f.impact_pts)), 10);
    const factorsHtml = risk_factors.length
      ? risk_factors
          .map((f) => {
            const w = Math.min(100, (Math.abs(f.impact_pts) / maxImpact) * 100);
            const sign = f.impact_pts > 0 ? "+" : "";
            return `
            <div class="factor-row">
              <div class="factor-top">
                <span class="factor-name">${esc(f.label)}</span>
                <span class="factor-pts ${f.direction}">${sign}${f.impact_pts} pts</span>
              </div>
              <div class="factor-track"><div class="factor-fill ${f.direction}" style="width:${w.toFixed(0)}%"></div></div>
              <div class="factor-detail">${esc(f.detail)}</div>
            </div>`;
          })
          .join("")
      : '<div class="sub-cell">Balanced risk profile — no dominant outlier factors.</div>';

    const actsHtml = activities
      .map(
        (a) => `
      <div class="activity-item">
        <div class="activity-top">
          <strong>${esc(a.activity_type)}</strong>
          <span class="mono" style="color:var(--ink-muted)">${esc(a.activity_date)} · sent ${Number(a.sentiment).toFixed(2)}</span>
        </div>
        <div class="activity-summary">${esc(a.summary)}</div>
      </div>`
      )
      .join("");

    document.getElementById("drawer-body").innerHTML = `
      <div class="drawer-metrics">
        <div class="drawer-stat"><span>Deal Value</span><strong>${fmtMoney(deal.amount)}</strong></div>
        <div class="drawer-stat"><span>AI Win Prob</span><strong>${fmtPct(deal.ai_win_probability * 100, 1)}</strong></div>
        <div class="drawer-stat"><span>Anomaly Score</span><strong>${Number(deal.anomaly_score).toFixed(0)}/100</strong></div>
      </div>

      ${deal.is_anomaly ? `<div class="anomaly-callout">IsolationForest Flag: ${esc(deal.anomaly_reason)}</div>` : ""}

      <div class="drawer-section">
        <h4>AI Risk Factor Attribution</h4>
        <div class="factor-list">${factorsHtml}</div>
      </div>

      <div class="drawer-section">
        <h4>Recommended Next Action</h4>
        <div class="action-box">${esc(deal.recommended_action)}</div>
      </div>

      <div class="drawer-section">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
          <h4 style="margin:0">Draft Follow-Up Email</h4>
          <button class="btn btn-sm" id="copy-email-btn">Copy Email</button>
        </div>
        <div class="email-box" id="drawer-email-text">${esc(deal.email_draft)}</div>
      </div>

      <div class="drawer-section">
        <h4>Recent CRM Activity Feed (${activities.length})</h4>
        <div>${actsHtml || '<div class="sub-cell">No logged activities.</div>'}</div>
      </div>
    `;

    document.getElementById("copy-email-btn").addEventListener("click", () => {
      navigator.clipboard?.writeText(deal.email_draft).then(() => showToast("Follow-up email copied"));
    });
  }

  function closeDrawer() {
    document.getElementById("drawer-backdrop").classList.remove("open");
    document.getElementById("deal-drawer").classList.remove("open");
  }

  // ---------- Ask CRM (Text-to-SQL) ----------
  async function initAskView() {
    state.askLoaded = true;
    const { suggestions } = await apiGet("/api/ask/suggestions");
    const chips = document.getElementById("ask-chips");
    chips.innerHTML =
      suggestions
        .map((s) => `<button type="button" class="prompt-chip" data-q="${esc(s)}">${esc(s)}</button>`)
        .join("") +
      `<button type="button" class="prompt-chip danger-chip" data-q="DROP TABLE deals">Test SQL Guardrail: DROP TABLE</button>`;

    chips.querySelectorAll(".prompt-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("ask-input").value = btn.dataset.q;
        runAskQuery(btn.dataset.q);
      });
    });

    // Run flagship question immediately on first open
    runAskQuery(document.getElementById("ask-input").value);
  }

  async function runAskQuery(question) {
    const out = document.getElementById("ask-result-area");
    out.innerHTML = '<div class="empty-state">Running safe read-only SQL query…</div>';
    try {
      const res = await apiPost("/api/ask", { question });
      state.lastAskResult = res;

      const bannerCls = res.blocked ? "insight-banner blocked" : "insight-banner";
      const guardBadge = res.blocked
        ? '<span class="badge badge-high mono">SQL GUARDRAIL BLOCKED</span>'
        : `<span class="badge badge-low mono">${esc(res.safety_check)}</span>`;

      let html = `
        <div class="${bannerCls}">
          <span>${esc(res.explanation)}</span>
          ${guardBadge}
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; gap:10px; flex-wrap:wrap;">
          <span class="sub-cell">Engine: <strong>${esc(res.engine)}</strong></span>
          <div style="display:flex; gap:8px;">
            <button type="button" class="btn btn-sm" id="copy-sql-btn">Copy SQL</button>
            ${!res.blocked && res.rows.length ? '<button type="button" class="btn btn-sm" id="export-csv-btn">Export CSV</button>' : ""}
          </div>
        </div>
        <pre class="sql-box">${esc(res.sql)}</pre>
      `;

      if (!res.blocked && res.rows.length) {
        if (res.chart_spec) {
          html += `<div class="card mt-18" style="box-shadow:none; background:var(--surface-subtle);">
            <div class="chart-wrap" style="min-height:215px" id="ask-chart-wrap"></div>
          </div>`;
        }
        const ths = res.columns.map((c) => `<th>${esc(c.replace(/_/g, " "))}</th>`).join("");
        const trs = res.rows
          .map((row) => {
            const tds = res.columns
              .map((c) => {
                const v = row[c];
                if (typeof v === "number") {
                  const isMoney = /(amount|revenue|pipeline|forecast|quota|size)/i.test(c);
                  return `<td class="num mono">${isMoney ? fmtMoneyFull(v) : v}</td>`;
                }
                return `<td>${esc(v ?? "")}</td>`;
              })
              .join("");
            return `<tr>${tds}</tr>`;
          })
          .join("");
        html += `<div class="table-wrap mt-18"><table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`;
      }

      out.innerHTML = html;
      document.getElementById("copy-sql-btn")?.addEventListener("click", () => {
        navigator.clipboard?.writeText(res.sql).then(() => showToast("SQL copied to clipboard"));
      });
      document.getElementById("export-csv-btn")?.addEventListener("click", exportLastAskCSV);

      if (!res.blocked && res.chart_spec && res.rows.length) {
        renderBarChartSVG("ask-chart-wrap", res.rows, { ...res.chart_spec, height: 215 });
      }
    } catch (err) {
      out.innerHTML = `<div class="insight-banner blocked">${esc(err.message)}</div>`;
    }
  }

  function exportLastAskCSV() {
    const res = state.lastAskResult;
    if (!res || !res.rows.length) return;
    const header = res.columns.join(",");
    const lines = res.rows.map((r) =>
      res.columns.map((c) => `"${String(r[c] ?? "").replace(/"/g, '""')}"`).join(",")
    );
    const blob = new Blob([[header, ...lines].join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "revpulse_crm_query.csv";
    a.click();
    URL.revokeObjectURL(url);
    showToast("Exported query results to CSV");
  }

  // ---------- What-If Simulator ----------
  async function runSimulation() {
    const payload = {
      win_rate_delta_pct: Number(document.getElementById("sim-win-rate").value),
      deal_size_delta_pct: Number(document.getElementById("sim-deal-size").value),
      cycle_reduction_pct: Number(document.getElementById("sim-cycle").value),
      at_risk_recovery_pct: Number(document.getElementById("sim-recovery").value),
    };
    document.getElementById("val-win-rate").textContent = `${payload.win_rate_delta_pct >= 0 ? "+" : ""}${payload.win_rate_delta_pct}%`;
    document.getElementById("val-deal-size").textContent = `${payload.deal_size_delta_pct >= 0 ? "+" : ""}${payload.deal_size_delta_pct}%`;
    document.getElementById("val-cycle").textContent = `${payload.cycle_reduction_pct}%`;
    document.getElementById("val-recovery").textContent = `${payload.at_risk_recovery_pct}%`;

    const res = await apiPost("/api/simulate", payload);
    document.getElementById("sim-baseline-val").textContent = fmtMoney(res.baseline_q4_forecast);
    document.getElementById("sim-projected-val").textContent = fmtMoney(res.simulated_q4_forecast);
    document.getElementById("sim-quota-val").textContent = fmtMoney(res.q4_quota);

    const deltaSign = res.q4_delta >= 0 ? "+" : "";
    const db = document.getElementById("sim-delta-badge");
    db.className = `badge ${res.q4_delta >= 0 ? "badge-low" : "badge-high"} mono`;
    db.textContent = `${deltaSign}${fmtMoney(res.q4_delta)} Q4 impact`;

    const bar = document.getElementById("sim-attainment-bar");
    bar.style.width = `${Math.min(100, res.simulated_attainment_pct)}%`;
    bar.classList.toggle("met", res.simulated_attainment_pct >= 100);
    document.getElementById("sim-baseline-att").textContent = `Baseline: ${fmtPct(res.baseline_attainment_pct)} of quota`;
    document.getElementById("sim-projected-att").textContent = `Simulated: ${fmtPct(res.simulated_attainment_pct)} of quota`;

    renderBarChartSVG("sim-chart-wrap", res.by_segment, {
      x: "segment",
      y: "baseline",
      y2: "simulated",
      format: "currency",
      color: "#94a3b8",
      height: 210,
    });

    const d = res.breakdown_drivers;
    document.getElementById("sim-drivers").innerHTML = `
      <div class="driver-row"><span>Win-rate &amp; deal-size uplift (Q4 window)</span><strong class="mono">${d.win_and_size_uplift >= 0 ? "+" : ""}${fmtMoneyFull(d.win_and_size_uplift)}</strong></div>
      <div class="driver-row"><span>Q1 2027 pull-in from faster sales cycle</span><strong class="mono">+${fmtMoneyFull(d.velocity_pull_in)}</strong></div>
      <div class="driver-row"><span>High-risk deal recovery (executive save)</span><strong class="mono">+${fmtMoneyFull(d.at_risk_recovery)}</strong></div>
      <div class="driver-row"><span>Total open weighted pipeline delta</span><strong class="mono" style="color:var(--primary)">${res.pipeline_delta >= 0 ? "+" : ""}${fmtMoneyFull(res.pipeline_delta)}</strong></div>
    `;
  }

  // ---------- ML Lab ----------
  async function loadMLLab() {
    const data = await apiGet("/api/ml-lab");
    state.mlLoaded = true;
    const f = data.metrics.forecast;
    const r = data.metrics.deal_risk;

    document.getElementById("ml-holdout-desc").textContent =
      `Chronological holdout: ${f.holdout_months.join(", ")} (zero future leakage).`;

    document.getElementById("ml-forecast-tbody").innerHTML = f.model_comparison
      .map(
        (m) => `
      <tr class="${m.role === "Champion" ? "row-champion" : ""}">
        <td>${esc(m.model)} ${m.role === "Champion" ? '<span class="badge badge-primary" style="margin-left:4px">Champion</span>' : ""}</td>
        <td class="num mono">${m.mape_pct.toFixed(2)}%</td>
        <td class="num mono">${fmtMoney(m.rmse)}</td>
        <td class="num mono">${fmtMoney(m.mae)}</td>
        <td class="num mono">${m.r2.toFixed(3)}</td>
      </tr>`
      )
      .join("");

    document.getElementById("ml-risk-tbody").innerHTML = r.comparison
      .map(
        (m) => `
      <tr class="${m.model === r.champion_model ? "row-champion" : ""}">
        <td>${esc(m.model)} ${m.model === r.champion_model ? '<span class="badge badge-primary" style="margin-left:4px">Champion</span>' : ""}</td>
        <td class="num mono">${m.roc_auc.toFixed(3)}</td>
        <td class="num mono">${m.cv_roc_auc.toFixed(3)}</td>
        <td class="num mono">${m.f1.toFixed(3)}</td>
        <td class="num mono">${m.brier.toFixed(3)}</td>
      </tr>`
      )
      .join("");

    renderROCCurve(r.roc_curve, r.champion_scores.roc_auc);

    const cm = r.confusion_matrix;
    document.getElementById("cm-container").innerHTML = `
      <div class="cm-grid">
        <div></div><div class="cm-axis">Pred Lost</div><div class="cm-axis">Pred Won</div>
        <div class="cm-axis">Actual<br>Lost</div>
        <div class="cm-cell cm-good"><strong>${cm.tn}</strong><span>True Neg</span></div>
        <div class="cm-cell cm-err"><strong>${cm.fp}</strong><span>False Pos</span></div>
        <div class="cm-axis">Actual<br>Won</div>
        <div class="cm-cell cm-err"><strong>${cm.fn}</strong><span>False Neg</span></div>
        <div class="cm-cell cm-good"><strong>${cm.tp}</strong><span>True Pos</span></div>
      </div>`;

    renderBarChartSVG("risk-hist-wrap", data.risk_histogram, {
      x: "bucket",
      y: "count",
      format: "number",
      color: "#1d4ed8",
      height: 145,
    });

    const maxImp = Math.max(...r.feature_importances.map((x) => x.importance), 0.01);
    document.getElementById("feature-imp-list").innerHTML = r.feature_importances
      .map(
        (fi) => `
      <div class="factor-row">
        <div class="factor-top">
          <span class="factor-name">${esc(fi.label)}</span>
          <span class="mono" style="font-size:12px; color:var(--ink-secondary)">${(fi.importance * 100).toFixed(1)}%</span>
        </div>
        <div class="factor-track"><div class="factor-fill primary" style="width:${((fi.importance / maxImp) * 100).toFixed(0)}%"></div></div>
      </div>`
      )
      .join("");

    document.getElementById("ml-anomaly-tbody").innerHTML = data.top_anomalies
      .map(
        (a) => `
      <tr class="clickable" data-deal-id="${esc(a.deal_id)}">
        <td class="account-cell">${esc(a.account_name)}<div class="sub-cell">${esc(a.segment)} · ${esc(a.stage)}</div></td>
        <td class="num mono">${fmtMoney(a.amount)}</td>
        <td class="num"><span class="badge badge-anomaly mono">${Number(a.anomaly_score).toFixed(0)}</span></td>
        <td style="font-size:12px">${esc(a.anomaly_reason)}</td>
      </tr>`
      )
      .join("");
    bindDealRowClicks(document.getElementById("ml-anomaly-tbody"));

    document.getElementById("schema-tbody").innerHTML = data.schema_tables
      .map(
        (t) => `
      <tr>
        <td class="mono" style="font-weight:600; color:var(--ink)">${esc(t.name)}</td>
        <td class="mono" style="font-size:12px">${esc(t.pk)}</td>
        <td class="num mono">${t.rows.toLocaleString()}</td>
        <td>${esc(t.purpose)}</td>
      </tr>`
      )
      .join("");
  }

  function renderROCCurve(points, auc) {
    const wrap = document.getElementById("roc-chart-wrap");
    wrap.innerHTML = "";
    const W = 420;
    const H = 240;
    const pad = { top: 18, right: 20, bottom: 36, left: 48 };
    const cw = W - pad.left - pad.right;
    const ch = H - pad.top - pad.bottom;
    const xOf = (v) => pad.left + v * cw;
    const yOf = (v) => pad.top + ch - v * ch;

    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const el = (tag, attrs = {}) => {
      const node = document.createElementNS(svgNS, tag);
      Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
      svg.appendChild(node);
      return node;
    };

    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      el("line", { x1: pad.left, x2: W - pad.right, y1: yOf(t), y2: yOf(t), stroke: "#e2e8f0", "stroke-width": 1 });
      const ly = el("text", { x: pad.left - 8, y: yOf(t) + 4, "text-anchor": "end", fill: "#64748b", "font-size": 10, "font-family": "JetBrains Mono, monospace" });
      ly.textContent = t.toFixed(2);
      const lx = el("text", { x: xOf(t), y: H - 14, "text-anchor": "middle", fill: "#64748b", "font-size": 10, "font-family": "JetBrains Mono, monospace" });
      lx.textContent = t.toFixed(2);
    });

    // Random diagonal
    el("line", { x1: xOf(0), y1: yOf(0), x2: xOf(1), y2: yOf(1), stroke: "#94a3b8", "stroke-width": 1.3, "stroke-dasharray": "4 4" });

    // Area + ROC curve
    const linePath = points.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.fpr).toFixed(1)},${yOf(p.tpr).toFixed(1)}`).join(" ");
    const areaPath = `${linePath} L${xOf(1)},${yOf(0)} L${xOf(0)},${yOf(0)} Z`;
    el("path", { d: areaPath, fill: "rgba(29, 78, 216, 0.12)" });
    el("path", { d: linePath, fill: "none", stroke: "#1d4ed8", "stroke-width": 2.4 });

    const lbl = el("text", { x: xOf(0.55), y: yOf(0.26), fill: "#1d4ed8", "font-size": 12, "font-weight": 700, "font-family": "JetBrains Mono, monospace" });
    lbl.textContent = `AUC = ${auc.toFixed(3)}`;

    wrap.appendChild(svg);
  }

  // ---------- Event Bindings ----------
  function init() {
    document.querySelectorAll(".nav-btn").forEach((btn) =>
      btn.addEventListener("click", () => switchView(btn.dataset.view))
    );
    document.getElementById("mobile-menu-btn").addEventListener("click", () => {
      document.getElementById("sidebar").classList.toggle("open");
    });
    document.getElementById("quick-ask-btn").addEventListener("click", () => switchView("ask"));
    document.getElementById("view-all-risk-btn").addEventListener("click", () => switchView("deals"));

    ["toggle-ci", "toggle-quota", "toggle-naive"].forEach((id) =>
      document.getElementById(id).addEventListener("change", renderForecastChart)
    );

    ["filter-segment", "filter-region", "filter-stage", "filter-tier", "filter-sort", "filter-anomaly"].forEach((id) =>
      document.getElementById(id).addEventListener("change", loadDeals)
    );
    let searchTimer;
    document.getElementById("deal-search").addEventListener("input", () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadDeals, 220);
    });

    document.getElementById("ask-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runAskQuery(document.getElementById("ask-input").value);
    });

    ["sim-win-rate", "sim-deal-size", "sim-cycle", "sim-recovery"].forEach((id) =>
      document.getElementById(id).addEventListener("input", () => {
        clearTimeout(state.simTimer);
        state.simTimer = setTimeout(runSimulation, 90);
      })
    );
    document.getElementById("sim-reset-btn").addEventListener("click", () => {
      document.getElementById("sim-win-rate").value = 0;
      document.getElementById("sim-deal-size").value = 0;
      document.getElementById("sim-cycle").value = 0;
      document.getElementById("sim-recovery").value = 0;
      runSimulation();
    });

    document.getElementById("drawer-close-btn").addEventListener("click", closeDrawer);
    document.getElementById("drawer-backdrop").addEventListener("click", closeDrawer);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeDrawer();
    });

    loadOverview().catch((err) => {
      console.error(err);
      showToast("Failed to load overview metrics");
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
