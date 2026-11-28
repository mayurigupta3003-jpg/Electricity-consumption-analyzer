let dailyChartInstance = null;
let monthlyChartInstance = null;
let forecastChartInstance = null;
let latestForecastRecords = [];
let latestIsSynthetic = false;

const analyzeForm = document.getElementById("analyzeForm");
const csvFileInput = document.getElementById("csvFile");
const rateInput = document.getElementById("rateInput");
const forecastDaysSelect = document.getElementById("forecastDays");
const demoBtnTop = document.getElementById("demoBtnTop");
const demoBtnForm = document.getElementById("demoBtnForm");
const errorAlert = document.getElementById("errorAlert");
const errorMessage = document.getElementById("errorMessage");
const loadingSpinner = document.getElementById("loadingSpinner");
const dashboardContent = document.getElementById("dashboardContent");
const downloadForecastBtn = document.getElementById("downloadForecastBtn");

function showError(msg) {
  errorMessage.textContent = msg;
  errorAlert.classList.remove("d-none");
}

function hideError() {
  errorAlert.classList.add("d-none");
  errorMessage.textContent = "";
}

function setLoading(isLoading) {
  if (isLoading) {
    loadingSpinner.classList.remove("d-none");
  } else {
    loadingSpinner.classList.add("d-none");
  }
}

async function runAnalysis(mode) {
  hideError();
  const rateVal = parseFloat(rateInput.value);
  if (isNaN(rateVal) || rateVal <= 0) {
    showError("Please enter a valid positive per-unit electricity rate (₹/kWh).");
    return;
  }

  const formData = new FormData();
  formData.append("mode", mode);
  formData.append("rate_per_unit", rateVal);
  formData.append("forecast_days", forecastDaysSelect.value);

  if (mode === "upload") {
    if (!csvFileInput.files || csvFileInput.files.length === 0) {
      showError("Please choose a CSV file first, or click 'Load Synthetic Demo Data'.");
      return;
    }
    formData.append("file", csvFileInput.files[0]);
  }

  setLoading(true);
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData
    });
    const data = await response.json();

    if (!response.ok) {
      showError(data.error || "Failed to analyze data.");
      return;
    }

    renderDashboard(data);
  } catch (err) {
    showError("Network or server error while communicating with Flask backend.");
  } finally {
    setLoading(false);
  }
}

function renderDashboard(data) {
  dashboardContent.classList.remove("d-none");
  latestForecastRecords = data.forecast_data.forecast || [];
  latestIsSynthetic = Boolean(data.is_synthetic_demo);

  // Source Banner
  const sourceBanner = document.getElementById("sourceBanner");
  const sourceBannerText = document.getElementById("sourceBannerText");
  const dateRangeBadge = document.getElementById("dateRangeBadge");

  sourceBannerText.textContent = data.data_source_label;
  dateRangeBadge.textContent = `${data.date_range.start} to ${data.date_range.end} (${data.record_count} days)`;

  if (data.is_synthetic_demo) {
    sourceBanner.className = "alert alert-warning d-flex align-items-center justify-content-between flex-wrap gap-2 mb-4";
  } else {
    sourceBanner.className = "alert alert-success d-flex align-items-center justify-content-between flex-wrap gap-2 mb-4";
  }

  // KPIs
  document.getElementById("kpiTotalKwh").textContent = `${data.kpis.total_kwh.toLocaleString("en-IN")} kWh`;
  document.getElementById("kpiRecordDays").textContent = `Across ${data.record_count} daily records`;
  document.getElementById("kpiAvgKwh").textContent = `${data.kpis.daily_avg_kwh.toLocaleString("en-IN")} kWh`;
  document.getElementById("kpiHighestKwh").textContent = `${data.kpis.highest_day.units_kwh.toLocaleString("en-IN")} kWh`;
  document.getElementById("kpiHighestDate").textContent = `Recorded on ${data.kpis.highest_day.date}`;
  document.getElementById("kpiEstimatedBill").textContent = `₹ ${data.kpis.estimated_bill.toLocaleString("en-IN", { minimumFractionDigits: 2 })}`;
  document.getElementById("kpiRateApplied").textContent = `@ ₹${data.rate_per_unit} / kWh (base energy only)`;
  document.getElementById("billingDisclaimerText").textContent = data.billing_disclaimer;

  // Forecast Summary & MAE
  document.getElementById("maeBadge").textContent = `Chronological Test MAE: ${data.forecast_data.mae_kwh} kWh`;
  document.getElementById("forecastTotalKwh").textContent = `${data.kpis.forecast_total_kwh.toLocaleString("en-IN")} kWh (${latestForecastRecords.length} days)`;
  document.getElementById("forecastEstBill").textContent = `Est. Energy Cost: ₹ ${data.kpis.forecast_estimated_bill.toLocaleString("en-IN", { minimumFractionDigits: 2 })}`;
  document.getElementById("modelSplitInfo").textContent =
    `Trained on ${data.forecast_data.train_samples} samples, evaluated on ${data.forecast_data.test_samples} chronological holdout days.`;

  renderDailyChart(data.daily_series);
  renderMonthlyChart(data.monthly_series);
  renderForecastChart(data.daily_series, latestForecastRecords);
  renderForecastTable(latestForecastRecords);
  renderAnomalyTable(data.anomalies);

  dashboardContent.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderDailyChart(dailySeries) {
  const ctx = document.getElementById("dailyChart").getContext("2d");
  if (dailyChartInstance) dailyChartInstance.destroy();

  const labels = dailySeries.map((d) => d.date);
  const values = dailySeries.map((d) => d.units_kwh);
  const pointColors = dailySeries.map((d) => (d.is_anomaly ? "#dc2626" : "#16a34a"));
  const pointRadii = dailySeries.map((d) => (d.is_anomaly ? 6 : 2.5));

  dailyChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Daily Usage (kWh)",
          data: values,
          borderColor: "#13294b",
          backgroundColor: "rgba(22, 163, 74, 0.12)",
          borderWidth: 2,
          fill: true,
          tension: 0.25,
          pointBackgroundColor: pointColors,
          pointBorderColor: pointColors,
          pointRadius: pointRadii,
          pointHoverRadius: 7
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: true },
        tooltip: {
          callbacks: {
            afterLabel: (context) => {
              const item = dailySeries[context.dataIndex];
              return item && item.is_anomaly ? "⚠ Flagged as Anomaly (Isolation Forest)" : "";
            }
          }
        }
      },
      scales: {
        x: { ticks: { maxTicksLimit: 10 } },
        y: { beginAtZero: true, title: { display: true, text: "Units (kWh)" } }
      }
    }
  });
}

function renderMonthlyChart(monthlySeries) {
  const ctx = document.getElementById("monthlyChart").getContext("2d");
  if (monthlyChartInstance) monthlyChartInstance.destroy();

  monthlyChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: monthlySeries.map((m) => m.month),
      datasets: [
        {
          label: "Monthly Consumption (kWh)",
          data: monthlySeries.map((m) => m.units_kwh),
          backgroundColor: "#16a34a",
          borderColor: "#0b192c",
          borderWidth: 1,
          borderRadius: 6
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { beginAtZero: true, title: { display: true, text: "Total kWh" } }
      }
    }
  });
}

function renderForecastChart(dailySeries, forecastRecords) {
  const ctx = document.getElementById("forecastChart").getContext("2d");
  if (forecastChartInstance) forecastChartInstance.destroy();

  // Show last 21 historical days for clean visual continuity into forecast
  const recentHistory = dailySeries.slice(-21);
  const histLabels = recentHistory.map((d) => d.date);
  const forecastLabels = forecastRecords.map((f) => f.date);
  const allLabels = [...histLabels, ...forecastLabels];

  const histData = [
    ...recentHistory.map((d) => d.units_kwh),
    ...new Array(forecastRecords.length).fill(null)
  ];

  // Connect last historical point to first forecast point
  const forecastData = [
    ...new Array(Math.max(0, recentHistory.length - 1)).fill(null),
    recentHistory[recentHistory.length - 1].units_kwh,
    ...forecastRecords.map((f) => f.predicted_units_kwh)
  ];

  forecastChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: allLabels,
      datasets: [
        {
          label: "Recent Historical (kWh)",
          data: histData,
          borderColor: "#0b192c",
          backgroundColor: "rgba(11, 25, 44, 0.08)",
          borderWidth: 2,
          tension: 0.25,
          pointRadius: 3
        },
        {
          label: "Random Forest Forecast (kWh)",
          data: forecastData,
          borderColor: "#eab308",
          backgroundColor: "rgba(250, 204, 21, 0.2)",
          borderDash: [6, 4],
          borderWidth: 2.5,
          fill: true,
          tension: 0.25,
          pointBackgroundColor: "#ca8a04",
          pointRadius: 4
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { ticks: { maxTicksLimit: 12 } },
        y: { beginAtZero: true, title: { display: true, text: "Units (kWh)" } }
      }
    }
  });
}

function renderForecastTable(forecastRecords) {
  const tbody = document.getElementById("forecastTableBody");
  tbody.innerHTML = "";

  forecastRecords.forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.date}</td>
      <td>${row.day_name}</td>
      <td class="text-end fw-semibold">${row.predicted_units_kwh.toFixed(2)}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderAnomalyTable(anomalies) {
  const tbody = document.getElementById("anomalyTableBody");
  const countBadge = document.getElementById("anomalyCountBadge");
  tbody.innerHTML = "";
  countBadge.textContent = `${anomalies.length} anomal${anomalies.length === 1 ? "y" : "ies"} detected`;

  if (anomalies.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="5" class="text-center text-muted py-3">
          No unusual consumption spikes or drops were flagged in this dataset.
        </td>
      </tr>
    `;
    return;
  }

  anomalies.forEach((item) => {
    const sign = item.deviation_pct >= 0 ? "+" : "";
    const badgeClass = item.type === "High Spike" ? "bg-danger" : "bg-warning text-dark";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="fw-semibold">${item.date}</td>
      <td class="fw-bold text-danger">${item.units_kwh.toFixed(2)} kWh</td>
      <td>${item.baseline_kwh.toFixed(2)} kWh</td>
      <td>${sign}${item.deviation_pct}%</td>
      <td><span class="badge ${badgeClass}">${item.type}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function downloadForecastCsv() {
  if (!latestForecastRecords || latestForecastRecords.length === 0) {
    showError("No forecast data available to download.");
    return;
  }

  const sourceTag = latestIsSynthetic ? "synthetic_demo" : "uploaded_meter";
  const header = "date,day,predicted_units_kwh,source_type\n";
  const rows = latestForecastRecords
    .map((r) => `${r.date},${r.day_name},${r.predicted_units_kwh},${sourceTag}`)
    .join("\n");

  const blob = new Blob([header + rows], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.setAttribute("download", `electricity_forecast_${sourceTag}.csv`);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

analyzeForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runAnalysis("upload");
});

demoBtnTop.addEventListener("click", () => runAnalysis("demo"));
demoBtnForm.addEventListener("click", () => runAnalysis("demo"));
downloadForecastBtn.addEventListener("click", downloadForecastCsv);