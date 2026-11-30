// Common Utility: Show/Hide Results Nav Link based on localStorage
function updateNav() {
  const navResults = document.getElementById('nav-results');
  if (navResults && localStorage.getItem('ecgResults')) {
    navResults.style.display = 'inline-block';
  }
}

// ------------------------------------------------------------------
// DASHBOARD LOGIC
// ------------------------------------------------------------------
if (window.location.pathname.includes('dashboard.html') || window.location.pathname === '/' || window.location.pathname.endsWith('ecg-anomaly-dashboard/')) {
  
  let ecgChart = null;

  const fileInput = document.getElementById('csv-file-input');
  const fileNameDisplay = document.getElementById('file-name-display');
  const btnAnalyze = document.getElementById('btn-analyze');
  const btnLoadSample = document.getElementById('btn-load-sample');
  const btnReset = document.getElementById('btn-reset');
  const btnSummaryReset = document.getElementById('btn-summary-reset');
  const btnGoResults = document.getElementById('btn-go-results');
  
  const dropArea = document.getElementById('drop-area');
  const errorContainer = document.getElementById('error-container');
  const resultsContainer = document.getElementById('results-container');
  const loadingOverlay = document.getElementById('loading-overlay');

  // Event Listeners
  if (fileInput) {
    fileInput.addEventListener('change', (e) => {
      if (e.target.files.length > 0) {
        fileNameDisplay.textContent = e.target.files[0].name;
        hideError();
      } else {
        fileNameDisplay.textContent = 'No file selected.';
      }
    });
  }

  if (dropArea && fileInput) {
    dropArea.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropArea.classList.add('dragover');
    });
    dropArea.addEventListener('dragleave', () => {
      dropArea.classList.remove('dragover');
    });
    dropArea.addEventListener('drop', (e) => {
      e.preventDefault();
      dropArea.classList.remove('dragover');
      if (e.dataTransfer.files.length > 0) {
        fileInput.files = e.dataTransfer.files;
        fileNameDisplay.textContent = e.dataTransfer.files[0].name;
        hideError();
      }
    });
  }

  if (btnAnalyze) {
    btnAnalyze.addEventListener('click', () => {
      if (!fileInput.files || fileInput.files.length === 0) {
        showError("Please select a CSV file first.");
        return;
      }
      const file = fileInput.files[0];
      if (!file.name.endsWith('.csv')) {
        showError("Please upload a valid CSV file.");
        return;
      }
      
      showLoading();
      Papa.parse(file, {
        complete: function(results) {
          setTimeout(() => processData(results.data), 800); // Artificial delay for realism
        },
        error: function() {
          hideLoading();
          showError("Failed to parse the CSV file.");
        }
      });
    });
  }

  if (btnLoadSample) {
    btnLoadSample.addEventListener('click', () => {
      showLoading();
      hideError();
      fileNameDisplay.textContent = 'sample-ecg.csv';
      
      fetch('sample-ecg.csv')
        .then(response => {
          if (!response.ok) throw new Error("Sample file not found.");
          return response.text();
        })
        .then(csvText => {
          Papa.parse(csvText, {
            complete: function(results) {
              setTimeout(() => processData(results.data), 800);
            }
          });
        })
        .catch(err => {
          hideLoading();
          showError("Could not load sample data. Ensure sample-ecg.csv exists.");
        });
    });
  }

  function resetDashboard() {
    if (fileInput) fileInput.value = '';
    if (fileNameDisplay) fileNameDisplay.textContent = 'No file selected.';
    hideError();
    resultsContainer.classList.add('hidden');
    if (ecgChart) {
      ecgChart.destroy();
      ecgChart = null;
    }
    localStorage.removeItem('ecgResults');
    updateNav();
  }

  if (btnReset) btnReset.addEventListener('click', resetDashboard);
  if (btnSummaryReset) btnSummaryReset.addEventListener('click', resetDashboard);

  if (btnGoResults) {
    btnGoResults.addEventListener('click', () => {
      window.location.href = 'results.html';
    });
  }

  function showError(msg) {
    errorContainer.textContent = msg;
    errorContainer.classList.remove('hidden');
  }

  function hideError() {
    errorContainer.classList.add('hidden');
  }

  function showLoading() {
    loadingOverlay.classList.remove('hidden');
  }

  function hideLoading() {
    loadingOverlay.classList.add('hidden');
  }

  function processData(rawData) {
    hideLoading();
    
    // Extract values
    let values = [];
    let labels = [];

    // Check if data is one column or two columns
    // Skip empty lines
    const validRows = rawData.filter(row => row.length > 0 && row[0] !== "");
    
    // Auto-detect header
    let startIdx = 0;
    if (validRows.length > 0 && isNaN(parseFloat(validRows[0][0]))) {
      startIdx = 1; // Skip header
    }

    for (let i = startIdx; i < validRows.length; i++) {
      let row = validRows[i];
      let val = 0;
      
      if (row.length >= 2) {
        val = parseFloat(row[1]);
      } else {
        val = parseFloat(row[0]);
      }

      if (!isNaN(val)) {
        values.push(val);
        labels.push(i - startIdx);
      }
    }

    if (values.length === 0) {
      showError("No usable numeric data found in the CSV.");
      return;
    }

    // Anomaly Detection Logic (Rule-based)
    // 1. Calculate average
    const sum = values.reduce((a, b) => a + b, 0);
    const avg = sum / values.length;
    
    // 2. Calculate simple standard deviation for threshold
    let sqDiffSum = 0;
    for(let i=0; i<values.length; i++){
      sqDiffSum += Math.pow(values[i] - avg, 2);
    }
    const stdDev = Math.sqrt(sqDiffSum / values.length);
    
    // Threshold: 3 std deviations or a fixed minimum
    const threshold = Math.max(stdDev * 3, 0.5); 
    
    let anomalies = [];
    let anomalyCount = 0;
    let peak = values[0];

    for (let i = 0; i < values.length; i++) {
      const val = values[i];
      if (val > peak) peak = val;
      
      if (Math.abs(val - avg) > threshold) {
        anomalies.push({x: labels[i], y: val});
        anomalyCount++;
      }
    }

    const healthScore = Math.max(0, Math.round(100 - ((anomalyCount / values.length) * 100)));
    
    renderResults(values, labels, anomalies, anomalyCount, values.length, avg, peak, healthScore);
  }

  function renderResults(values, labels, anomalies, anomalyCount, totalPoints, avg, peak, healthScore) {
    resultsContainer.classList.remove('hidden');

    // Update metrics
    document.getElementById('metric-total-points').textContent = totalPoints;
    document.getElementById('metric-anomalies').textContent = anomalyCount;
    document.getElementById('metric-health-score').textContent = healthScore + '%';
    
    const healthLabel = document.getElementById('metric-health-label');
    const statusDot = document.getElementById('metric-status-dot');
    const statusText = document.getElementById('metric-status-text');

    if (healthScore >= 98) {
      healthLabel.textContent = "Good";
      healthLabel.style.color = "var(--accent-green)";
      statusDot.className = "status-indicator normal";
      statusText.textContent = "Normal";
      statusText.style.color = "var(--text-primary)";
    } else if (healthScore >= 90) {
      healthLabel.textContent = "Moderate";
      healthLabel.style.color = "var(--text-secondary)";
      statusDot.className = "status-indicator normal";
      statusText.textContent = "Slight Deviation";
    } else {
      healthLabel.textContent = "Needs Attention";
      healthLabel.style.color = "var(--accent-red)";
      statusDot.className = "status-indicator abnormal";
      statusText.textContent = "Abnormal";
      statusText.style.color = "var(--accent-red)";
    }

    // Update summary text
    document.getElementById('summary-avg').textContent = avg.toFixed(3);
    document.getElementById('summary-peak').textContent = peak.toFixed(3);
    document.getElementById('summary-ratio').textContent = ((anomalyCount/totalPoints)*100).toFixed(1) + '%';
    
    const summaryText = document.getElementById('summary-text');
    if (anomalyCount === 0) {
      summaryText.textContent = "The uploaded ECG signal looks clean. No abnormal peaks beyond the expected range were detected.";
    } else {
      summaryText.textContent = `The uploaded ECG signal contains ${anomalyCount} abnormal peaks beyond the expected range.`;
    }

    // Save to localStorage for results page
    const resultsData = {
      total: totalPoints,
      anomalies: anomalyCount,
      score: healthScore,
      verdict: anomalyCount > (totalPoints * 0.05) ? "Abnormal" : "Normal",
      explanation: summaryText.textContent
    };
    localStorage.setItem('ecgResults', JSON.stringify(resultsData));
    updateNav();

    // Render Chart
    const ctx = document.getElementById('ecg-chart').getContext('2d');
    if (ecgChart) {
      ecgChart.destroy();
    }

    // Create an array for the anomaly scatter dataset that aligns with the line dataset
    // Chart.js scatter plots need x/y objects, line charts can just take an array of numbers.
    // For mixed charts:
    
    const lineData = values;
    
    ecgChart = new Chart(ctx, {
      type: 'line',
      data: {
        labels: labels,
        datasets: [
          {
            label: 'ECG Signal',
            data: lineData,
            borderColor: '#39D98A',
            borderWidth: 2,
            tension: 0.4,
            pointRadius: 0, // hide normal points
            pointHoverRadius: 4,
            order: 2
          },
          {
            type: 'scatter',
            label: 'Anomaly',
            data: anomalies,
            backgroundColor: '#FF5A5F',
            borderColor: '#FF5A5F',
            pointRadius: 6,
            pointHoverRadius: 8,
            order: 1
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: {
          mode: 'index',
          intersect: false,
        },
        plugins: {
          legend: {
            display: false // Using custom legend in HTML
          },
          tooltip: {
            backgroundColor: 'rgba(17, 26, 46, 0.9)',
            titleColor: '#F5F7FA',
            bodyColor: '#A8B3C7',
            borderColor: '#23304A',
            borderWidth: 1
          }
        },
        scales: {
          x: {
            grid: {
              color: 'rgba(35, 48, 74, 0.5)',
              drawBorder: false,
            },
            ticks: {
              color: '#718096',
              maxTicksLimit: 10
            }
          },
          y: {
            grid: {
              color: 'rgba(35, 48, 74, 0.5)',
              drawBorder: false,
            },
            ticks: {
              color: '#718096'
            }
          }
        }
      }
    });
  }

}

// ------------------------------------------------------------------
// RESULTS PAGE LOGIC
// ------------------------------------------------------------------
if (window.location.pathname.includes('results.html')) {
  
  const resultsData = JSON.parse(localStorage.getItem('ecgResults'));
  
  if (resultsData) {
    document.getElementById('res-total').textContent = resultsData.total;
    document.getElementById('res-anomalies').textContent = resultsData.anomalies;
    document.getElementById('res-score').textContent = resultsData.score + '%';
    
    const verdictEl = document.getElementById('final-verdict');
    const iconEl = document.getElementById('result-icon');
    const explanationEl = document.getElementById('final-explanation');
    
    verdictEl.textContent = resultsData.verdict;
    explanationEl.textContent = resultsData.explanation;
    
    if (resultsData.verdict === "Normal") {
      verdictEl.style.color = "var(--accent-green)";
      iconEl.textContent = "✅";
    } else {
      verdictEl.style.color = "var(--accent-red)";
      iconEl.textContent = "⚠️";
    }
  }

}

// Initialize Global Things
document.addEventListener('DOMContentLoaded', () => {
  updateNav();
});
