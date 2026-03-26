/* ═══════════════════════════════════════════════════════
   Brain EEG Signal Classification — Client Logic
   ═══════════════════════════════════════════════════════ */

document.addEventListener('DOMContentLoaded', () => {
    // ── DOM refs ──────────────────────────────────────────
    const fileInput       = document.getElementById('eeg-file');
    const dropzone        = document.getElementById('dropzone');
    const fileNameEl      = document.getElementById('file-name');
    const analyzeBtn      = document.getElementById('analyze-btn');
    const analyzeBtnText  = document.getElementById('analyze-btn-text');
    const loaderWrap      = document.getElementById('loader');
    const resultsSection  = document.getElementById('results-section');
    const toastEl         = document.getElementById('toast');

    // result elements
    const predClassEl     = document.getElementById('pred-class');
    const accuracyEl      = document.getElementById('accuracy');
    const confidenceEl    = document.getElementById('confidence');
    const resultMsgEl     = document.getElementById('result-message');
    const probBarsEl      = document.getElementById('prob-bars');
    const featuresBody    = document.getElementById('features-body');

    let eegChart = null;

    // ── Drag & Drop ──────────────────────────────────────
    dropzone.addEventListener('dragover', e => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', e => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            showFileName(e.dataTransfer.files[0].name);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) showFileName(fileInput.files[0].name);
    });

    function showFileName(name) {
        fileNameEl.textContent = `📄 ${name}`;
        fileNameEl.style.display = 'block';
    }

    // ── Toast ────────────────────────────────────────────
    function showToast(msg, type = 'error') {
        toastEl.textContent = msg;
        toastEl.className = `toast ${type} show`;
        setTimeout(() => toastEl.classList.remove('show'), 4000);
    }

    // ── Analyze ──────────────────────────────────────────
    analyzeBtn.addEventListener('click', async () => {
        // Validation
        if (!fileInput.files.length) {
            showToast('Please upload an EEG file before analysis.', 'error');
            return;
        }

        // Prepare form data
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);

        // UI → loading
        analyzeBtn.disabled = true;
        analyzeBtnText.textContent = 'ANALYZING…';
        loaderWrap.classList.add('active');
        resultsSection.classList.remove('active');

        try {
            const resp = await fetch('/predict', { method: 'POST', body: formData });
            const data = await resp.json();

            if (!resp.ok) {
                showToast(data.error || 'Server error.', 'error');
                return;
            }

            renderResults(data);
        } catch (err) {
            showToast('Network error – is the server running?', 'error');
            console.error(err);
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtnText.textContent = 'START ANALYSIS';
            loaderWrap.classList.remove('active');
        }
    });

    // ── Render Results ───────────────────────────────────
    function renderResults(data) {
        // Stat cards
        predClassEl.textContent  = data.predicted_class;
        accuracyEl.textContent   = data.accuracy + '%';
        confidenceEl.textContent = data.confidence + '%';

        // Message
        if (data.low_accuracy) {
            resultMsgEl.className = 'result-message warning';
            resultMsgEl.textContent = data.message;
        } else {
            resultMsgEl.className = 'result-message success';
            resultMsgEl.textContent = '✅ ' + data.message;
        }

        // Probability bars
        probBarsEl.innerHTML = '';
        if (data.class_probabilities) {
            for (const [label, prob] of Object.entries(data.class_probabilities)) {
                const row = document.createElement('div');
                row.className = 'prob-bar-row';
                row.innerHTML = `
                    <span class="prob-label">${label}</span>
                    <div class="prob-track">
                        <div class="prob-fill" style="width:0%"></div>
                    </div>
                    <span class="prob-val">${prob}%</span>
                `;
                probBarsEl.appendChild(row);
                // Animate bar after append
                requestAnimationFrame(() => {
                    row.querySelector('.prob-fill').style.width = prob + '%';
                });
            }
        }

        // EEG chart
        renderChart(data.signal_data || []);

        // Features table
        featuresBody.innerHTML = '';
        if (data.features && data.features.length) {
            data.features.forEach(f => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td>${f.channel}</td>
                    <td>${f.mean}</td>
                    <td>${f.std}</td>
                    <td>${f.alpha}</td>
                    <td>${f.beta}</td>
                    <td>${f.theta}</td>
                    <td>${f.gamma}</td>
                `;
                featuresBody.appendChild(tr);
            });
        }

        resultsSection.classList.add('active');
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    // ── EEG Chart (Chart.js) ─────────────────────────────
    function renderChart(signalData) {
        const ctx = document.getElementById('eeg-chart').getContext('2d');
        if (eegChart) eegChart.destroy();
        if (!signalData.length) return;

        const labels = signalData.map((_, i) => i);

        eegChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels,
                datasets: [{
                    label: 'EEG Signal (Channel 1)',
                    data: signalData,
                    borderColor: '#00f3ff',
                    backgroundColor: 'rgba(0,243,255,0.05)',
                    borderWidth: 1.2,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.3,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: { duration: 1200, easing: 'easeOutQuart' },
                plugins: {
                    legend: {
                        labels: { color: '#8888aa', font: { size: 11 } }
                    },
                },
                scales: {
                    x: {
                        display: true,
                        title: { display: true, text: 'Sample', color: '#8888aa' },
                        ticks: { color: '#555', maxTicksLimit: 10 },
                        grid: { color: 'rgba(255,255,255,0.03)' },
                    },
                    y: {
                        display: true,
                        title: { display: true, text: 'Amplitude (µV)', color: '#8888aa' },
                        ticks: { color: '#555' },
                        grid: { color: 'rgba(255,255,255,0.03)' },
                    },
                },
            },
        });
    }
});
