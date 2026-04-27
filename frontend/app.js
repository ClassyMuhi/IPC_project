document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const filePreview = document.getElementById('file-preview');
    const fileNameDisplay = document.getElementById('file-name');
    const clearBtn = document.getElementById('clear-btn');
    const analyzeBtn = document.getElementById('analyze-btn');
    
    // Sections
    const uploadSection = document.getElementById('upload-section');
    const loadingSection = document.getElementById('loading-section');
    const resultsSection = document.getElementById('results-section');
    const errorSection = document.getElementById('error-section');
    
    // Result Elements
    const verdictBanner = document.getElementById('verdict-banner');
    const verdictResult = document.getElementById('verdict-result');
    const confidenceScore = document.getElementById('confidence-score');
    const reliabilityScore = document.getElementById('reliability-score');
    const topRisk = document.getElementById('top-risk');
    const metricsList = document.getElementById('metrics-list');
    
    // UI Elements
    const progressFill = document.querySelector('.progress-fill');
    const loadingText = document.getElementById('loading-text');

    let currentFile = null;
    let loadingInterval = null;

    // --- File Selection Logic ---
    
    // Click to browse
    dropZone.addEventListener('click', () => fileInput.click());

    // Drag and drop events
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });

    dropZone.addEventListener('drop', handleDrop, false);
    fileInput.addEventListener('change', handleFileSelect, false);

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) handleFile(files[0]);
    }

    function handleFileSelect(e) {
        if (e.target.files.length > 0) handleFile(e.target.files[0]);
    }

    function handleFile(file) {
        if (file.type.startsWith('video/')) {
            currentFile = file;
            fileNameDisplay.textContent = file.name;
            dropZone.classList.add('hidden');
            filePreview.classList.remove('hidden');
            analyzeBtn.disabled = false;
        } else {
            alert('Please upload a valid video file (.mp4, .mov, etc)');
        }
    }

    clearBtn.addEventListener('click', () => {
        currentFile = null;
        fileInput.value = '';
        dropZone.classList.remove('hidden');
        filePreview.classList.add('hidden');
        analyzeBtn.disabled = true;
    });

    // --- Analysis & API Logic ---

    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        // UI Transition
        showSection(loadingSection);
        startLoadingAnimation();

        const formData = new FormData();
        formData.append('file', currentFile);

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) throw new Error(`Server responded with ${response.status}`);
            
            const data = await response.json();
            
            if (data.error) throw new Error(data.error);

            // Analysis Complete
            clearInterval(loadingInterval);
            progressFill.style.width = '100%';
            
            setTimeout(() => {
                populateResults(data);
                showSection(resultsSection);
            }, 500);

        } catch (error) {
            console.error('Analysis error:', error);
            clearInterval(loadingInterval);
            document.getElementById('error-message').textContent = error.message || 'Failed to analyze video.';
            showSection(errorSection);
        }
    });

    document.getElementById('new-analysis-btn').addEventListener('click', resetApp);
    document.getElementById('retry-btn').addEventListener('click', resetApp);

    // --- Helper Functions ---

    function showSection(sectionToShow) {
        [uploadSection, loadingSection, resultsSection, errorSection].forEach(sec => {
            sec.classList.remove('active');
            // Timeout to allow opacity transition before display:none
            setTimeout(() => {
                if (sec !== sectionToShow) sec.classList.add('hidden');
            }, 400);
        });

        setTimeout(() => {
            sectionToShow.classList.remove('hidden');
            // Trigger reflow
            void sectionToShow.offsetWidth;
            sectionToShow.classList.add('active');
        }, 410);
    }

    function resetApp() {
        clearBtn.click();
        showSection(uploadSection);
        progressFill.style.width = '0%';
    }

    function startLoadingAnimation() {
        progressFill.style.width = '0%';
        
        const phases = [
            "Extracting Biological Signals...",
            "Analyzing Audio-Visual Sync...",
            "Measuring Visible Speech Ratio...",
            "Evaluating Skin Texture...",
            "Running Fusion Verdict Engine..."
        ];
        
        let phaseIndex = 0;
        let progress = 0;
        
        loadingText.textContent = phases[0];

        loadingInterval = setInterval(() => {
            progress += Math.random() * 2; // Fake progress
            if (progress > 90) progress = 90; // Hold at 90% until API returns
            progressFill.style.width = `${progress}%`;

            // Change text randomly based on time
            if (progress > (phaseIndex + 1) * 20 && phaseIndex < phases.length - 1) {
                phaseIndex++;
                loadingText.textContent = phases[phaseIndex];
            }
        }, 500);
    }

    function populateResults(data) {
        // Verdict Styling
        verdictBanner.className = 'verdict-banner'; // reset classes
        verdictResult.textContent = data.verdict;
        
        if (data.verdict.includes('REAL')) {
            verdictBanner.classList.add('verdict-real');
        } else if (data.verdict.includes('SUSPICIOUS')) {
            verdictBanner.classList.add('verdict-suspicious');
        } else {
            verdictBanner.classList.add('verdict-fake');
        }

        // Scores
        confidenceScore.textContent = `${data.score}/100`;
        // Color confidence score based on severity
        if (data.score < 30) confidenceScore.style.color = 'var(--real)';
        else if (data.score < 60) confidenceScore.style.color = 'var(--suspicious)';
        else confidenceScore.style.color = 'var(--fake)';

        reliabilityScore.textContent = `${data.reliability}%`;

        // Risk Factors
        topRisk.textContent = data.topRisk || "None detected.";

        // Metrics Table
        metricsList.innerHTML = '';
        if (data.modules && data.modules.length > 0) {
            data.modules.forEach(mod => {
                let statusClass = 'status-pass';
                let icon = 'fa-check';
                
                if (mod.status === 'WARN') {
                    statusClass = 'status-warn';
                    icon = 'fa-triangle-exclamation';
                } else if (mod.status === 'FAIL') {
                    statusClass = 'status-fail';
                    icon = 'fa-xmark';
                }

                // Map specific icons based on name
                let modIcon = 'fa-chart-pie';
                if (mod.name.toLowerCase().includes('blink')) modIcon = 'fa-eye';
                if (mod.name.toLowerCase().includes('correlation')) modIcon = 'fa-wave-square';
                if (mod.name.toLowerCase().includes('lag')) modIcon = 'fa-stopwatch';
                if (mod.name.toLowerCase().includes('texture')) modIcon = 'fa-fingerprint';

                const li = document.createElement('li');
                li.className = 'metric-item';
                li.innerHTML = `
                    <div class="metric-info">
                        <div class="metric-icon" style="background: ${getIconBgColor(mod.color)}">
                            <i class="fa-solid ${modIcon}"></i>
                        </div>
                        <div>
                            <div class="metric-name">${mod.name}</div>
                            <div class="metric-value">${mod.value}</div>
                        </div>
                    </div>
                    <div class="metric-status ${statusClass}">
                        <i class="fa-solid ${icon}"></i> ${mod.status}
                    </div>
                `;
                metricsList.appendChild(li);
            });
        }
    }

    function getIconBgColor(twColorClass) {
        // Simple mapping from API's tailwind colors to hex for our vanilla CSS
        const map = {
            'bg-blue-500': '#3b82f6',
            'bg-purple-500': '#8b5cf6',
            'bg-yellow-500': '#eab308',
            'bg-teal-500': '#14b8a6',
            'bg-red-500': '#ef4444'
        };
        return map[twColorClass] || '#3b82f6';
    }
});
