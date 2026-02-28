/* ==========================================================================
   Real-Time Activity Recognition — Frontend Logic
   ========================================================================== */

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const elements = {
        videoFeed: document.getElementById('video-feed'),
        noFeedOverlay: document.getElementById('no-feed-overlay'),
        streamBadge: document.getElementById('stream-badge'),
        modelBadge: document.getElementById('model-badge'),
        fpsBadge: document.getElementById('fps-badge'),
        currentActivity: document.getElementById('current-activity'),
        confidenceBar: document.getElementById('confidence-bar'),
        confidenceValue: document.getElementById('confidence-value'),

        activitySelect: document.getElementById('activity-select'),
        btnStartRecording: document.getElementById('btn-start-recording'),
        btnStopRecording: document.getElementById('btn-stop-recording'),
        recordingStatus: document.getElementById('recording-status'),
        sampleCount: document.getElementById('sample-count'),
        datasetStats: document.getElementById('dataset-stats-content'),
        btnRefreshStats: document.getElementById('btn-refresh-stats'),
        btnClearData: document.getElementById('btn-clear-data'),

        modelTypeSelect: document.getElementById('model-type-select'),
        btnTrain: document.getElementById('btn-train'),
        trainingStatus: document.getElementById('training-status'),
        trainingResult: document.getElementById('training-result'),

        activityLog: document.getElementById('activity-log'),
        btnClearLog: document.getElementById('btn-clear-log')
    };

    let statusInterval = null;
    let lastActivity = null;

    // --- Core Functions ---

    /**
     * Fetch status from API and update UI
     */
    async function updateStatus() {
        try {
            const response = await fetch('/api/status');
            const data = await response.json();

            // Update badges
            if (data.active) {
                elements.streamBadge.className = 'badge badge-active';
                elements.streamBadge.textContent = 'Stream Active';
                elements.noFeedOverlay.style.display = 'none';
            } else {
                elements.streamBadge.className = 'badge badge-inactive';
                elements.streamBadge.textContent = 'Stream Off';
                elements.noFeedOverlay.style.display = 'flex';
            }

            if (data.model_loaded) {
                elements.modelBadge.className = 'badge badge-neutral';
                elements.modelBadge.textContent = 'Model Ready';
            } else {
                elements.modelBadge.className = 'badge badge-inactive';
                elements.modelBadge.textContent = 'No Model';
            }

            elements.fpsBadge.textContent = `${Math.round(data.fps || 0)} FPS`;

            // Update Activity Display
            elements.currentActivity.textContent = data.activity || 'Detecting...';
            const confPercent = Math.round((data.confidence || 0) * 100);
            elements.confidenceBar.style.width = `${confPercent}%`;
            elements.confidenceValue.textContent = `${confPercent}%`;

            // Add to log if activity changed and has high confidence
            if (data.activity && data.activity !== lastActivity && data.confidence > 0.7) {
                addLogEntry(data.activity, data.confidence);
                lastActivity = data.activity;
            }

            // Update Recording State
            if (data.recording) {
                elements.recordingStatus.className = 'recording-active';
                elements.recordingStatus.textContent = `Recording: ${data.recording_label}`;
                elements.btnStartRecording.disabled = true;
                elements.btnStopRecording.disabled = false;
            } else {
                elements.recordingStatus.className = 'recording-inactive';
                elements.recordingStatus.textContent = 'Not recording';
                elements.btnStartRecording.disabled = false;
                elements.btnStopRecording.disabled = true;
            }
            elements.sampleCount.textContent = `Samples: ${data.samples_collected || 0}`;

        } catch (error) {
            console.error('Status fetch error:', error);
        }
    }

    /**
     * Add an entry to the activity log
     */
    function addLogEntry(activity, confidence) {
        const entry = document.createElement('div');
        entry.className = 'log-entry';

        const time = new Date().toLocaleTimeString();
        const confText = `${Math.round(confidence * 100)}%`;

        entry.innerHTML = `
            <span class="log-time">${time}</span>
            <span class="log-activity">${activity.charAt(0).toUpperCase() + activity.slice(1)}</span>
            <span class="log-confidence">${confText}</span>
        `;

        if (elements.activityLog.querySelector('.muted')) {
            elements.activityLog.innerHTML = '';
        }

        elements.activityLog.prepend(entry);
    }

    /**
     * Fetch dataset stats
     */
    async function refreshStats() {
        try {
            const response = await fetch('/api/dataset_stats');
            const stats = await response.json();

            if (Object.keys(stats).length === 0) {
                elements.datasetStats.innerHTML = '<p class="muted">No data collected yet.</p>';
                return;
            }

            elements.datasetStats.innerHTML = '';
            for (const [label, count] of Object.entries(stats)) {
                const row = document.createElement('div');
                row.className = 'stat-row';
                row.innerHTML = `
                    <span class="stat-label">${label}</span>
                    <span class="stat-value">${count}</span>
                `;
                elements.datasetStats.appendChild(row);
            }
        } catch (error) {
            console.error('Stats fetch error:', error);
        }
    }

    /**
     * Check training status
     */
    async function checkTraining() {
        try {
            const response = await fetch('/api/training_status');
            const data = await response.json();

            if (data.is_training) {
                elements.trainingStatus.style.display = 'flex';
                elements.btnTrain.disabled = true;
                elements.trainingResult.style.display = 'none';
            } else {
                elements.trainingStatus.style.display = 'none';
                elements.btnTrain.disabled = false;

                if (data.result) {
                    elements.trainingResult.style.display = 'block';
                    if (data.result.success) {
                        elements.trainingResult.className = 'training-result success';
                        elements.trainingResult.innerHTML = `
                            <strong>Training Successful!</strong><br>
                            Model: ${data.result.model_type}<br>
                            Accuracy: ${(data.result.accuracy * 100).toFixed(1)}%
                        `;
                    } else {
                        elements.trainingResult.className = 'training-result error';
                        elements.trainingResult.textContent = `Error: ${data.result.error || 'Training failed'}`;
                    }
                }
            }
        } catch (error) {
            console.error('Training status error:', error);
        }
    }

    // --- Event Listeners ---

    elements.btnStartRecording.addEventListener('click', async () => {
        const label = elements.activitySelect.value;
        try {
            const response = await fetch('/api/start_recording', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ label })
            });
            const data = await response.json();
            if (!data.success) alert(data.error);
        } catch (error) {
            console.error('Start recording error:', error);
        }
    });

    elements.btnStopRecording.addEventListener('click', async () => {
        try {
            const response = await fetch('/api/stop_recording', { method: 'POST' });
            const data = await response.json();
            if (data.success) {
                refreshStats();
            }
        } catch (error) {
            console.error('Stop recording error:', error);
        }
    });

    elements.btnClearData.addEventListener('click', async () => {
        if (!confirm('Are you sure you want to delete all collected data?')) return;
        try {
            const response = await fetch('/api/clear_data', { method: 'POST' });
            const data = await response.json();
            if (data.success) refreshStats();
        } catch (error) {
            console.error('Clear data error:', error);
        }
    });

    elements.btnTrain.addEventListener('click', async () => {
        const model_type = elements.modelTypeSelect.value;
        try {
            const response = await fetch('/api/train', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model_type })
            });
            const data = await response.json();
            if (data.success) {
                checkTraining();
            } else {
                alert(data.error);
            }
        } catch (error) {
            console.error('Train error:', error);
        }
    });

    elements.btnRefreshStats.addEventListener('click', refreshStats);

    elements.btnClearLog.addEventListener('click', () => {
        elements.activityLog.innerHTML = '<p class="muted">Activity events will appear here...</p>';
        lastActivity = null;
    });

    // --- Initialization ---

    // Initial status fetch
    updateStatus();
    refreshStats();
    checkTraining();

    // Start polling status
    statusInterval = setInterval(updateStatus, 100); // 10 FPS poll for status
    setInterval(checkTraining, 2000);   // Check training every 2s
});
