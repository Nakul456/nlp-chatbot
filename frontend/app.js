// API base URL configuration
const API_URL = "http://127.0.0.1:8000/api";

// Client State
let activeEngine = "ml"; // default is machine learning classifier
let metricsChart = null;

// DOM Elements
const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const userInput = document.getElementById("userInput");
const activeModelBadge = document.getElementById("activeModelBadge");
const btnToggleML = document.getElementById("btnToggleML");
const btnToggleBaseline = document.getElementById("btnToggleBaseline");
const logsTableBody = document.getElementById("logsTableBody");
const retrainBtn = document.getElementById("retrainBtn");
const toast = document.getElementById("toast");

// Initialize on page load
window.addEventListener("DOMContentLoaded", () => {
    fetchMetrics();
    fetchLogs();
});

// Select NLP engine
function selectEngine(engine) {
    activeEngine = engine;
    
    if (engine === "ml") {
        btnToggleML.classList.add("active");
        btnToggleBaseline.classList.remove("active");
        activeModelBadge.innerHTML = `<i class="fa-solid fa-microchip"></i> ML Classifier`;
        activeModelBadge.classList.remove("baseline");
    } else {
        btnToggleBaseline.classList.add("active");
        btnToggleML.classList.remove("active");
        activeModelBadge.innerHTML = `<i class="fa-solid fa-font-awesome"></i> Baseline Match`;
        activeModelBadge.classList.add("baseline");
    }
}

// Handle Chat Message submission
async function handleChatSubmit(event) {
    if (event) event.preventDefault();
    
    const queryText = userInput.value.trim();
    if (!queryText) return;
    
    // 1. Render user message
    appendMessage(queryText, "user");
    userInput.value = "";
    
    // 2. Render typing indicator
    const typingIndicator = appendTypingIndicator();
    chatMessages.scrollTop = chatMessages.scrollHeight;
    
    try {
        // 3. Request API response
        const response = await fetch(`${API_URL}/chat`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: queryText,
                model_type: activeEngine
            })
        });
        
        // Remove typing indicator
        removeTypingIndicator(typingIndicator);
        
        if (!response.ok) {
            throw new Error("API call failed");
        }
        
        const data = await response.json();
        
        // 4. Render bot response with details
        appendMessage(data.response, "bot", {
            intent: data.intent,
            confidence: data.confidence,
            model: data.model
        });
        
        // 5. Update logs & query count
        fetchLogs();
        
    } catch (error) {
        console.error("Chat error:", error);
        removeTypingIndicator(typingIndicator);
        appendMessage("Sorry, I encountered an error communicating with the NLP server.", "bot");
    }
}

// Quick reply chip click handler
function sendQuickReply(text) {
    userInput.value = text;
    handleChatSubmit();
}

// Render message helper
function appendMessage(text, sender, meta = null) {
    const messageDiv = document.createElement("div");
    messageDiv.classList.add("message", sender);
    
    const contentDiv = document.createElement("div");
    contentDiv.classList.add("message-content");
    
    const p = document.createElement("p");
    p.textContent = text;
    contentDiv.appendChild(p);
    
    // Add NLP meta details if bot message contains classification parameters
    if (sender === "bot" && meta && meta.intent) {
        const intentPill = document.createElement("div");
        intentPill.classList.add("intent-pill");
        
        const confPct = Math.round(meta.confidence * 100);
        let iconClass = meta.model === "ml" ? "fa-microchip" : "fa-font-awesome";
        
        intentPill.innerHTML = `
            <i class="fa-solid ${iconClass}"></i> 
            <span>${meta.intent} (${confPct}%)</span>
        `;
        contentDiv.appendChild(intentPill);
    }
    
    messageDiv.appendChild(contentDiv);
    
    // Add Timestamp
    const timeSpan = document.createElement("span");
    timeSpan.classList.add("message-time");
    timeSpan.textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    messageDiv.appendChild(timeSpan);
    
    chatMessages.appendChild(messageDiv);
    
    // Scroll chat window to bottom
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Append Typing indicator
function appendTypingIndicator() {
    const messageDiv = document.createElement("div");
    messageDiv.classList.add("message", "bot", "indicator-container");
    
    const contentDiv = document.createElement("div");
    contentDiv.classList.add("message-content");
    
    const indicator = document.createElement("div");
    indicator.classList.add("typing-indicator");
    indicator.innerHTML = `
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
    `;
    
    contentDiv.appendChild(indicator);
    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);
    return messageDiv;
}

function removeTypingIndicator(indicatorElement) {
    if (indicatorElement && indicatorElement.parentNode) {
        indicatorElement.parentNode.removeChild(indicatorElement);
    }
}

// Fetch comparative evaluation metrics
async function fetchMetrics() {
    try {
        const response = await fetch(`${API_URL}/metrics`);
        if (!response.ok) throw new Error("Metrics retrieval failed");
        
        const data = await response.json();
        updateMetricsDashboard(data);
    } catch (error) {
        console.error("Error fetching metrics:", error);
    }
}

// Update dashboard elements and Chart
function updateMetricsDashboard(metrics) {
    const mlAcc = metrics.ml_model.accuracy;
    const baseAcc = metrics.baseline.accuracy;
    const boost = metrics.accuracy_improvement_pct;
    
    // Cards
    document.getElementById("mlAccuracy").textContent = `${Math.round(mlAcc * 100)}%`;
    document.getElementById("baselineAccuracy").textContent = `${Math.round(baseAcc * 100)}%`;
    
    const boostEl = document.getElementById("accuracyBoost");
    boostEl.textContent = `+${boost.toFixed(1)}%`;
    
    // Draw/Refresh Chart.js
    renderBenchmarkChart(metrics);
}

// Draw evaluation bar chart
function renderBenchmarkChart(metrics) {
    const ctx = document.getElementById("metricsChart").getContext("2d");
    
    const mlData = [
        metrics.ml_model.accuracy * 100,
        metrics.ml_model.precision * 100,
        metrics.ml_model.recall * 100,
        metrics.ml_model.f1_score * 100
    ];
    
    const baseData = [
        metrics.baseline.accuracy * 100,
        metrics.baseline.precision * 100,
        metrics.baseline.recall * 100,
        metrics.baseline.f1_score * 100
    ];
    
    if (metricsChart) {
        metricsChart.destroy();
    }
    
    metricsChart = new Chart(ctx, {
        type: "bar",
        data: {
            labels: ["Accuracy", "Precision", "Recall", "F1-Score"],
            datasets: [
                {
                    label: "ML Classifier (TF-IDF + LR)",
                    data: mlData,
                    backgroundColor: "rgba(99, 102, 241, 0.75)",
                    borderColor: "#6366f1",
                    borderWidth: 1.5,
                    borderRadius: 4
                },
                {
                    label: "Baseline (Keyword Match)",
                    data: baseData,
                    backgroundColor: "rgba(6, 182, 212, 0.7)",
                    borderColor: "#06b6d4",
                    borderWidth: 1.5,
                    borderRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: "#9ca3af",
                        font: {
                            family: "Inter",
                            size: 11
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: {
                        color: "rgba(255, 255, 255, 0.05)"
                    },
                    ticks: {
                        color: "#9ca3af",
                        font: {
                            family: "Inter",
                            size: 10
                        }
                    }
                },
                y: {
                    min: 0,
                    max: 100,
                    grid: {
                        color: "rgba(255, 255, 255, 0.05)"
                    },
                    ticks: {
                        color: "#9ca3af",
                        callback: function(value) { return value + "%"; },
                        font: {
                            family: "Inter",
                            size: 10
                        }
                    }
                }
            }
        }
    });
}

// Fetch conversion log list
async function fetchLogs() {
    try {
        const response = await fetch(`${API_URL}/logs`);
        if (!response.ok) throw new Error("Logs retrieval failed");
        
        const data = await response.json();
        renderLogsTable(data.logs);
    } catch (error) {
        console.error("Error fetching logs:", error);
    }
}

// Render log stream in table
function renderLogsTable(logs) {
    // Update count card
    document.getElementById("totalQueries").textContent = logs.length;
    
    if (logs.length === 0) {
        logsTableBody.innerHTML = `
            <tr class="empty-state">
                <td colspan="6">No API logs yet. Interact with the chatbot to see real-time NLP classification telemetry.</td>
            </tr>
        `;
        return;
    }
    
    // Sort logs descending (most recent first)
    const sortedLogs = [...logs].reverse();
    
    logsTableBody.innerHTML = sortedLogs.map(log => {
        const timeStr = new Date(log.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        const confPct = Math.round(log.confidence * 100);
        const modelLabel = log.model === "ml" ? "ML Engine" : "Baseline";
        
        return `
            <tr>
                <td style="color: var(--text-muted);">${timeStr}</td>
                <td><span class="log-model ${log.model}">${modelLabel}</span></td>
                <td style="max-width: 140px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${escapeHtml(log.query)}">${escapeHtml(log.query)}</td>
                <td><span class="tag-pill">${log.intent}</span></td>
                <td><span style="font-weight: 500; color: ${log.confidence < 0.45 ? 'var(--danger)' : 'var(--text-main)'}">${confPct}%</span></td>
                <td style="color: var(--text-muted);">${log.latency_ms} ms</td>
            </tr>
        `;
    }).join("");
}

// Trigger model training pipeline
async function retrainModel() {
    retrainBtn.classList.add("loading");
    retrainBtn.disabled = true;
    
    try {
        const response = await fetch(`${API_URL}/train`, {
            method: "POST"
        });
        
        if (!response.ok) throw new Error("Retraining failed");
        
        const data = await response.json();
        
        // Show success notification toast
        showToast("Model retrained and benchmark metrics refreshed!");
        
        // Refresh dashboard statistics
        updateMetricsDashboard(data.metrics);
        
    } catch (error) {
        console.error("Retrain error:", error);
        showToast("Failed to retrain ML model.", true);
    } finally {
        retrainBtn.classList.remove("loading");
        retrainBtn.disabled = false;
    }
}

// Clear conversation logs
async function clearLogs() {
    if (!confirm("Are you sure you want to clear the conversation log stream?")) return;
    
    try {
        const response = await fetch(`${API_URL}/logs/clear`, {
            method: "POST"
        });
        if (response.ok) {
            fetchLogs();
            showToast("Log stream cleared.");
        }
    } catch (error) {
        console.error("Error clearing logs:", error);
    }
}

// Show custom toast notification helper
function showToast(message, isError = false) {
    toast.textContent = message;
    toast.style.backgroundColor = isError ? "var(--danger)" : "var(--success)";
    toast.style.boxShadow = isError ? "0 4px 15px rgba(239, 68, 68, 0.3)" : "0 4px 15px rgba(16, 185, 129, 0.3)";
    toast.classList.add("show");
    
    setTimeout(() => {
        toast.classList.remove("show");
    }, 3000);
}

// Helper to escape HTML tags in log strings
function escapeHtml(text) {
    if (!text) return "";
    return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}
