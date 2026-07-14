/**
 * MindGuard AI - Core Application Javascript
 * Features: Multi-section navigation, Form Validation, Fetch API integration,
 * Dynamic result updating, Theme switching (Dark/Light), Tooltips and interactive UI updates.
 */

document.addEventListener("DOMContentLoaded", () => {
    // --- Dark/Light Theme Switcher ---
    const themeToggleBtn = document.getElementById("themeToggle");
    const bodyElement = document.body;

    // Load persisted theme
    const cachedTheme = localStorage.getItem("theme");
    if (cachedTheme === "dark") {
        bodyElement.classList.add("dark-theme");
        bodyElement.classList.remove("light-theme");
        themeToggleBtn.innerHTML = '<i class="fa-solid fa-sun"></i>';
    } else {
        bodyElement.classList.add("light-theme");
        bodyElement.classList.remove("dark-theme");
        themeToggleBtn.innerHTML = '<i class="fa-solid fa-moon"></i>';
    }

    themeToggleBtn.addEventListener("click", () => {
        if (bodyElement.classList.contains("light-theme")) {
            bodyElement.classList.remove("light-theme");
            bodyElement.classList.add("dark-theme");
            themeToggleBtn.innerHTML = '<i class="fa-solid fa-sun"></i>';
            localStorage.setItem("theme", "dark");
        } else {
            bodyElement.classList.remove("dark-theme");
            bodyElement.classList.add("light-theme");
            themeToggleBtn.innerHTML = '<i class="fa-solid fa-moon"></i>';
            localStorage.setItem("theme", "light");
        }
    });

    // --- Mobile Menu Toggle ---
    const mobileNavToggle = document.querySelector(".mobile-nav-toggle");
    const navBar = document.getElementById("navBar");

    mobileNavToggle.addEventListener("click", () => {
        navBar.classList.toggle("mobile-active");
        const isExpanded = navBar.classList.contains("mobile-active");
        mobileNavToggle.innerHTML = isExpanded ? '<i class="fa-solid fa-xmark"></i>' : '<i class="fa-solid fa-bars"></i>';
    });

    // Close menu on click of nav-link (mobile view)
    const navLinks = document.querySelectorAll(".nav-link");
    navLinks.forEach(link => {
        link.addEventListener("click", (e) => {
            e.preventDefault();
            navBar.classList.remove("mobile-active");
            mobileNavToggle.innerHTML = '<i class="fa-solid fa-bars"></i>';
            
            // Smooth scroll to element
            const targetId = link.getAttribute("data-scroll") || link.getAttribute("href").substring(1);
            const targetElement = document.getElementById(targetId);
            if (targetElement) {
                // Update active link class
                navLinks.forEach(l => l.classList.remove("active"));
                link.classList.add("active");
                
                window.scrollTo({
                    top: targetElement.offsetTop - 80,
                    behavior: "smooth"
                });
            }
        });
    });

    // Highlight menu links on scroll
    window.addEventListener("scroll", () => {
        let scrollPos = window.scrollY + 100;
        const sections = ["hero", "features", "assessment", "about"];
        sections.forEach(secId => {
            const el = document.getElementById(secId);
            if (el && scrollPos >= el.offsetTop - 80 && scrollPos < el.offsetTop + el.offsetHeight) {
                navLinks.forEach(link => {
                    link.classList.remove("active");
                    if (link.getAttribute("data-scroll") === secId || link.getAttribute("href") === `#${secId}`) {
                        link.classList.add("active");
                    }
                });
            }
        });
    });

    // --- Multi-Step Form Logic ---
    const formSteps = document.querySelectorAll(".form-step-content");
    const progressSteps = document.querySelectorAll(".progress-step");
    const nextButtons = document.querySelectorAll(".next-step-btn");
    const prevButtons = document.querySelectorAll(".prev-step-btn");
    let currentStep = 1;

    // Range Slider Bubble value updates
    const rangeSliders = document.querySelectorAll('.range-wrapper input[type="range"]');
    rangeSliders.forEach(slider => {
        const bubble = document.getElementById(`${slider.id}-val`);
        slider.addEventListener("input", () => {
            bubble.textContent = slider.value;
        });
    });

    // Navigate to a step
    function goToStep(stepNum) {
        formSteps.forEach(step => {
            step.classList.remove("active");
            if (parseInt(step.getAttribute("data-step")) === stepNum) {
                step.classList.add("active");
            }
        });

        progressSteps.forEach(step => {
            const stepIndex = parseInt(step.getAttribute("data-step"));
            step.classList.remove("active", "completed");
            if (stepIndex === stepNum) {
                step.classList.add("active");
            } else if (stepIndex < stepNum) {
                step.classList.add("completed");
            }
        });
        
        currentStep = stepNum;
        
        // Scroll form container into view when changing steps
        const formContainer = document.querySelector(".form-container-card");
        window.scrollTo({
            top: formContainer.offsetTop - 100,
            behavior: "smooth"
        });
    }

    // Step Nav Button Handlers
    nextButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            if (validateStep(currentStep)) {
                goToStep(currentStep + 1);
            }
        });
    });

    prevButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            goToStep(currentStep - 1);
        });
    });

    // --- Form validation ---
    const healthForm = document.getElementById("healthForm");
    
    // Custom Field Constraints mapping
    const constraints = {
        gender: { required: true, type: "select" },
        age: { required: true, type: "number", min: 15, max: 100 },
        city: { required: true, type: "select" },
        profession: { required: true, type: "select" },
        degree: { required: true, type: "select" },
        
        academic_pressure: { required: true, type: "range" },
        work_pressure: { required: true, type: "range" },
        cgpa: { required: true, type: "number", min: 0.0, max: 10.0 },
        study_satisfaction: { required: true, type: "range" },
        job_satisfaction: { required: true, type: "range" },
        work_study_hours: { required: true, type: "number", min: 0, max: 24 },
        
        sleep_duration: { required: true, type: "select" },
        dietary_habits: { required: true, type: "select" },
        financial_stress: { required: true, type: "range" }
    };

    function validateStep(stepNum) {
        let isValid = true;
        
        // Get all inputs inside the current step container
        const currentStepContainer = document.querySelector(`.form-step-content[data-step="${stepNum}"]`);
        const inputs = currentStepContainer.querySelectorAll("input, select");
        
        inputs.forEach(input => {
            const name = input.name;
            const errorEl = document.getElementById(`error-${name}`);
            if (!errorEl) return;
            
            // Clear previous error message
            errorEl.textContent = "";
            input.classList.remove("input-error");
            
            const value = input.value.trim();
            const constraint = constraints[name];
            
            if (!constraint) return;

            // Handle Required validation
            if (constraint.required) {
                if (input.type === "radio") {
                    const checkedOption = currentStepContainer.querySelector(`input[name="${name}"]:checked`);
                    if (!checkedOption) {
                        errorEl.textContent = "Please select an option.";
                        isValid = false;
                        return;
                    }
                } else if (value === "") {
                    errorEl.textContent = "This field is required.";
                    input.classList.add("input-error");
                    isValid = false;
                    return;
                }
            }

            // Numeric check constraints
            if (constraint.type === "number" && value !== "") {
                const numVal = parseFloat(value);
                if (isNaN(numVal)) {
                    errorEl.textContent = "Must be a valid number.";
                    input.classList.add("input-error");
                    isValid = false;
                } else {
                    if (constraint.min !== undefined && numVal < constraint.min) {
                        errorEl.textContent = `Minimum value is ${constraint.min}.`;
                        input.classList.add("input-error");
                        isValid = false;
                    } else if (constraint.max !== undefined && numVal > constraint.max) {
                        errorEl.textContent = `Maximum value is ${constraint.max}.`;
                        input.classList.add("input-error");
                        isValid = false;
                    }
                }
            }
        });
        
        return isValid;
    }

    // --- Submit Prediction Handler ---
    const dashboardPanel = document.getElementById("dashboardPanel");
    const stateIdle = document.getElementById("stateIdle");
    const stateLoading = document.getElementById("stateLoading");
    const stateError = document.getElementById("stateError");
    const stateResult = document.getElementById("stateResult");
    
    // Result details elements
    const statusBadge = document.getElementById("statusBadge");
    const assessmentId = document.getElementById("assessmentId");
    const predictionText = document.getElementById("predictionText");
    const predictionDesc = document.getElementById("predictionDesc");
    const predictionCard = document.getElementById("predictionCard");
    const circlePercent = document.getElementById("circlePercent");
    const riskLevelText = document.getElementById("riskLevelText");
    const riskPointer = document.getElementById("riskPointer");
    const recommendationsList = document.getElementById("recommendationsList");
    const progressRingCircle = document.querySelector(".progress-ring__circle");

    // Circular progress radius details (r=40, circumference≈251.3)
    const radius = progressRingCircle.r.baseVal.value;
    const circumference = radius * 2 * Math.PI;
    progressRingCircle.style.strokeDasharray = `${circumference} ${circumference}`;

    function setCircleOffset(percent) {
        const offset = circumference - (percent / 100) * circumference;
        progressRingCircle.style.strokeDashoffset = offset;
    }

    function switchPanelState(stateName) {
        // Hide all states
        stateIdle.classList.remove("active");
        stateLoading.classList.remove("active");
        stateError.classList.remove("active");
        stateResult.classList.remove("active");

        // Show targets
        if (stateName === "idle") stateIdle.classList.add("active");
        else if (stateName === "loading") stateLoading.classList.add("active");
        else if (stateName === "error") stateError.classList.add("active");
        else if (stateName === "result") stateResult.classList.add("active");
    }

    healthForm.addEventListener("submit", (e) => {
        e.preventDefault();
        
        // Final validation check for step 3 before submitting
        if (!validateStep(3)) {
            return;
        }

        // Disable submit button and enter loading state
        const btnPredict = document.getElementById("btnPredict");
        btnPredict.disabled = true;
        switchPanelState("loading");

        // Collect form data
        const formData = new FormData(healthForm);
        const payload = {};
        
        // Basic mapping fields
        formData.forEach((value, key) => {
            payload[key] = value;
        });

        // Ensure radio buttons are caught
        const familyHistoryChecked = document.querySelector('input[name="family_history"]:checked');
        payload["family_history"] = familyHistoryChecked ? familyHistoryChecked.value : "no";

        const suicidalThoughtsChecked = document.querySelector('input[name="suicidal_thoughts"]:checked');
        payload["suicidal_thoughts"] = suicidalThoughtsChecked ? suicidalThoughtsChecked.value : "no";

        // Scroll dashboard panel into view on mobile
        window.scrollTo({
            top: dashboardPanel.offsetTop - 100,
            behavior: "smooth"
        });

        // Trigger POST fetch request
        fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => { throw new Error(err.details || err.error || "Inference failed") });
            }
            return response.json();
        })
        .then(data => {
            // Success: Update the UI Report
            updateResultsDashboard(data);
            
            // Wait slightly for a smooth transition from loading bar
            setTimeout(() => {
                switchPanelState("result");
                btnPredict.disabled = false;
            }, 600);
        })
        .catch(err => {
            console.error("Prediction failed:", err);
            document.getElementById("errorDetailsText").textContent = err.message || "An error occurred while compiling machine learning predictions. Please review inputs and resubmit.";
            switchPanelState("error");
            btnPredict.disabled = false;
        });
    });

    // --- Dynamic dashboard rendering ---
    function updateResultsDashboard(data) {
        // Generate a random Assessment ID for aesthetics
        const randId = "MGAI-" + Math.floor(100000 + Math.random() * 900000);
        assessmentId.textContent = randId;

        const isDepressed  = data.prediction === 1;
        const confidence   = data.probability;        // 0–100 float
        const riskLevel    = data.risk_level;         // "Low Risk" | "Medium Risk" | "High Risk" | "Critical Risk"
        const riskScore    = data.risk_score ?? 0;    // 0–100 integer
        const riskExpl     = data.risk_explanation ?? riskLevel;
        const summary      = data.summary ?? "";
        const recs         = data.recommendations || [];
        const posFactors   = data.pos_factors || [];
        const negFactors   = data.neg_factors || [];
        const recordId     = data.record_id;

        // 1. Diagnosis Header Card
        predictionText.textContent = isDepressed
            ? "Depression Risk Detected"
            : "No Depression Risk Detected";
        predictionDesc.textContent = isDepressed
            ? "Ensemble diagnostic pipelines indicate critical lifestyle, study stress, or sleep indicators correlating with clinical depression risk."
            : "Model analysis suggests healthy cognitive stress margins. Continue maintaining positive study balances and healthy routines.";

        if (isDepressed) {
            predictionCard.classList.add("depressed-theme");
        } else {
            predictionCard.classList.remove("depressed-theme");
        }

        // 2. Status Badge & Risk Meter pointer
        statusBadge.textContent = riskLevel;
        statusBadge.className = "status-badge";

        let pointerPosition = 10;
        const riskLevelEl  = document.getElementById("riskLevelText");
        const scoreNumEl   = document.getElementById("numericRiskScore");
        const scoreDescEl  = document.getElementById("riskExplanationText");

        if (riskLevel === "Low Risk") {
            statusBadge.classList.add("low-risk-badge");
            riskLevelEl.textContent = "Low";
            riskLevelEl.style.color = "var(--color-success)";
            if (scoreNumEl) scoreNumEl.style.color = "var(--color-success)";
            pointerPosition = 12;
        } else if (riskLevel === "Medium Risk" || riskLevel === "Moderate Risk") {
            statusBadge.classList.add("med-risk-badge");
            riskLevelEl.textContent = "Medium";
            riskLevelEl.style.color = "var(--color-warning)";
            if (scoreNumEl) scoreNumEl.style.color = "var(--color-warning)";
            pointerPosition = 50;
        } else if (riskLevel === "High Risk") {
            statusBadge.classList.add("high-risk-badge");
            riskLevelEl.textContent = "High";
            riskLevelEl.style.color = "var(--color-danger)";
            if (scoreNumEl) scoreNumEl.style.color = "var(--color-danger)";
            pointerPosition = 78;
        } else {
            // Critical
            statusBadge.classList.add("high-risk-badge");
            riskLevelEl.textContent = "Critical";
            riskLevelEl.style.color = "var(--color-danger)";
            if (scoreNumEl) scoreNumEl.style.color = "var(--color-danger)";
            pointerPosition = 95;
        }

        riskPointer.style.left = `${pointerPosition}%`;

        // 3. Circular confidence ring
        const formattedConf = parseFloat(confidence).toFixed(1);
        circlePercent.textContent = `${formattedConf}%`;
        setCircleOffset(confidence);

        // 4. AI Risk Score counter
        if (scoreNumEl) {
            animateCounter(scoreNumEl, 0, Math.round(riskScore), 900);
        }
        if (scoreDescEl) {
            scoreDescEl.textContent = riskExpl || riskLevel;
        }

        // 5. AI Clinical Summary
        const summaryEl = document.getElementById("resultSummary");
        if (summaryEl) {
            summaryEl.textContent = summary || "No summary available.";
        }

        // 6. Explainable AI – Positive (Risk-Increasing) Factors
        const posListEl = document.getElementById("posFactorsList");
        if (posListEl) {
            posListEl.innerHTML = "";
            if (posFactors.length === 0) {
                posListEl.innerHTML = "<li>No significant risk-increasing factors identified.</li>";
            } else {
                posFactors.forEach(f => {
                    const li = document.createElement("li");
                    li.textContent = formatFeatureName(f.feature ?? f);
                    posListEl.appendChild(li);
                });
            }
        }

        // 7. Explainable AI – Negative (Protective) Factors
        const negListEl = document.getElementById("negFactorsList");
        if (negListEl) {
            negListEl.innerHTML = "";
            if (negFactors.length === 0) {
                negListEl.innerHTML = "<li>No significant protective factors identified.</li>";
            } else {
                negFactors.forEach(f => {
                    const li = document.createElement("li");
                    li.textContent = formatFeatureName(f.feature ?? f);
                    negListEl.appendChild(li);
                });
            }
        }

        // 8. Recommendations List
        recommendationsList.innerHTML = "";
        if (recs.length === 0) {
            const item = document.createElement("div");
            item.className = "rec-card-item";
            item.innerHTML = `
                <div class="rec-icon-wrapper"><i class="fa-solid fa-circle-check"></i></div>
                <p>No immediate changes suggested. Continue prioritizing mental wellness, balanced nutrition, and regular sleep cycles.</p>
            `;
            recommendationsList.appendChild(item);
        } else {
            recs.forEach(rec => {
                const item = document.createElement("div");
                item.className = "rec-card-item";

                // Recommendations are dicts: {category, icon, text, urgency}
                // Support both dict format (from engine) and legacy plain strings
                let recText, iconClass, urgency;
                if (typeof rec === "object" && rec !== null) {
                    recText   = rec.text    || String(rec);
                    iconClass = rec.icon    || "fa-solid fa-circle-info";
                    urgency   = rec.urgency || "low";
                } else {
                    recText   = String(rec);
                    iconClass = "fa-solid fa-circle-info";
                    urgency   = "low";
                }

                const isCritical = urgency === "critical" ||
                    recText.toLowerCase().includes("critical") ||
                    recText.toLowerCase().includes("988") ||
                    recText.toLowerCase().includes("immediately");

                if (isCritical) item.classList.add("critical-rec");

                item.innerHTML = `
                    <div class="rec-icon-wrapper"><i class="${iconClass}"></i></div>
                    <p>${recText}</p>
                `;
                recommendationsList.appendChild(item);
            });
        }

        // 9. PDF Download button
        const pdfBtn = document.getElementById("btnDownloadPDF");
        if (pdfBtn && recordId) {
            pdfBtn.href = `/download_pdf/${recordId}`;
            pdfBtn.style.pointerEvents = "auto";
            pdfBtn.style.opacity = "1";
        }

        // 10. Load history panel after each prediction
        loadPredictionHistory();
    }

    // --- Utility: animate a numeric counter ---
    function animateCounter(el, from, to, duration) {
        const start = performance.now();
        function update(time) {
            const elapsed = time - start;
            const progress = Math.min(elapsed / duration, 1);
            el.textContent = Math.round(from + (to - from) * easeOut(progress));
            if (progress < 1) requestAnimationFrame(update);
        }
        requestAnimationFrame(update);
    }

    function easeOut(t) { return 1 - Math.pow(1 - t, 3); }

    // --- Utility: format feature names for display ---
    function formatFeatureName(name) {
        return String(name)
            .replace(/_/g, " ")
            .replace(/\b\w/g, c => c.toUpperCase());
    }

    // --- Fetch & render prediction history ---
    function loadPredictionHistory() {
        const historyList = document.getElementById("historyList");
        if (!historyList) return;

        fetch("/history")
            .then(r => r.json())
            .then(data => {
                historyList.innerHTML = "";
                const records = data.history || [];
                if (records.length === 0) {
                    historyList.innerHTML = '<p class="empty-history-text">No previous assessments found.</p>';
                    return;
                }
                records.forEach(rec => {
                    const card = buildHistoryCard(rec);
                    historyList.appendChild(card);
                });
            })
            .catch(() => {
                historyList.innerHTML = '<p class="empty-history-text">Failed to load history.</p>';
            });
    }

    function buildHistoryCard(rec) {
        const card = document.createElement("div");
        card.className = "history-card";
        card.setAttribute("data-id", rec.id);

        const label    = rec.prediction === 1 ? "Depression Risk" : "No Risk";
        const riskLvl  = rec.risk_level || "Unknown";
        const score    = rec.risk_score !== null ? `Score: ${rec.risk_score}` : "";
        const dateStr  = rec.timestamp ? new Date(rec.timestamp).toLocaleString() : "N/A";

        // colour-code the risk tag
        let tagClass = "";
        if (riskLvl.includes("Low")) tagClass = "style=\"background:rgba(16,185,129,.12);color:#10b981;\"";
        else if (riskLvl.includes("Medium") || riskLvl.includes("Moderate")) tagClass = "style=\"background:rgba(245,158,11,.12);color:#f59e0b;\"";
        else tagClass = "style=\"background:rgba(239,68,68,.12);color:#ef4444;\"";

        card.innerHTML = `
            <div class="history-card-info">
                <div class="history-card-title">${label}</div>
                <div class="history-card-meta">
                    <span class="risk-tag" ${tagClass}>${riskLvl}</span>
                    ${score ? `<span>${score}</span>` : ""}
                    <span>${dateStr}</span>
                </div>
            </div>
            <div class="history-card-actions">
                <a href="/download_pdf/${rec.id}" target="_blank" class="btn-hist-download" title="Download PDF Report">
                    <i class="fa-solid fa-file-pdf"></i>
                </a>
                <button class="btn-hist-delete" data-id="${rec.id}" title="Delete this record">
                    <i class="fa-solid fa-trash"></i>
                </button>
            </div>
        `;

        // Wire delete button
        card.querySelector(".btn-hist-delete").addEventListener("click", (e) => {
            const id = e.currentTarget.getAttribute("data-id");
            deleteHistoryRecord(id);
        });

        return card;
    }

    // --- Delete a single history record ---
    function deleteHistoryRecord(id) {
        fetch(`/history/delete/${id}`, { method: "POST" })
            .then(r => r.json())
            .then(() => loadPredictionHistory())
            .catch(err => console.error("Delete failed:", err));
    }

    // --- Clear all history records ---
    const btnClearHistory = document.getElementById("btnClearHistory");
    if (btnClearHistory) {
        btnClearHistory.addEventListener("click", () => {
            if (!confirm("Delete all prediction history? This cannot be undone.")) return;
            fetch("/history/delete", { method: "POST" })
                .then(r => r.json())
                .then(() => loadPredictionHistory())
                .catch(err => console.error("Clear all failed:", err));
        });
    }

    // --- Reset buttons ---
    const resetForm = () => {
        healthForm.reset();

        // Reset ranges bubble numbers
        rangeSliders.forEach(slider => {
            const bubble = document.getElementById(`${slider.id}-val`);
            if (bubble) bubble.textContent = slider.value;
        });

        // Remove error highlights
        const inputs = healthForm.querySelectorAll("input, select");
        inputs.forEach(input => {
            input.classList.remove("input-error");
            const err = document.getElementById(`error-${input.name}`);
            if (err) err.textContent = "";
        });

        // Reset step
        goToStep(1);
        switchPanelState("idle");
    };

    document.getElementById("btnResetForm").addEventListener("click", resetForm);
    document.getElementById("btnResetError").addEventListener("click", resetForm);

    // Load history on initial page load so existing records are visible
    loadPredictionHistory();

    // ─── Scroll Reveal (IntersectionObserver) ──────────────────────────
    // Feature cards, section headers, about blocks slide up gently as they
    // enter the viewport — one of the most powerful humanizing touches.
    const revealElements = document.querySelectorAll(
        ".feature-card, .section-header, .info-block, .card-quote, .stat-item"
    );

    revealElements.forEach((el, i) => {
        el.style.opacity = "0";
        el.style.transform = "translateY(28px)";
        el.style.transition = `opacity 0.65s cubic-bezier(0.16, 1, 0.3, 1) ${i * 0.08}s, transform 0.65s cubic-bezier(0.16, 1, 0.3, 1) ${i * 0.08}s`;
    });

    const revealObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.style.opacity = "1";
                entry.target.style.transform = "translateY(0)";
                revealObserver.unobserve(entry.target);
            }
        });
    }, { threshold: 0.12 });

    revealElements.forEach(el => revealObserver.observe(el));

    // ─── Dynamic Slider Track Fill ─────────────────────────────────────
    // Fills the left portion of each range input with the primary gradient
    // so users see live feedback as they drag — much more tactile and premium.
    function updateSliderTrack(slider) {
        const min  = parseFloat(slider.min)  || 0;
        const max  = parseFloat(slider.max)  || 100;
        const val  = parseFloat(slider.value);
        const pct  = ((val - min) / (max - min)) * 100;
        slider.style.background = `linear-gradient(to right, #3b82f6 0%, #8b5cf6 ${pct}%, rgba(255,255,255,0.25) ${pct}%)`;
    }

    rangeSliders.forEach(slider => {
        updateSliderTrack(slider);
        slider.addEventListener("input", () => updateSliderTrack(slider));
    });

    // ─── Header Shrink on Scroll ───────────────────────────────────────
    // The header subtly condenses its height when the user scrolls down,
    // saving vertical space and adding a polished, native-app feel.
    const appHeader = document.querySelector(".app-header");
    window.addEventListener("scroll", () => {
        if (window.scrollY > 60) {
            appHeader.style.height = "64px";
            appHeader.style.boxShadow = "0 2px 24px rgba(59, 130, 246, 0.08)";
        } else {
            appHeader.style.height = "80px";
            appHeader.style.boxShadow = "";
        }
    }, { passive: true });

    // ─── Cycling Loading Status Messages ──────────────────────────────
    // Instead of a static "Analyzing…" message, short status lines cycle
    // every 1.5 s giving the spinner a lively, conversational feel.
    const loadingMsgs = [
        "AI is analyzing your mental health profile…",
        "Running Gradient Boosting inference…",
        "Calculating composite risk score…",
        "Generating personalized recommendations…",
        "Building explainability report…",
        "Almost there — compiling your results…"
    ];

    let loadingMsgIndex = 0;
    let loadingInterval = null;

    function startLoadingCycle() {
        const loadingText = document.getElementById("loadingText");
        if (!loadingText) return;
        loadingMsgIndex = 0;
        loadingText.textContent = loadingMsgs[0];
        loadingInterval = setInterval(() => {
            loadingMsgIndex = (loadingMsgIndex + 1) % loadingMsgs.length;
            loadingText.style.opacity = "0";
            setTimeout(() => {
                loadingText.textContent = loadingMsgs[loadingMsgIndex];
                loadingText.style.opacity = "1";
            }, 250);
        }, 1500);
    }

    function stopLoadingCycle() {
        if (loadingInterval) {
            clearInterval(loadingInterval);
            loadingInterval = null;
        }
    }

    // Patch switchPanelState to trigger / stop the cycle automatically
    const _origSwitch = switchPanelState;
    window._patchedSwitchPanelState = function(state) {
        if (state === "loading") startLoadingCycle();
        else stopLoadingCycle();
        _origSwitch(state);
    };

    // ─── Smooth number counter animation helper ────────────────────────
    // Re-animates the hero stat numbers when they enter the viewport,
    // giving them a satisfying count-up effect on first view.
    const statNumbers = document.querySelectorAll(".stat-number");
    const statObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const el = entry.target;
                const target = el.textContent.replace(/[^0-9.]/g, "");
                const suffix = el.textContent.replace(/[0-9.]/g, "");
                if (!target) return;
                const end = parseFloat(target);
                const duration = 1200;
                const step = 16;
                const increment = end / (duration / step);
                let current = 0;
                const timer = setInterval(() => {
                    current = Math.min(current + increment, end);
                    el.textContent = (Number.isInteger(end) ? Math.round(current) : current.toFixed(1)) + suffix;
                    if (current >= end) clearInterval(timer);
                }, step);
                statObserver.unobserve(el);
            }
        });
    }, { threshold: 0.5 });

    statNumbers.forEach(el => statObserver.observe(el));

    // ─── Input focus glow ripple ───────────────────────────────────────
    // Adds a tiny animated ring on focus-in for number inputs to draw
    // the user's eye — a subtle but noticeable premium detail.
    document.querySelectorAll(".form-group input[type='number']").forEach(input => {
        input.addEventListener("focus", () => {
            input.style.transition = "box-shadow 0.3s cubic-bezier(0.16, 1, 0.3, 1), transform 0.3s cubic-bezier(0.16, 1, 0.3, 1)";
        });
    });

});
