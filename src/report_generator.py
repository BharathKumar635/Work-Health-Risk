"""
AI-Powered Student Mental Health Risk Assessment System
Report Generator & Explainable AI Module

This module implements the calculation of the Mental Health Risk Score (0-100),
Explainable AI (mapping model pipeline importances back to original features),
dynamic AI summary generation, and professional PDF report compilation.
"""

import os
import time
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ReportLab imports for PDF generation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

logger = logging.getLogger("MentalHealthAI.ReportGenerator")

class ReportGenerator:
    """Calculates risk ratings, extracts feature explainability, and compiles professional PDF reports."""

    @staticmethod
    def calculate_risk_score(inputs, probability):
        """
        Calculate a Mental Health Risk Score between 0 and 100.
        Formula utilizes weighted sub-scores:
        - ML Prediction Probability: 50%
        - Stress Indicators (Academic, Work, Financial): 20%
        - Lifestyle Factors (Sleep, Diet, Work/Study Hours): 15%
        - Environment & Satisfaction Factors (CGPA, Course Satisfaction): 15%
        """
        try:
            # 1. Base Model Probability Sub-score (0 to 100)
            prob_score = float(probability)

            # 2. Stress Indicators Sub-score (Academic, Work, Financial Stress)
            academic_press = float(inputs.get("Academic Pressure", 0))  # 0-5
            work_press = float(inputs.get("Work Pressure", 0))          # 0-5
            financial_stress = float(inputs.get("Financial Stress", 1))  # 1-5
            # Max possible = 5 + 5 + 5 = 15. Scale to 100.
            stress_score = ((academic_press + work_press + (financial_stress - 1)) / 14.0) * 100.0

            # 3. Lifestyle Indicators Sub-score (Sleep, Diet, Hours)
            sleep = str(inputs.get("Sleep Duration", "")).strip().lower()
            diet = str(inputs.get("Dietary Habits", "")).strip().lower()
            hours = float(inputs.get("Work/Study Hours", 8))
            
            sleep_penalty = 35 if sleep == "less than 5 hours" else (20 if sleep == "5-6 hours" else 0)
            diet_penalty = 25 if diet == "unhealthy" else (10 if diet == "moderate" else 0)
            hours_penalty = 40 if hours > 12 else (20 if hours > 10 else 0)
            # Max possible = 35 + 25 + 40 = 100
            lifestyle_score = sleep_penalty + diet_penalty + hours_penalty

            # 4. Satisfaction & CGPA Sub-score
            cgpa = float(inputs.get("CGPA", 7.0))
            study_sat = float(inputs.get("Study Satisfaction", 5))  # 0-5
            
            cgpa_penalty = max(0.0, (10.0 - cgpa) * 10.0)  # Low CGPA increases pressure (Max 100)
            satisfaction_penalty = ((5.0 - study_sat) / 5.0) * 100.0  # Max 100
            academic_score = (cgpa_penalty + satisfaction_penalty) / 2.0

            # 5. Composite Weighted Risk Score calculation
            risk_score = (
                (0.50 * prob_score) +
                (0.20 * stress_score) +
                (0.15 * lifestyle_score) +
                (0.15 * academic_score)
            )
            
            # Bound risk score between 0 and 100
            risk_score = max(0.0, min(100.0, risk_score))

            # Determine Risk Level
            if risk_score <= 30.0:
                level = "Low Risk"
                explanation = "Your assessment indicates low stress levels and healthy lifestyle habits. Continue maintaining positive study balances."
            elif risk_score <= 60.0:
                level = "Moderate Risk"
                explanation = "Your assessment indicates moderate stress levels. Key indicators such as academic pressure or sleep deprivation are present but manageable."
            elif risk_score <= 85.0:
                level = "High Risk"
                explanation = "Your assessment indicates high stress levels. Active lifestyle stressors are significantly impacting emotional stability. Consider seeking support."
            else:
                level = "Critical Risk"
                explanation = "Your assessment indicates critical risk. Multiple high-impact stress indicators are present. Immediate professional support and review are recommended."

            logger.info(f"Risk Score compiled: {risk_score:.2f} ({level})")
            return round(risk_score, 1), level, explanation
            
        except Exception as e:
            logger.error(f"Error calculating risk score: {str(e)}", exc_info=True)
            return 50.0, "Moderate Risk", "Unable to calculate exact score. Standard thresholds apply."

    @staticmethod
    def explain_prediction(model_pipeline, inputs, prediction, probability):
        """
        Explain the model's prediction:
        1. Extract global feature importances from best_model pipeline.
        2. Aggregate 111 preprocessed feature importances back to original 16 features.
        3. Identify local positive (risk-increasing) and negative (protective) factors.
        4. Save visualization to reports/explainability/.
        """
        try:
            # Create output directories
            explain_dir = os.path.join("reports", "explainability")
            if not os.path.exists(explain_dir):
                os.makedirs(explain_dir)

            # Retrieve pipeline components
            preprocessor = model_pipeline.named_steps["preprocessor"]
            classifier = model_pipeline.named_steps["classifier"]

            # 1. Get raw preprocessed feature names and model importances
            preprocessed_feature_names = preprocessor.get_feature_names_out()
            
            if hasattr(classifier, "feature_importances_"):
                raw_importances = classifier.feature_importances_
            elif hasattr(classifier, "coef_"):
                raw_importances = np.abs(classifier.coef_[0])
            else:
                # Fallback to uniform mapping if model does not expose coefficients/importance
                raw_importances = np.ones(len(preprocessed_feature_names)) / len(preprocessed_feature_names)

            # 2. Map preprocessed OHE feature importances back to the original 16 feature headers
            original_features = [
                "Age", "Academic Pressure", "Work Pressure", "CGPA", 
                "Study Satisfaction", "Job Satisfaction", "Sleep Duration", 
                "Dietary Habits", "Degree", "Have you ever had suicidal thoughts ?", 
                "Work/Study Hours", "Financial Stress", "Family History of Mental Illness",
                "Gender", "City", "Profession"
            ]

            aggregated_importances = {feat: 0.0 for feat in original_features}

            for name, imp in zip(preprocessed_feature_names, raw_importances):
                # Standard preprocessor output columns: "num__Age", "cat__Gender_male"
                cleaned_name = name.replace("num__", "").replace("cat__", "")
                
                # Identify which original feature this mapped column belongs to
                matched = False
                for orig_feat in original_features:
                    # Match exact name prefix (e.g. "Gender_" in "cat__Gender_male" or exact "Age" in "num__Age")
                    if cleaned_name == orig_feat or cleaned_name.startswith(orig_feat + "_"):
                        aggregated_importances[orig_feat] += imp
                        matched = True
                        break
                
                if not matched:
                    # Generic substring search fallback
                    for orig_feat in original_features:
                        if orig_feat in cleaned_name:
                            aggregated_importances[orig_feat] += imp
                            break

            # Convert to sorted list of feature importances
            sorted_imp = sorted(aggregated_importances.items(), key=lambda x: x[1], reverse=True)
            top_10 = sorted_imp[:10]

            # 3. Local explanations (Positive / Negative factors for this specific user)
            pos_factors = []  # Factors contributing to depression risk
            neg_factors = []  # Protective factors reducing depression risk

            # Sleep
            sleep = str(inputs.get("Sleep Duration", "")).strip().lower()
            if sleep in ["less than 5 hours", "5-6 hours"]:
                pos_factors.append(f"Reduced sleep duration ({sleep})")
            elif sleep == "7-8 hours":
                neg_factors.append("Healthy sleep schedule (7-8 hours)")

            # Academic / Work pressure
            acad_press = float(inputs.get("Academic Pressure", 0))
            if acad_press >= 4:
                pos_factors.append(f"High academic pressure (level {acad_press})")
            elif acad_press <= 2:
                neg_factors.append("Low academic pressure")

            work_press = float(inputs.get("Work Pressure", 0))
            if work_press >= 4:
                pos_factors.append(f"High occupational pressure (level {work_press})")
            elif work_press == 0:
                neg_factors.append("No active job-related pressure")

            # CGPA & Satisfaction
            cgpa = float(inputs.get("CGPA", 7.0))
            if cgpa < 6.5:
                pos_factors.append(f"Low academic performance (CGPA: {cgpa})")
            elif cgpa >= 8.5:
                neg_factors.append("Strong academic performance (CGPA > 8.5)")

            study_sat = float(inputs.get("Study Satisfaction", 5))
            if study_sat <= 2:
                pos_factors.append(f"Low study satisfaction (level {study_sat})")
            elif study_sat >= 4:
                neg_factors.append("High satisfaction with studies")

            # Financial stress
            fin_stress = float(inputs.get("Financial Stress", 1))
            if fin_stress >= 4:
                pos_factors.append(f"High financial stress (level {fin_stress})")
            elif fin_stress <= 2:
                neg_factors.append("Stable financial comfort")

            # Suicidal Thoughts & Family History
            suicide = str(inputs.get("Have you ever had suicidal thoughts ?", "")).strip().lower()
            if suicide == "yes":
                pos_factors.append("Presence of suicidal ideation")
            else:
                neg_factors.append("Absence of suicidal thoughts")

            fam_history = str(inputs.get("Family History of Mental Illness", "")).strip().lower()
            if fam_history == "yes":
                pos_factors.append("Family history of mental illness")

            # Hours
            hours = float(inputs.get("Work/Study Hours", 8))
            if hours > 10:
                pos_factors.append(f"Excessive daily study/work load ({hours} hours)")
            elif hours <= 8:
                neg_factors.append("Balanced study/work hours")

            # 4. Generate local feature importance chart
            plt.figure(figsize=(8, 4.5))
            top_features = [x[0] for x in top_10]
            top_scores = [x[1] for x in top_10]
            
            # Normalize scores to sum to 100 for visual clarity
            sum_scores = sum(top_scores) if sum(top_scores) > 0 else 1.0
            top_pct_scores = [(s / sum_scores) * 100.0 for s in top_scores]

            sns.barplot(
                x=top_pct_scores,
                y=top_features,
                palette="Blues_r",
                hue=top_features,
                legend=False
            )
            plt.title("Model Decision Drivers (Relative Weight %)", fontsize=11, fontweight="bold", color="#1e293b")
            plt.xlabel("Impact Contribution (%)", fontsize=9)
            plt.ylabel("", fontsize=9)
            plt.tick_params(labelsize=8)
            plt.tight_layout()

            # Save chart with unique name to prevent collisions
            chart_filename = f"explainability_{int(time.time())}.png"
            chart_path = os.path.join(explain_dir, chart_filename)
            plt.savefig(chart_path, dpi=150)
            plt.close()
            
            logger.info(f"Saved local explainability chart to {chart_path}")
            return top_10, pos_factors, neg_factors, chart_path

        except Exception as e:
            logger.error(f"Failed to extract prediction explainability: {str(e)}", exc_info=True)
            return [], [], [], None

    @staticmethod
    def generate_ai_summary(inputs, probability, risk_score, risk_level):
        """
        Compile a cohesive, professional 50 to 120 words summary based on risk scores
        and key stress triggers.
        """
        sleep = str(inputs.get("Sleep Duration", "")).strip().lower()
        acad_press = float(inputs.get("Academic Pressure", 0))
        fin_stress = float(inputs.get("Financial Stress", 1))
        hours = float(inputs.get("Work/Study Hours", 8))
        suicidal = str(inputs.get("Have you ever had suicidal thoughts ?", "")).strip().lower()

        # Identify primary drivers for report template
        triggers = []
        if sleep in ["less than 5 hours", "5-6 hours"]:
            triggers.append("reduced sleep duration")
        if acad_press >= 4:
            triggers.append("high academic pressure")
        if fin_stress >= 4:
            triggers.append("elevated financial strain")
        if hours > 10:
            triggers.append("excessive study/work hours")

        trigger_text = ""
        if len(triggers) > 1:
            trigger_text = ", primarily driven by " + ", ".join(triggers[:-1]) + ", and " + triggers[-1]
        elif len(triggers) == 1:
            trigger_text = ", primarily driven by " + triggers[0]

        # Template sentences
        if risk_level == "Low Risk":
            summary = (
                f"Your mental health assessment indicates a Low Risk profile (Risk Score: {risk_score}/100) with a prediction confidence of {probability:.1f}%. "
                f"Your current lifestyle parameters show healthy margins. There are no critical stress indicators detected, and your lifestyle factors support "
                f"excellent psychological balance. Continue maintaining your positive routine, healthy sleep, and active social engagements."
            )
        elif risk_level == "Moderate Risk":
            summary = (
                f"Your mental health assessment indicates a Moderate Risk profile (Risk Score: {risk_score}/100) with a model prediction confidence of {probability:.1f}%{trigger_text}. "
                f"While you show strong coping mechanisms in certain areas, addressing these lifestyle stressors early will prevent cognitive fatigue. "
                f"We recommend adopting structured study breaks and setting consistent sleeping blocks."
            )
        elif risk_level == "High Risk":
            summary = (
                f"Your mental health assessment indicates a High Risk profile (Risk Score: {risk_score}/100) with a model confidence of {probability:.1f}%{trigger_text}. "
                f"The ensemble ML model detects significant vulnerability patterns in your routine. Incorporating mental health support and counseling check-ins "
                f"is highly recommended. Prioritizing workload reduction and rest will help stabilize these risk vectors."
            )
        else:
            suicide_warn = " Active suicidal ideation has been flagged; seeking immediate professional crisis intervention is critical." if suicidal == "yes" else ""
            summary = (
                f"Your mental health assessment indicates a Critical Risk profile (Risk Score: {risk_score}/100) with a model confidence of {probability:.1f}%{trigger_text}. "
                f"Multiple core stressors are concurrently impacting your psychological health.{suicide_warn} We strongly advise consulting a qualified clinician or university counselor "
                f"immediately to build a safety and recovery plan."
            )

        # Word count check and trim/pad
        words = summary.split()
        if len(words) < 50:
            summary += " Remember that tracking your wellbeing regularly helps maintain mental health stability."
        elif len(words) > 120:
            summary = " ".join(words[:115]) + "..."
            
        return summary

    @staticmethod
    def generate_pdf_report(data):
        """
        Generate a professional clinical/corporate PDF report.
        Args:
            data (dict): Report data fields.
        Returns:
            str: Path to generated PDF file.
        """
        try:
            # Create folder
            report_dir = os.path.join("reports", "generated_reports")
            if not os.path.exists(report_dir):
                os.makedirs(report_dir)

            # Output filename
            filename = f"mental_health_report_{int(time.time())}.pdf"
            pdf_path = os.path.join(report_dir, filename)

            # Doc templates
            doc = SimpleDocTemplate(
                pdf_path,
                pagesize=letter,
                rightMargin=40,
                leftMargin=40,
                topMargin=40,
                bottomMargin=40
            )

            # Core styles
            styles = getSampleStyleSheet()
            
            # Custom text styles
            title_style = ParagraphStyle(
                'DocTitle',
                parent=styles['Normal'],
                fontName='Helvetica-Bold',
                fontSize=22,
                leading=26,
                textColor=colors.HexColor('#1e3a8a'), # Indigo
                spaceAfter=15
            )
            
            h2_style = ParagraphStyle(
                'SectionHeader',
                parent=styles['Heading2'],
                fontName='Helvetica-Bold',
                fontSize=14,
                leading=18,
                textColor=colors.HexColor('#0f172a'),
                spaceBefore=12,
                spaceAfter=8,
                keepWithNext=True
            )
            
            body_style = ParagraphStyle(
                'ReportBody',
                parent=styles['BodyText'],
                fontName='Helvetica',
                fontSize=10,
                leading=14,
                textColor=colors.HexColor('#334155')
            )
            
            bold_label_style = ParagraphStyle(
                'BoldLabel',
                parent=styles['Normal'],
                fontName='Helvetica-Bold',
                fontSize=10,
                leading=14,
                textColor=colors.HexColor('#0f172a')
            )

            disclaimer_style = ParagraphStyle(
                'DisclaimerText',
                parent=styles['Normal'],
                fontName='Helvetica-Oblique',
                fontSize=8,
                leading=11,
                textColor=colors.HexColor('#ef4444')
            )

            story = []

            # Header Layout (Title and branding)
            story.append(Paragraph("MindGuard AI Assessment", title_style))
            story.append(Paragraph(f"<b>Assessment Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", body_style))
            story.append(Spacer(1, 15))

            # Table 1: Summary Risk Cards
            risk_bg = '#f1f5f9'
            risk_level = data.get('risk_level', 'Low Risk')
            if risk_level == 'Low Risk':
                risk_color = '#10b981' # Green
            elif risk_level == 'Moderate Risk':
                risk_color = '#f59e0b' # Yellow
            elif risk_level == 'High Risk':
                risk_color = '#ef4444' # Red
            else:
                risk_color = '#b91c1c' # Dark Red

            score_summary_data = [
                [
                    Paragraph("<b>Diagnostic Status</b>", bold_label_style),
                    Paragraph("<b>Model Confidence</b>", bold_label_style),
                    Paragraph("<b>AI Risk Score</b>", bold_label_style)
                ],
                [
                    Paragraph(f"<font color='{risk_color}'><b>{risk_level}</b></font><br/>{data.get('prediction_text', 'Not Depressed')}", body_style),
                    Paragraph(f"<b>{data.get('probability', 0.0)}%</b>", body_style),
                    Paragraph(f"<b>{data.get('risk_score', 0)}/100</b>", body_style)
                ]
            ]
            
            t1 = Table(score_summary_data, colWidths=[180, 180, 172])
            t1.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), colors.HexColor(risk_bg)),
                ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
                ('ALIGN', (0,0), (-1,-1), 'LEFT'),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('BOTTOMPADDING', (0,0), (-1,-1), 12),
                ('TOPPADDING', (0,0), (-1,-1), 12),
                ('LEFTPADDING', (0,0), (-1,-1), 12),
                ('RIGHTPADDING', (0,0), (-1,-1), 12),
            ]))
            story.append(t1)
            story.append(Spacer(1, 15))

            # Section: AI Summary
            story.append(Paragraph("AI Clinical Summary", h2_style))
            story.append(Paragraph(data.get('summary', ''), body_style))
            story.append(Spacer(1, 15))

            # Section: Local Explainability & Feature chart
            explain_story = []
            explain_story.append(Paragraph("Explainable AI (Decision Drivers)", h2_style))
            
            # Local Positive/Negative factors
            pos = data.get("pos_factors", [])
            neg = data.get("neg_factors", [])
            
            factors_text = ""
            if pos:
                factors_text += "<b>Risk-Increasing Factors:</b><br/>" + "<br/>".join([f"• {f}" for f in pos]) + "<br/><br/>"
            if neg:
                factors_text += "<b>Protective Lifestyle Factors:</b><br/>" + "<br/>".join([f"• {f}" for f in neg])

            explain_table_data = [
                [
                    Paragraph(factors_text if factors_text else "No significant anomalies detected.", body_style),
                ]
            ]
            
            # Add explainability chart image if present
            chart_path = data.get("chart_path")
            if chart_path and os.path.exists(chart_path):
                # Put factors text on left, and chart image on right
                explain_table_data = [
                    [
                        Paragraph(factors_text, body_style),
                        Image(chart_path, width=240, height=135)
                    ]
                ]
                t_explain = Table(explain_table_data, colWidths=[280, 252])
            else:
                t_explain = Table(explain_table_data, colWidths=[532])

            t_explain.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ]))
            explain_story.append(t_explain)
            story.append(KeepTogether(explain_story))
            story.append(Spacer(1, 15))

            # Section: Recommendations
            recs_story = []
            recs_story.append(Paragraph("Personalized AI Recommendations", h2_style))
            
            recs = data.get("recommendations", [])
            rec_rows = []
            for r in recs:
                # Recommendations are plain strings from RecommendationEngine
                if isinstance(r, dict):
                    rec_text = r.get("text", str(r))
                    urgency  = r.get("urgency", "low")
                    cat      = r.get("category", "Wellness")
                    color_tag = "red" if urgency == "critical" else ("orange" if urgency == "high" else "blue")
                    row_html = f"<b>[{cat}]</b> <font color='{color_tag}'>({urgency.upper()})</font> {rec_text}"
                else:
                    rec_text  = str(r)
                    # Auto-detect critical recommendations for colour coding
                    is_critical = any(k in rec_text.lower() for k in ["critical", "988", "immediately", "crisis"])
                    color_tag = "red" if is_critical else "blue"
                    bullet = "⚠" if is_critical else "•"
                    row_html = f"<font color='{color_tag}'><b>{bullet}</b></font> {rec_text}"

                rec_rows.append([Paragraph(row_html, body_style)])

            if not rec_rows:
                rec_rows.append([Paragraph("No specific stressors detected. Continue with your general wellbeing routines.", body_style)])

            t_recs = Table(rec_rows, colWidths=[532])
            t_recs.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
                ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
                ('ALIGN', (0,0), (-1,-1), 'LEFT'),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('BOTTOMPADDING', (0,0), (-1,-1), 8),
                ('TOPPADDING', (0,0), (-1,-1), 8),
                ('LEFTPADDING', (0,0), (-1,-1), 10),
                ('RIGHTPADDING', (0,0), (-1,-1), 10),
            ]))
            recs_story.append(t_recs)
            story.append(KeepTogether(recs_story))
            story.append(Spacer(1, 20))

            # Disclaimer & Footer Info
            footer_story = []
            footer_story.append(Paragraph("<b>Clinical & Medical Disclaimer:</b>", ParagraphStyle('DiscLabel', parent=bold_label_style, fontSize=8, leading=10, textColor=colors.HexColor('#ef4444'))))
            footer_story.append(Paragraph(
                "This report is generated by an automated Machine Learning pipeline and is intended solely for screening and educational purposes. "
                "It does not constitute medical advice, clinical diagnosis, or therapeutic treatment. If you are experiencing psychological distress, "
                "anxiety, or crisis, please contact your university health office, a qualified counselor, or the Emergency Response helpline (e.g. 988) immediately.",
                disclaimer_style
            ))
            footer_story.append(Spacer(1, 10))
            footer_story.append(Paragraph("Developed by Senior AI & Full-Stack Engineers. Powered by MindGuard AI Decision Engines.", ParagraphStyle('Foot', parent=body_style, fontSize=7, textColor=colors.HexColor('#94a3b8'))))
            
            story.append(KeepTogether(footer_story))

            # Build PDF
            doc.build(story)
            logger.info(f"PDF Report generated successfully at {pdf_path}")
            return pdf_path

        except Exception as e:
            logger.error(f"Error compiling PDF report: {str(e)}", exc_info=True)
            return None
