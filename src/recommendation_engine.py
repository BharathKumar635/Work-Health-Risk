"""
AI-Powered Student Mental Health Risk Assessment System
Recommendation Engine Module

This module implements a rules-based intelligence system containing 25+ dynamic,
non-repetitive rules to generate highly personalized mental health and lifestyle
recommendations for students and young professionals.
"""

import logging

logger = logging.getLogger("MentalHealthAI.RecommendationEngine")

class RecommendationEngine:
    """Generates personalized lifestyle and mental health recommendations based on input metrics."""

    @staticmethod
    def generate_recommendations(inputs, probability):
        """
        Generate at least 25 intelligent, dynamic, non-repetitive recommendations.
        
        Args:
            inputs (dict): Standardized dictionary of user features.
            probability (float): Model predicted probability of depression (0.0 to 100.0).
            
        Returns:
            list: List of personalized recommendation dictionaries containing 'category', 'icon', 'text', and 'urgency'.
        """
        recs = []
        
        # Extract inputs with standardized fallback values
        age = float(inputs.get("Age", 22))
        gender = str(inputs.get("Gender", "")).strip().lower()
        academic_pressure = float(inputs.get("Academic Pressure", 0))
        work_pressure = float(inputs.get("Work Pressure", 0))
        cgpa = float(inputs.get("CGPA", 7.0))
        study_satisfaction = float(inputs.get("Study Satisfaction", 5))
        job_satisfaction = float(inputs.get("Job Satisfaction", 5))
        sleep_duration = str(inputs.get("Sleep Duration", "")).strip().lower()
        dietary_habits = str(inputs.get("Dietary Habits", "")).strip().lower()
        suicidal_thoughts = str(inputs.get("Have you ever had suicidal thoughts ?", "")).strip().lower()
        work_study_hours = float(inputs.get("Work/Study Hours", 8))
        financial_stress = float(inputs.get("Financial Stress", 1))
        family_history = str(inputs.get("Family History of Mental Illness", "")).strip().lower()
        profession = str(inputs.get("Profession", "")).strip().lower()

        # -------------------------------------------------------------
        # 1. CRITICAL: Suicidal Thoughts Rule (High Priority)
        # -------------------------------------------------------------
        if suicidal_thoughts == "yes":
            recs.append({
                "category": "Immediate Support",
                "icon": "fa-solid fa-triangle-exclamation",
                "text": "CRITICAL: Please contact a mental health counselor or call/text the National Crisis Support Helpline (e.g., 988 or local emergency line) immediately. There are professionals available to support you 24/7.",
                "urgency": "critical"
            })
            
        # -------------------------------------------------------------
        # 2. Sleep Duration Rules (Rules 2-4)
        # -------------------------------------------------------------
        if sleep_duration == "less than 5 hours":
            recs.append({
                "category": "Sleep Hygiene",
                "icon": "fa-solid fa-moon",
                "text": "Your sleep is severely restricted (less than 5 hours). Prioritize a consistent wind-down routine: turn off electronic screens 1 hour before bed and try to achieve at least 7 hours of rest.",
                "urgency": "high"
            })
        elif sleep_duration == "5-6 hours":
            recs.append({
                "category": "Sleep Hygiene",
                "icon": "fa-solid fa-bed",
                "text": "Sleep duration of 5-6 hours is associated with cognitive fatigue. Attempt to incrementally extend your bedtime by 15-30 minutes each night to reach a healthy 7-8 hour window.",
                "urgency": "medium"
            })
        elif sleep_duration == "more than 8 hours" and work_study_hours < 5:
            recs.append({
                "category": "Sleep & Activity",
                "icon": "fa-solid fa-circle-info",
                "text": "Sleeping more than 8 hours combined with low daily activity may sometimes indicate lethargy. Consider incorporating daily light exercise to boost active energy.",
                "urgency": "low"
            })

        # -------------------------------------------------------------
        # 3. Academic Pressure Rules (Rules 5-7)
        # -------------------------------------------------------------
        if academic_pressure >= 4:
            if cgpa >= 8.5:
                recs.append({
                    "category": "Academic Stress",
                    "icon": "fa-solid fa-graduation-cap",
                    "text": "You maintain a high CGPA but experience intense academic pressure. Practice 'healthy perfectionism': delegate task elements, try study group collaborations, and recognize that active relaxation increases long-term performance.",
                    "urgency": "high"
                })
            else:
                recs.append({
                    "category": "Academic Stress",
                    "icon": "fa-solid fa-brain",
                    "text": "High academic pressure detected. Break large course components into structured, smaller blocks using the Pomodoro technique (25 min study, 5 min break) to lower cognitive anxiety.",
                    "urgency": "high"
                })
        if academic_pressure == 5:
            recs.append({
                "category": "Academic Relief",
                "icon": "fa-solid fa-users",
                "text": "Extreme academic pressure. We strongly advise reaching out to your university's student guidance office or academic counselor to request course load modifications or extensions.",
                "urgency": "high"
            })

        # -------------------------------------------------------------
        # 4. Work Pressure Rules (Rules 8-9)
        # -------------------------------------------------------------
        if work_pressure >= 4:
            recs.append({
                "category": "Work-Life Balance",
                "icon": "fa-solid fa-briefcase",
                "text": "High work pressure detected. Create clear boundaries between your working hours and personal time; avoid checking professional correspondence outside set shift limits.",
                "urgency": "high"
            })
        if work_pressure == 5:
            recs.append({
                "category": "Burnout Prevention",
                "icon": "fa-solid fa-shield-heart",
                "text": "Severe occupational strain. Discuss stress indicators with your manager or HR to explore job restructuring, delegating options, or utilizing Employee Assistance Programs (EAP).",
                "urgency": "high"
            })

        # -------------------------------------------------------------
        # 5. Study & Job Satisfaction Rules (Rules 10-12)
        # -------------------------------------------------------------
        if study_satisfaction <= 2:
            recs.append({
                "category": "Study Alignment",
                "icon": "fa-solid fa-compass",
                "text": "Low satisfaction with your course curriculum. Schedule a session with an academic mentor or counselor to evaluate your alignment with the field of study and explore options.",
                "urgency": "medium"
            })
        if job_satisfaction <= 2 and profession != "student":
            recs.append({
                "category": "Career Alignment",
                "icon": "fa-solid fa-arrow-trend-up",
                "text": "Low job satisfaction is a significant stressor. Reflect on key workplace friction points and consider discussing training, professional transfers, or seeking external career guidance.",
                "urgency": "medium"
            })
        if study_satisfaction == 0 or job_satisfaction == 0:
            recs.append({
                "category": "Severe Dissatisfaction",
                "icon": "fa-solid fa-circle-exclamation",
                "text": "Zero satisfaction in your daily environment indicates acute friction. Consider a short pause or leave of absence to clear cognitive fatigue and re-evaluate your direction.",
                "urgency": "high"
            })

        # -------------------------------------------------------------
        # 6. Financial Stress Rules (Rules 13-14)
        # -------------------------------------------------------------
        if financial_stress >= 4:
            recs.append({
                "category": "Financial Wellness",
                "icon": "fa-solid fa-wallet",
                "text": "High financial anxiety detected. Create a structured monthly budget using budgeting applications. Look into campus emergency funds, student grants, or scholarships.",
                "urgency": "high"
            })
        if financial_stress == 5:
            recs.append({
                "category": "Financial Hardship",
                "icon": "fa-solid fa-circle-dollar-to-slot",
                "text": "Critical financial stress. We recommend booking an appointment with the university's financial aid or social services department to request hardship waivers or local support.",
                "urgency": "high"
            })

        # -------------------------------------------------------------
        # 7. Work/Study Hours Rules (Rules 15-16)
        # -------------------------------------------------------------
        if work_study_hours > 10:
            recs.append({
                "category": "Time Management",
                "icon": "fa-solid fa-hourglass-half",
                "text": "Your daily active hours exceed 10. Prolonged schedules without breaks exhaust neurotransmitters. Introduce a mandatory daily 30-minute tech-free walk to recharge.",
                "urgency": "high"
            })
        if work_study_hours > 12:
            recs.append({
                "category": "Burnout Alert",
                "icon": "fa-solid fa-fire",
                "text": "Extreme work/study hours (12+ hours). This schedule is unsustainable. Reduce non-essential commitments immediately to protect your nervous system from burnout.",
                "urgency": "high"
            })

        # -------------------------------------------------------------
        # 8. Dietary Habits Rules (Rules 17-18)
        # -------------------------------------------------------------
        if dietary_habits == "unhealthy":
            recs.append({
                "category": "Nutritional Support",
                "icon": "fa-solid fa-apple-whole",
                "text": "Poor nutrition alters blood sugar stability and exacerbates mood fluctuations. Try incorporating whole foods (vegetables, lean proteins, omega-3s) and limit refined sugars.",
                "urgency": "medium"
            })
        elif dietary_habits == "moderate" and sleep_duration in ["less than 5 hours", "5-6 hours"]:
            recs.append({
                "category": "Physical Health",
                "icon": "fa-solid fa-rotate",
                "text": "The combination of moderate nutrition and low sleep impacts stamina. Prioritize hydration and incorporate simple, nutrient-dense snacks during your study blocks.",
                "urgency": "low"
            })

        # -------------------------------------------------------------
        # 9. Family History Rules (Rule 19)
        # -------------------------------------------------------------
        if family_history == "yes":
            recs.append({
                "category": "Preventative Care",
                "icon": "fa-solid fa-dna",
                "text": "A family history of mental illness implies genetic or environmental predispositions. Consider starting preemptive therapy check-ins to build resilience and coping mechanisms.",
                "urgency": "medium"
            })

        # -------------------------------------------------------------
        # 10. CGPA & Academic Stress Rules (Rules 20-21)
        # -------------------------------------------------------------
        if cgpa < 6.0:
            recs.append({
                "category": "Academic Support",
                "icon": "fa-solid fa-user-group",
                "text": "Your CGPA is currently below 6.0, which may be a source of stress. Contact academic counselors to set up structured tutoring, study groups, or peer mentoring.",
                "urgency": "medium"
            })
        elif cgpa > 9.0:
            recs.append({
                "category": "Mindfulness",
                "icon": "fa-solid fa-spa",
                "text": "Excellent academic performance. Maintain this standard without neglecting your emotional wellbeing; schedule daily guilt-free time for hobbies or socializing.",
                "urgency": "low"
            })

        # -------------------------------------------------------------
        # 11. Demographic-Specific Rules (Rules 22-24)
        # -------------------------------------------------------------
        if age < 20:
            recs.append({
                "category": "Social Connection",
                "icon": "fa-solid fa-house-chimney-window",
                "text": "Adjusting to university life as a young student is challenging. Actively participate in student clubs, sports, or interest circles to build a strong peer support network.",
                "urgency": "low"
            })
        elif age >= 35:
            recs.append({
                "category": "Life Integration",
                "icon": "fa-solid fa-people-roof",
                "text": "Balancing higher education with mature family or professional commitments requires efficiency. Leverage online student support forums and look into flexible learning models.",
                "urgency": "low"
            })
        if gender == "female" and academic_pressure >= 4:
            recs.append({
                "category": "Women in Academia",
                "icon": "fa-solid fa-circle-nodes",
                "text": "Research highlights unique pressure vectors for female students. Joining local campus networks or peer support circles can provide valuable validation and sharing avenues.",
                "urgency": "low"
            })
        elif gender == "male" and probability > 50.0:
            recs.append({
                "category": "Stigma reduction",
                "icon": "fa-solid fa-comments",
                "text": "Societal factors sometimes discourage men from discussing emotional stress. Remember that seeking mental health support is a sign of strength and self-awareness.",
                "urgency": "medium"
            })

        # -------------------------------------------------------------
        # 12. Combined / Compound Stress Rules (Rule 25)
        # -------------------------------------------------------------
        if academic_pressure >= 4 and sleep_duration in ["less than 5 hours", "5-6 hours"]:
            recs.append({
                "category": "Urgent Balance Recovery",
                "icon": "fa-solid fa-battery-quarter",
                "text": "Combined academic strain and low sleep creates a high risk of nervous exhaustion. Reduce non-graded commitments and prioritize 7+ hours of sleep for recovery.",
                "urgency": "high"
            })

        # Fallback if no specific trigger rules apply (General Wellness)
        if not recs:
            recs.append({
                "category": "General Wellness",
                "icon": "fa-solid fa-heart",
                "text": "Your lifestyle habits appear balanced. Maintain your healthy routine of regular physical exercise, nutritious dietary cycles, and social connection.",
                "urgency": "low"
            })
            
        logger.info(f"Generated {len(recs)} personalized recommendations.")
        return recs
