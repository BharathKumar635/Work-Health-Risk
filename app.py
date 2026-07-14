"""
AI-Powered Student Mental Health Risk Assessment System
Flask Web Application Backend
"""

import os
import logging
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file

# Import AI Intelligence Modules
from src.recommendation_engine import RecommendationEngine
from src.report_generator import ReportGenerator
from src.database import init_db, insert_prediction, get_history, delete_prediction

# Attempt XGBoost import check for health status reporting
try:
    import xgboost  # noqa: F401
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

# Initialize Flask application
app = Flask(__name__)

# Initialize database schema
init_db()


# Setup Logging
def setup_logging():
    """Configure professional logging for the Flask application."""
    log_dir = os.path.join("reports", "evaluation")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(log_dir, "app.log"), mode="a")
        ]
    )
    return logging.getLogger("MentalHealthAI")

logger = setup_logging()

# Global variables for cached model assets
MODEL_PATH = os.path.join("model", "best_model.joblib")
PREPROCESSOR_PATH = os.path.join("model", "preprocessor.joblib")

model = None
preprocessor = None

# Expected raw feature columns in exact training order
EXPECTED_COLUMNS = [
    "Age", "Academic Pressure", "Work Pressure", "CGPA", 
    "Study Satisfaction", "Job Satisfaction", "Sleep Duration", 
    "Dietary Habits", "Degree", "Have you ever had suicidal thoughts ?", 
    "Work/Study Hours", "Financial Stress", "Family History of Mental Illness",
    "Gender", "City", "Profession"
]

# Form field mappings to standardize inconsistent UI/HTML keys
KEY_MAPPINGS = {
    "age": "Age",
    "academic_pressure": "Academic Pressure",
    "work_pressure": "Work Pressure",
    "cgpa": "CGPA",
    "study_satisfaction": "Study Satisfaction",
    "job_satisfaction": "Job Satisfaction",
    "sleep_duration": "Sleep Duration",
    "dietary_habits": "Dietary Habits",
    "degree": "Degree",
    "suicidal_thoughts": "Have you ever had suicidal thoughts ?",
    "have_you_ever_had_suicidal_thoughts_?": "Have you ever had suicidal thoughts ?",
    "have_you_ever_had_suicidal_thoughts_": "Have you ever had suicidal thoughts ?",
    "work_study_hours": "Work/Study Hours",
    "financial_stress": "Financial Stress",
    "family_history": "Family History of Mental Illness",
    "family_history_of_mental_illness": "Family History of Mental Illness",
    "gender": "Gender",
    "city": "City",
    "profession": "Profession"
}


def load_model_assets():
    """Load model and preprocessor files into memory at startup."""
    global model, preprocessor
    logger.info("Loading machine learning model assets...")
    
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        if not os.path.exists(PREPROCESSOR_PATH):
            raise FileNotFoundError(f"Preprocessor file not found at {PREPROCESSOR_PATH}")
            
        model = joblib.load(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        
        logger.info("Successfully loaded best_model.joblib and preprocessor.joblib.")
    except Exception as e:
        logger.error(f"Failed to load model assets: {str(e)}", exc_info=True)
        raise e


# Load models once at startup
try:
    load_model_assets()
except Exception:
    logger.warning("Startup model loading failed. Server will run but predictions will error until models are present.")


def validate_and_parse_inputs(raw_data):
    """
    Validate presence and values of features.
    Returns: (cleaned_dict, error_list)
    """
    errors = []
    cleaned = {}
    
    # Normalise keys to standard casing/underscores
    normalized_data = {}
    for k, v in raw_data.items():
        norm_key = k.strip().lower().replace(" ", "_")
        normalized_data[norm_key] = v
        
    # Numerical validation constraints
    num_fields = {
        "Age": ("age", 15.0, 100.0),
        "Academic Pressure": ("academic_pressure", 0.0, 5.0),
        "Work Pressure": ("work_pressure", 0.0, 5.0),
        "CGPA": ("cgpa", 0.0, 10.0),
        "Study Satisfaction": ("study_satisfaction", 0.0, 5.0),
        "Job Satisfaction": ("job_satisfaction", 0.0, 5.0),
        "Work/Study Hours": ("work_study_hours", 0.0, 24.0),
        "Financial Stress": ("financial_stress", 1.0, 5.0)
    }
    
    for col_name, (key_name, min_val, max_val) in num_fields.items():
        # Fallback to key_name, or check exact col_name
        val = normalized_data.get(key_name, raw_data.get(col_name))
        
        if val is None or str(val).strip() == "":
            errors.append(f"Missing required numeric field: '{col_name}'")
        else:
            try:
                float_val = float(val)
                if float_val < min_val or float_val > max_val:
                    errors.append(f"Field '{col_name}' must be between {min_val} and {max_val} (received: {float_val})")
                else:
                    cleaned[col_name] = float_val
            except ValueError:
                errors.append(f"Field '{col_name}' must be a valid number (received: {val})")
                
    # Categorical validation
    cat_fields = {
        "Gender": "gender",
        "City": "city",
        "Profession": "profession",
        "Sleep Duration": "sleep_duration",
        "Dietary Habits": "dietary_habits",
        "Degree": "degree",
        "Have you ever had suicidal thoughts ?": "suicidal_thoughts",
        "Family History of Mental Illness": "family_history"
    }
    
    for col_name, key_name in cat_fields.items():
        # Fallback check
        val = normalized_data.get(key_name, normalized_data.get(col_name.lower().replace(" ", "_").replace("?", "")))
        if val is None:
            # Also check exact column name
            val = raw_data.get(col_name)
            
        if val is None or str(val).strip() == "":
            errors.append(f"Missing required categorical field: '{col_name}'")
        else:
            # Standardize string: strip and lowercase (matches training)
            cleaned[col_name] = str(val).strip().lower()
            
    return cleaned, errors



@app.route("/health", methods=["GET"])
def health():
    """Simple status check route."""
    status = "Running"
    if model is None or preprocessor is None:
        status = "Degraded (Model files missing)"
        
    return jsonify({
        "status": status,
        "xgboost_available": XGB_AVAILABLE
    })


@app.route("/", methods=["GET"])
def index():
    """Render main inputs form or return a text message if HTML is missing."""
    template_path = os.path.join("templates", "index.html")
    if not os.path.exists(template_path):
        logger.info("Landing page requested but index.html template not yet created.")
        return jsonify({
            "message": "AI-Powered Student Mental Health Risk Assessment API is running.",
            "instructions": "Send a POST request to /predict with student lifestyle parameters to evaluate depression risk.",
            "health_check": "/health"
        })
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept parameters, clean inputs, predict depression, calculate probability,
    categorize risk level, generate recommendations, run explainability, write to SQLite,
    and return outputs.
    """
    logger.info("Received prediction request.")
    
    # 1. Check if model assets are loaded
    if model is None or preprocessor is None:
        logger.error("Prediction failed: Model assets are not loaded.")
        return jsonify({
            "error": "Model files are not loaded on server. Please train the model and restart the application."
        }), 500
        
    # 2. Extract raw data from form or JSON body
    if request.is_json:
        raw_inputs = request.get_json()
    else:
        raw_inputs = request.form.to_dict()
        
    logger.info(f"Raw Input Payload: {raw_inputs}")
    
    # 3. Validate and clean input dictionary
    cleaned_inputs, validation_errors = validate_and_parse_inputs(raw_inputs)
    if validation_errors:
        logger.warning(f"Validation failed for request: {validation_errors}")
        return jsonify({
            "error": "Invalid or missing inputs.",
            "details": validation_errors
        }), 400
        
    try:
        # 4. Convert inputs to Pandas DataFrame in the exact expected column order
        df_input = pd.DataFrame([cleaned_inputs])[EXPECTED_COLUMNS]
        
        # 5. Predict using the fully serialized pipeline (best_model.joblib)
        prediction = int(model.predict(df_input)[0])
        
        # 6. Predict Probability
        probabilities = model.predict_proba(df_input)[0]
        prob_depressed = float(probabilities[1])
        prob_percent = round(prob_depressed * 100, 2)
        
        # 7. AI Intelligence: Calculate Risk Score, Risk Level and Risk explanation
        risk_score, risk_level, risk_explanation = ReportGenerator.calculate_risk_score(cleaned_inputs, prob_percent)
        
        # 8. AI Intelligence: Generate 25+ Personalized Recommendations
        recommendations = RecommendationEngine.generate_recommendations(cleaned_inputs, prob_percent)
        
        # 9. Explainable AI: Feature importances and local positive/negative factors
        top_features, pos_factors, neg_factors, chart_path = ReportGenerator.explain_prediction(
            model, cleaned_inputs, prediction, prob_percent
        )
        
        # Extract visual format of top features for API response
        top_features_list = [{"feature": f, "importance": float(imp)} for f, imp in top_features]
        
        # 10. AI Summary (50-120 words)
        summary = ReportGenerator.generate_ai_summary(cleaned_inputs, prob_percent, risk_score, risk_level)
        
        # 11. Write record to SQLite history log
        inserted_id = insert_prediction(
            prediction=prediction,
            probability=prob_percent,
            risk_score=risk_score,
            risk_level=risk_level,
            inputs=cleaned_inputs
        )
        
        logger.info(f"Prediction logged to SQLite (record {inserted_id}). Label={prediction}, Risk Score={risk_score}% ({risk_level})")
        
        # 12. Send JSON response
        return jsonify({
            "record_id": inserted_id,
            "prediction": prediction,
            "probability": prob_percent,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "risk_explanation": risk_explanation,
            "summary": summary,
            "recommendations": recommendations,
            "top_features": top_features_list,
            "pos_factors": pos_factors,
            "neg_factors": neg_factors
        })
        
    except Exception as e:
        logger.exception("An error occurred during model inference.")
        return jsonify({
            "error": "An error occurred during model prediction.",
            "details": str(e)
        }), 500


@app.route("/history", methods=["GET"])
def history():
    """Retrieve prediction logs from SQLite history table."""
    logger.info("Received request to view prediction history.")
    try:
        log_entries = get_history(limit=50)
        return jsonify({
            "status": "success",
            "count": len(log_entries),
            "history": log_entries
        })
    except Exception as e:
        logger.error(f"Error fetching history: {str(e)}")
        return jsonify({"error": "Failed to load prediction history", "details": str(e)}), 500


@app.route("/history/delete", methods=["POST"])
@app.route("/history/delete/<int:record_id>", methods=["POST", "DELETE"])
def delete_history(record_id=None):
    """Delete a specific log entry by ID, or delete all if record_id is None."""
    logger.info(f"Received request to delete history: record_id={record_id}")
    try:
        success = delete_prediction(record_id)
        if success:
            return jsonify({
                "status": "success",
                "message": f"Successfully deleted history record: {record_id if record_id else 'All'}"
            })
        else:
            raise Exception("Delete operation returned failure state.")
    except Exception as e:
        logger.error(f"Error deleting history: {str(e)}")
        return jsonify({"error": "Failed to delete prediction history", "details": str(e)}), 500


@app.route("/download_pdf/<int:record_id>", methods=["GET"])
def download_pdf(record_id):
    """Generate and download a professional PDF report for a past prediction."""
    logger.info(f"Received request to download PDF report for record {record_id}.")
    try:
        # Fetch record from database
        from src.database import DB_PATH
        import sqlite3
        import json
        
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM prediction_history WHERE id = ?", (record_id,))
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            logger.warning(f"Failed to find prediction log with ID {record_id}")
            return "Assessment report not found.", 404
            
        inputs = json.loads(row["selected_features"])
        prediction = int(row["prediction"])
        probability = float(row["probability"])
        risk_score = float(row["risk_score"])
        risk_level = str(row["risk_level"])
        
        # Re-compute recommendations and explainability for PDF compiling
        recommendations = RecommendationEngine.generate_recommendations(inputs, probability)
        top_features, pos_factors, neg_factors, chart_path = ReportGenerator.explain_prediction(
            model, inputs, prediction, probability
        )
        summary = ReportGenerator.generate_ai_summary(inputs, probability, risk_score, risk_level)
        
        # Prepare PDF content data
        pdf_data = {
            "prediction_text": "Depression Risk Detected" if prediction == 1 else "No Depression Risk Detected",
            "probability": probability,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "summary": summary,
            "pos_factors": pos_factors,
            "neg_factors": neg_factors,
            "chart_path": chart_path,
            "recommendations": recommendations
        }
        
        pdf_path = ReportGenerator.generate_pdf_report(pdf_data)
        
        if pdf_path and os.path.exists(pdf_path):
            logger.info(f"Serving generated PDF: {pdf_path}")
            return send_file(pdf_path, as_attachment=True, download_name=f"MindGuard_AI_Report_{record_id}.pdf")
        else:
            raise FileNotFoundError("PDF file generation failed on server.")
            
    except Exception as e:
        logger.exception("Error generating PDF download:")
        return f"An error occurred while generating PDF: {str(e)}", 500


if __name__ == "__main__":
    logger.info("Starting Flask Application server...")
    # Run Flask local development server
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
