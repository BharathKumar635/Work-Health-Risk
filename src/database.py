"""
AI-Powered Student Mental Health Risk Assessment System
Database Module

This module manages the SQLite connection, schema initialization,
and insertion/retrieval/deletion of evaluation logs.
"""

import os
import sqlite3
import json
import logging
from datetime import datetime

logger = logging.getLogger("MentalHealthAI.Database")
DB_PATH = "mental_health.db"

def init_db():
    """Initialize database and create prediction_history table if it does not exist."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL,
                risk_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                selected_features TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()
        logger.info("SQLite database prediction_history table verified/initialized.")
    except Exception as e:
        logger.error(f"Failed to initialize SQLite database: {str(e)}", exc_info=True)
        raise e

def insert_prediction(prediction, probability, risk_score, risk_level, inputs):
    """
    Insert a prediction record into history.
    Args:
        prediction (int): 0 (No Depression) or 1 (Depression)
        probability (float): Model confidence score (0-100)
        risk_score (float): Calculated risk score (0-100)
        risk_level (str): e.g., 'Low Risk', 'Moderate Risk', 'High Risk', 'Critical Risk'
        inputs (dict): Raw lifestyle input features dictionary.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Serialize inputs to JSON string
        features_json = json.dumps(inputs)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        cursor.execute("""
            INSERT INTO prediction_history (timestamp, prediction, probability, risk_score, risk_level, selected_features)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (timestamp, int(prediction), float(probability), float(risk_score), risk_level, features_json))
        
        conn.commit()
        inserted_id = cursor.lastrowid
        conn.close()
        logger.info(f"Successfully saved prediction {inserted_id} to database history.")
        return inserted_id
    except Exception as e:
        logger.error(f"Failed to insert prediction history: {str(e)}", exc_info=True)
        return None

def get_history(limit=50):
    """Retrieve prediction history rows sorted from newest to oldest."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row  # Access columns by name
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, timestamp, prediction, probability, risk_score, risk_level, selected_features 
            FROM prediction_history 
            ORDER BY timestamp DESC 
            LIMIT ?
        """, (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        history = []
        for r in rows:
            history.append({
                "id": r["id"],
                "timestamp": r["timestamp"],
                "prediction": r["prediction"],
                "probability": r["probability"],
                "risk_score": r["risk_score"],
                "risk_level": r["risk_level"],
                "inputs": json.loads(r["selected_features"])
            })
        return history
    except Exception as e:
        logger.error(f"Failed to fetch prediction history: {str(e)}", exc_info=True)
        return []

def delete_prediction(record_id=None):
    """
    Delete prediction history.
    If record_id is specified, delete that single row.
    Otherwise, clear all history entries.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        if record_id is not None:
            cursor.execute("DELETE FROM prediction_history WHERE id = ?", (int(record_id),))
            logger.info(f"Deleted prediction history record ID {record_id}.")
        else:
            cursor.execute("DELETE FROM prediction_history")
            logger.info("Cleared entire prediction history database table.")
            
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Failed to delete prediction history: {str(e)}", exc_info=True)
        return False
