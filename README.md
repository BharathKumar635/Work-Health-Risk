# 🧠 AI-Powered Student Mental Health Risk Assessment

A Machine Learning based web application that predicts the risk of depression among students using academic, lifestyle, financial, and personal factors.

The project is built using **Python**, **Scikit-Learn**, and **Flask**, and provides personalized recommendations based on the prediction results.

---

## 📌 Features

- Student Mental Health Risk Prediction
- Machine Learning Classification Models
- Data Preprocessing Pipeline
- Exploratory Data Analysis (EDA)
- Model Performance Evaluation
- PDF Report Generation
- Personalized Mental Health Recommendations
- Flask Web Interface

---

## 🛠 Tech Stack

- Python
- Flask
- Scikit-Learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Joblib

---

## 📂 Project Structure

```
Student Health Risk/
│
├── app.py
├── requirements.txt
├── dataset/
│   ├── Student Depression Dataset.csv
│   └── processed/
│
├── model/
│   ├── best_model.joblib
│   └── preprocessor.joblib
│
├── reports/
│   ├── eda/
│   ├── evaluation/
│   ├── explainability/
│   └── generated_reports/
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   ├── eda.py
│   ├── recommendation_engine.py
│   ├── report_generator.py
│   └── database.py
│
├── templates/
├── static/
└── README.md
```

---

## 📊 Dataset

Dataset used:

**Student Depression Dataset**

Features include:

- Age
- Gender
- Academic Pressure
- Study Satisfaction
- Sleep Duration
- Dietary Habits
- Financial Stress
- Family History
- Study Hours
- Suicidal Thoughts
- and several lifestyle factors.

---

## ⚙ Installation

### Clone the repository

```bash
git clone https://github.com/yourusername/student-health-risk.git
```

### Go inside the project

```bash
cd student-health-risk
```

### Create Virtual Environment

Windows

```bash
python -m venv venv
venv\Scripts\activate
```

Linux/Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶ Running the Project

Start the Flask server

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## 📈 Model Pipeline

1. Data Cleaning
2. Feature Engineering
3. Data Preprocessing
4. Train-Test Split
5. Model Training
6. Model Evaluation
7. Prediction
8. Recommendation Generation
9. PDF Report Generation

---

## 🤖 Machine Learning Models Used

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Gradient Boosting

The best-performing model is saved as:

```
model/best_model.joblib
```

---

## 📊 Evaluation Metrics

The project evaluates models using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC Curve
- Confusion Matrix

Performance graphs are available inside:

```
reports/evaluation/
```

---


## 🚀 Future Improvements

- Deep Learning Models
- User Login System
- Real-time Analytics Dashboard
- Cloud Deployment
- Doctor Recommendation System
- Email Report Generation

---

## 👩‍💻 Author

**Tejasri**

B.Tech CSE Student

Machine Learning | Full Stack Development | AI

---

## ⭐ If you found this project useful, don't forget to Star the repository!
