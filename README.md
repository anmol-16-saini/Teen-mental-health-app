# 🧠 Teen Mental Health Prediction System

> An end-to-end machine learning web app that predicts **depression risk in teenagers** using behavioral, psychological, and lifestyle features.

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange?logo=scikit-learn)](https://scikit-learn.org)
[![Docker](https://img.shields.io/badge/Docker-ready-blue?logo=docker)](https://docker.com)

---

## ✨ Features

- **Interactive UI** — Sliders and dropdowns for all 12 behavioral features
- **Real-time prediction** — Random Forest classifier via scikit-learn Pipeline
- **Risk probability bar** — Visual confidence score for each prediction
- **Behavioral insights** — Contextual tips based on input patterns
- **Production-ready pipeline** — Preprocessing + model in a single `.joblib` object
- **Docker support** — One command to build and run

---

## 📁 Project Structure

```
teen-mental-health-app/
├── app.py                  # Streamlit application
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker image definition
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/teen-mental-health-app.git
cd teen-mental-health-app
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

> **Note:** On first run the app trains a demo Random Forest model and saves it as `model_pipeline.joblib`.  
> To use your own trained model, save it with `joblib.dump(your_pipeline, 'model_pipeline.joblib')` and place it in the same directory.

---

## 🐳 Run with Docker

### Build the image

```bash
docker build -t teen-mental-health-app .
```

### Run the container

```bash
docker run -p 8501:8501 teen-mental-health-app
```

Open **http://localhost:8501** in your browser.

### Push to Docker Hub (optional)

```bash
docker tag teen-mental-health-app <your-dockerhub-username>/teen-mental-health-app:latest
docker push <your-dockerhub-username>/teen-mental-health-app:latest
```

---

## 🔬 Model Details

| Property | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Preprocessing | `Pipeline` + `ColumnTransformer` |
| Numeric features | Imputation → StandardScaler |
| Categorical features | Imputation → OneHotEncoder |
| Train Accuracy | ~100% |
| Test Accuracy | ~97.9% |
| Evaluation | Stratified split + Cross-validation |

### Key Features Used

| Feature | Correlation with Depression |
|---|---|
| `sleep_hours` | −0.190 (protective) |
| `daily_social_media_hours` | +0.175 (risk) |
| `stress_level` | +0.170 (risk) |
| `anxiety_level` | +0.169 (risk) |
| `addiction_level` | +0.150 (risk) |

---

## ⚠️ Disclaimer

This application is built for **educational and portfolio purposes only**.  
It is **not a clinical diagnostic tool** and should not replace professional mental health evaluation.

---

## 🙋 Author

Built as part of an intermediate-level Machine Learning portfolio project demonstrating:
- End-to-end ML pipelines
- Hyperparameter tuning with GridSearchCV
- Streamlit deployment
- Docker containerization
