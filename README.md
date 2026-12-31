# ❤️ Heart Disease Prediction Using Machine Learning

An educational machine learning application that predicts heart disease classification from clinical and demographic features. The project combines exploratory data analysis, feature preprocessing, model comparison, and an interactive Streamlit interface.

## Project Overview

- Binary classification using K-Nearest Neighbors (KNN)
- Comparison of five supervised learning algorithms
- Interactive predictions using Streamlit
- Saved preprocessing and model artifacts
- Docker support for containerized deployment

## Dataset

The training notebook uses a dataset of 918 records with 11 input features and one binary target (`HeartDisease`).

| Feature | Description |
|---|---|
| Age | Age in years |
| Sex | Recorded sex |
| ChestPainType | Chest pain category |
| RestingBP | Resting blood pressure |
| Cholesterol | Serum cholesterol |
| FastingBS | Fasting blood sugar indicator |
| RestingECG | Resting ECG result |
| MaxHR | Maximum heart rate |
| ExerciseAngina | Exercise-induced angina |
| Oldpeak | ST depression |
| ST_Slope | Exercise ST segment slope |

Target: 0 = no heart disease label; 1 = heart disease label.

## Machine Learning Workflow

1. Data exploration and preprocessing
2. One-hot encoding of categorical features
3. Feature analysis and selection
4. Train-test splitting
5. Feature scaling
6. Model comparison
7. Model serialization and Streamlit inference

## Model Evaluation

The existing notebook records these preliminary results:

| Algorithm | Accuracy | F1 Score |
|---|---:|---:|
| Logistic Regression | 87.26% | 88.80% |
| KNN | 86.79% | 88.43% |
| Gaussian Naive Bayes | 85.85% | 87.29% |
| Decision Tree | 77.36% | 78.95% |
| SVM (RBF) | 85.38% | 87.24% |

**Evaluation limitation:** The current notebook fits preprocessing on the test data. These historical scores must be re-evaluated using a leakage-free pipeline before being treated as reliable. The application currently uses the saved KNN model.

## Repository Structure

```text
Heart_Disease_prediction/
├── Heart_Disease_Project.ipynb   # Training and evaluation
├── app.py                       # Streamlit application
├── KNN_heart.pkl                # Trained KNN model
├── scaler.pkl                   # Saved scaler
├── columns.pkl                  # Expected feature columns
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Container configuration
└── README.md
```

## Getting Started

Python 3.12 is the version specified in the Dockerfile.

    git clone https://github.com/Solcronton/Heart_Disease_prediction.git
    cd Heart_Disease_prediction
    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Open http://localhost:8501 in your browser.

To rebuild the model, obtain the original dataset as `Heart.csv` and place it beside the training notebook. The dataset is not currently included in this repository.

## Run With Docker

    docker build -t heart-disease-prediction .
    docker run --rm -p 8501:8501 heart-disease-prediction

Open http://localhost:8501.

## Technologies

Python · Pandas · NumPy · Scikit-learn · Joblib · Streamlit · Docker

## Future Improvements

- Use a single train-only preprocessing pipeline
- Add stratified cross-validation and confusion matrices
- Verify inference matches training transformations
- Add reproducible dataset instructions and automated tests
- Deploy a public educational demo

## Disclaimer

This project is for educational and research purposes only. It is not clinically validated and must not be used to diagnose patients or make medical decisions.

## Author

**Harshith Kumar Chitluri**
B.Tech CSE, IIIT Bhagalpur | Aspiring AI/ML Engineer

GitHub: https://github.com/Solcronton
