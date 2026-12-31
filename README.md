# Heart Disease Prediction Using Machine Learning

An educational binary classification application built with Scikit-learn and Streamlit. The model compares five algorithms using stratified cross-validation, selects the best training-CV F1, and evaluates the selected model on a separate held-out set. **Not clinically validated; never use for diagnosis or medical decisions.**

## Dataset

918 records and 11 features. The target, `HeartDisease`, is 0 or 1. Inputs include age, sex, chest pain type, resting BP, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise angina, oldpeak and ST slope. Zero resting BP/cholesterol values are treated as missing measurements.

The dataset is not distributed with the repository. Get your authorized copy of the original `heart.csv` file before retraining. The bundled model can run without the dataset.

## Reproducible workflow

- Stratified 80/20 split: 734 training and 184 held-out records, seed 42.
- All learned imputation, one-hot encoding and scaling run inside one Scikit-learn `Pipeline`, fitted only on training folds.
- Compare five classifiers using five-fold stratified CV on the training set only. Select by mean F1 with ROC AUC as tiebreaker.
- Fit the selected pipeline on the full training split, then evaluate once on the held-out test set.
- Save the complete preprocessing and model pipeline as one artifact. Streamlit passes raw input feature names directly to the same pipeline.

## Evaluation

Training cross-validation (mean of five folds):

| Model | Accuracy | F1 | ROC AUC |
|---|---:|---:|---:|
| Logistic Regression | 84.74% | 0.863 | 0.922 |
| KNN | 84.47% | 0.864 | 0.897 |
| Gaussian Naive Bayes | 84.74% | 0.861 | 0.909 |
| Decision Tree | 80.92% | 0.829 | 0.852 |
| SVM (RBF) | 85.83% | 0.877 | 0.917 |

Selected: **SVM (RBF)**.

| Held-out test metric | Value |
|---|---:|
| Accuracy | 87.50% |
| F1 | 0.891 |
| Precision | 0.862 |
| Recall | 0.922 |
| ROC AUC | 0.942 |

Confusion matrix (rows = true label, columns = prediction): `[[67, 15], [8, 94]]`.

These results are for this specific dataset and split. They are not evidence of clinical validity or performance on a different population. Previous notebook scores were provisional because of test-set leakage; they are not directly comparable to this corrected evaluation. See `metrics.json` for full fold statistics.

## Run locally

```bash
git clone https://github.com/Solcronton/Heart_Disease_prediction.git
cd Heart_Disease_prediction
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. Python 3.12 is recommended.

### Retrain and test

```bash
python train.py --data heart.csv
python -m unittest discover -s tests -v
```

The notebook `Heart_Disease_Project.ipynb` calls the same reproducible training function. The script produces `heart_pipeline.joblib` and `metrics.json`.

### Docker

```bash
docker build -t heart-disease-prediction .
docker run --rm -p 8501:8501 heart-disease-prediction
```

## Repository structure

- `heart_model.py` – feature schema and shared preprocessing/model pipeline
- `train.py` – model selection and leakage-free evaluation
- `metrics.json` – reproducible performance report
- `heart_pipeline.joblib` – fitted pipeline and evaluation metadata
- `app.py` – educational Streamlit interface
- `Heart_Disease_Project.ipynb` – notebook entry point
- `tests/` – regression tests for preprocessing and inference

## Author

**Harshith Kumar Chitluri** · B.Tech CSE, IIIT Bhagalpur · [GitHub](https://github.com/Solcronton)
