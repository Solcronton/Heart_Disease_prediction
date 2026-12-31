"""Reproducible model selection with a held-out test set; no training on test data."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from heart_model import FEATURES, TARGET, build_pipeline

SEED = 42


def train_and_evaluate(data_path, artifact_path="heart_pipeline.joblib", metrics_path="metrics.json"):
    raw = pd.read_csv(data_path)
    missing = set(FEATURES + [TARGET]) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")
    data = raw[FEATURES + [TARGET]].drop_duplicates().copy()
    if not set(data[TARGET].unique()) == {0, 1}:
        raise ValueError("HeartDisease must contain both binary labels 0 and 1")
    X_train, X_test, y_train, y_test = train_test_split(data[FEATURES], data[TARGET], test_size=0.20, stratify=data[TARGET], random_state=SEED)
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=SEED),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"accuracy":"accuracy", "f1":"f1", "roc_auc":"roc_auc"}
    comparison = []
    for name, estimator in estimators.items():
        scores = cross_validate(build_pipeline(clone(estimator)), X_train, y_train, cv=cv, scoring=scoring, error_score="raise", n_jobs=1)
        comparison.append({"model":name, **{f"cv_{metric}_mean":float(scores[f"test_{metric}"].mean()) for metric in scoring}, **{f"cv_{metric}_std":float(scores[f"test_{metric}"].std()) for metric in scoring}})
    winner = max(comparison, key=lambda row: (row["cv_f1_mean"], row["cv_roc_auc_mean"]))["model"]
    pipeline = build_pipeline(clone(estimators[winner])).fit(X_train,y_train)
    prediction = pipeline.predict(X_test)
    positive = list(pipeline.classes_).index(1)
    scores = pipeline.predict_proba(X_test)[:,positive]
    metrics = {"dataset_rows":len(data), "train_rows":len(X_train), "test_rows":len(X_test), "random_seed":SEED, "selection":"highest mean 5-fold training CV F1; ROC AUC tiebreak", "selected_model":winner, "cross_validation":comparison, "holdout":{"accuracy":accuracy_score(y_test,prediction),"f1":f1_score(y_test,prediction),"precision":precision_score(y_test,prediction),"recall":recall_score(y_test,prediction),"roc_auc":roc_auc_score(y_test,scores),"confusion_matrix":confusion_matrix(y_test,prediction,labels=[0,1]).tolist()}, "sklearn_version":sklearn.__version__}
    Path(metrics_path).write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    joblib.dump({"pipeline":pipeline,"metadata":metrics},artifact_path,compress=3)
    return metrics


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path,help="Path to original heart.csv")
    parser.add_argument("--artifact",default="heart_pipeline.joblib")
    parser.add_argument("--metrics",default="metrics.json")
    args=parser.parse_args()
    print(json.dumps(train_and_evaluate(args.data,args.artifact,args.metrics),indent=2))
