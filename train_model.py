import pandas as pd, numpy as np, joblib, json, shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

df = pd.read_csv("data/loan_data.csv")
df["education"] = (df["education"] == "Graduate").astype(int)
df["self_employed"] = (df["self_employed"] == "Yes").astype(int)
df["loan_status"] = (df["loan_status"] == "Approved").astype(int)

X, y = df.drop(columns="loan_status"), df["loan_status"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)

metrics = {
    "accuracy": float(accuracy_score(y_test, pred)),
    "precision": float(precision_score(y_test, pred)),
    "recall": float(recall_score(y_test, pred)),
    "confusion": confusion_matrix(y_test, pred).tolist(),
}
json.dump(metrics, open("data/metrics.json", "w"))
print(metrics)

# Global SHAP importance
explainer = shap.TreeExplainer(model)
sample = X_test.sample(500, random_state=1)
sv = explainer.shap_values(sample)
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
pd.Series(np.abs(sv).mean(axis=0), index=X.columns, name="importance") \
  .sort_values().to_csv("data/shap_importance.csv")

# Fairness check: approval rate by group
chk = X_test.copy()
chk["approved"] = pred
fair = {
    "education": chk.groupby("education")["approved"].mean().rename({0: "Not Graduate", 1: "Graduate"}).to_dict(),
    "self_employed": chk.groupby("self_employed")["approved"].mean().rename({0: "No", 1: "Yes"}).to_dict(),
}
json.dump(fair, open("data/fairness.json", "w"))
print(fair)

joblib.dump({"model": model, "features": list(X.columns)}, "data/model.joblib")
print("Saved!")