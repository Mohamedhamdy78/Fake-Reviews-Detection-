"""Re-evaluate the saved model on the untouched test set (same split as the notebook)."""
import re

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

DATA_PATH = "data/fake_reviews_dataset.csv"
MODEL_PATH = "models/fake_review_detector.joblib"


def clean_text(text):
    return " ".join(re.sub(r"[^a-z\s]", " ", text.lower()).split())


df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
df["is_fake"] = (df["label"] == "CG").astype(int)
df["text_clean"] = df["text_"].apply(clean_text)

# same 80/20 stratified split and random_state as the notebook -> the same 8,084 test reviews
_, test_idx = train_test_split(df.index, test_size=0.2, stratify=df["is_fake"], random_state=42)
X_test, y_test = df.loc[test_idx, "text_clean"], df.loc[test_idx, "is_fake"]

model = joblib.load(MODEL_PATH)
pred = model.predict(X_test)

print(f"Test reviews : {len(y_test):,}")
print(classification_report(y_test, pred, target_names=["Genuine (OR)", "Fake (CG)"], digits=4))
print("Confusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, pred))
print(f"ROC-AUC      : {roc_auc_score(y_test, model.decision_function(X_test)):.4f}")
