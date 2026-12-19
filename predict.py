"""Classify product reviews as GENUINE or FAKE (computer-generated).

Examples
--------
python predict.py "I love this product, it works great and I would recommend it."
python predict.py --file reviews.csv --column text_ --out predictions/my_predictions.csv
"""
import argparse
import re

import joblib
import pandas as pd

MODEL_PATH = "models/fake_review_detector.joblib"


def clean_text(text):
    """Same cleaning as the notebook (stop-words are kept): lower-case, letters only."""
    return " ".join(re.sub(r"[^a-z\s]", " ", str(text).lower()).split())


def predict(model, texts):
    """Return a DataFrame with the label and the model score for every text."""
    cleaned = [clean_text(t) for t in texts]
    scores = model.decision_function(cleaned)          # > 0 means fake
    labels = ["FAKE (computer-generated)" if s > 0 else "GENUINE" for s in scores]
    return pd.DataFrame({"review": texts, "prediction": labels, "fake_score": scores.round(3)})


def main():
    parser = argparse.ArgumentParser(description="Fake product review detector")
    parser.add_argument("text", nargs="*", help="one or more review texts (in quotes)")
    parser.add_argument("--file", help="CSV file that contains reviews")
    parser.add_argument("--column", default="text_", help="name of the text column in the CSV file")
    parser.add_argument("--out", help="save the predictions to this CSV file")
    args = parser.parse_args()

    texts = list(args.text)
    if args.file:
        texts += pd.read_csv(args.file)[args.column].astype(str).tolist()
    if not texts:
        parser.error("give a review text or --file")

    result = predict(joblib.load(MODEL_PATH), texts)
    shown = result.copy()
    shown["review"] = shown["review"].str.slice(0, 70)          # keep the printout readable
    print(shown.to_string(index=False))
    if args.out:
        result.to_csv(args.out, index=False)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
