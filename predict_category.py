
from pathlib import Path
import joblib
import pandas as pd
from scipy.sparse import hstack

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "product_classifier.pkl"

def make_row(title, num_cols):
    t = title.strip()
    row = {
        "Product Title": t,
        "title_len": len(t),
        "word_count": len(t.split()),
        "digit_count": sum(c.isdigit() for c in t),
        "special_count": sum(not c.isalnum() and not c.isspace() for c in t),
        "upper_ratio": sum(c.isupper() for c in t) / max(len(t), 1),
        "max_word_len": max((len(w) for w in t.split()), default=0),
        "Merchant Rating": 0.0,
        "Number_of_Views": 0.0,
    }
    return pd.DataFrame([{k: row[k] for k in ["Product Title"] + num_cols}])

def main():
    bundle = joblib.load(MODEL_PATH)
    tfidf, scaler, clf, num_cols = bundle["tfidf"], bundle["scaler"], bundle["model"], bundle["num_cols"]
    print("Introdu titlul produsului (scrie 'exit' pentru a iesi):")
    while True:
        title = input("\nTitlu produs: ").strip()
        if title.lower() in {"exit", "quit", "q"}:
            break
        if not title:
            continue
        df_row = make_row(title, num_cols)
        X = hstack([tfidf.transform(df_row["Product Title"]), scaler.transform(df_row[num_cols].values)])
        print("Categorie prezisa:", clf.predict(X)[0])

if __name__ == "__main__":
    main()
'@ | Set-Content -Encoding UTF8 predict_category.py'