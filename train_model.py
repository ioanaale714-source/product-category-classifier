from pathlib import Path
import joblib
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "IMLP6_TASK_03-products.csv"
MODEL_PATH = BASE_DIR / "product_classifier.pkl"

NUM_COLS = [
    "title_len",
    "word_count",
    "digit_count",
    "special_count",
    "upper_ratio",
    "max_word_len",
    "Merchant Rating",
    "Number_of_Views",
]


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip().str.lstrip("_")

    df = df.dropna(subset=["Product Title", "Category Label"]).copy()
    df["Product Title"] = df["Product Title"].astype(str).str.strip()
    df["Category Label"] = df["Category Label"].astype(str).str.strip()
    df = df[(df["Product Title"] != "") & (df["Category Label"] != "")].copy()

    title = df["Product Title"]
    df["title_len"] = title.str.len()
    df["word_count"] = title.str.split().str.len()
    df["digit_count"] = title.str.count(r"\d")
    df["special_count"] = title.str.count(r"[^A-Za-z0-9\s]")
    df["upper_ratio"] = title.map(
        lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1)
    )
    df["max_word_len"] = title.map(
        lambda s: max((len(w) for w in s.split()), default=0)
    )

    for col in ["Merchant Rating", "Number_of_Views"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    counts = df["Category Label"].value_counts()
    valid_labels = counts[counts >= 2].index
    df = df[df["Category Label"].isin(valid_labels)].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        df,
        df["Category Label"],
        test_size=0.2,
        random_state=42,
        stratify=df["Category Label"],
    )

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    scaler = StandardScaler(with_mean=False)

    X_train_txt = tfidf.fit_transform(X_train["Product Title"])
    X_test_txt = tfidf.transform(X_test["Product Title"])

    X_train_num = scaler.fit_transform(X_train[NUM_COLS].values)
    X_test_num = scaler.transform(X_test[NUM_COLS].values)

    X_train_all = hstack([X_train_txt, X_train_num])
    X_test_all = hstack([X_test_txt, X_test_num])

    clf = LinearSVC(random_state=42, max_iter=10000)
    clf.fit(X_train_all, y_train)

    preds = clf.predict(X_test_all)
    acc = accuracy_score(y_test, preds)
    f1_w = f1_score(y_test, preds, average="weighted", zero_division=0)

    print(f"Accuracy: {acc:.4f}")
    print(f"F1 weighted: {f1_w:.4f}")

    bundle = {
        "tfidf": tfidf,
        "scaler": scaler,
        "model": clf,
        "num_cols": NUM_COLS,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"Model salvat in {MODEL_PATH}")


if __name__ == "__main__":
    main()