from __future__ import annotations

from pathlib import Path

import pandas as pd

LABEL_MAP = {
    "phishing": 1,
    "safe": 0,
    "legitimate": 0,
    "ham": 0,
    "real": 0,
    "spam": 1,
}


def load_dataset(data_path: str | Path) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    lower_columns = {column.lower(): column for column in df.columns}

    label_column = next((lower_columns[name] for name in ("label", "class", "target", "category") if name in lower_columns), None)
    text_column = next((lower_columns[name] for name in ("text", "email", "message", "body", "content") if name in lower_columns), None)

    if label_column is None or text_column is None:
        raise ValueError("Dataset must contain a label column and a text column.")

    cleaned = df[[label_column, text_column]].rename(columns={label_column: "label", text_column: "text"}).dropna()
    cleaned["label"] = cleaned["label"].astype(str).str.strip().str.lower().map(LABEL_MAP)

    if cleaned["label"].isna().any():
        invalid_labels = sorted(set(df[label_column].astype(str)) - set(LABEL_MAP))
        raise ValueError(f"Unsupported labels found in dataset: {invalid_labels}")

    cleaned["label"] = cleaned["label"].astype(int)
    cleaned["text"] = cleaned["text"].astype(str)
    return cleaned.reset_index(drop=True)
