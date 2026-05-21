from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
IP_URL_PATTERN = re.compile(r"https?://(?:\d{1,3}\.){3}\d{1,3}", re.IGNORECASE)
SHORTENER_PATTERN = re.compile(r"bit\.ly|tinyurl|t\.co|goo\.gl|ow\.ly|is\.gd", re.IGNORECASE)
SUSPICIOUS_KEYWORDS = (
    "urgent",
    "verify",
    "password",
    "login",
    "account",
    "secure",
    "confirm",
    "update",
    "suspend",
    "limited",
    "immediately",
    "click",
    "reward",
    "gift",
    "invoice",
    "payment",
    "bank",
    "credentials",
    "unlock",
    "action required",
)


class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]):
        rows = []
        for email_text in X:
            text = "" if email_text is None else str(email_text)
            lower = text.lower()
            urls = URL_PATTERN.findall(text)
            words = re.findall(r"\b\w+\b", text)
            uppercase_words = re.findall(r"\b[A-Z]{2,}\b", text)

            suspicious_hits = sum(lower.count(keyword) for keyword in SUSPICIOUS_KEYWORDS)
            row = [
                len(text),
                len(words),
                len(urls),
                suspicious_hits,
                text.count("!"),
                len(uppercase_words),
                1 if IP_URL_PATTERN.search(text) else 0,
                1 if SHORTENER_PATTERN.search(text) else 0,
                1 if "@" in text else 0,
                1 if any(term in lower for term in ("verify", "password", "login", "account")) else 0,
                1 if any(term in lower for term in ("urgent", "immediately", "limited", "act now", "action required")) else 0,
            ]
            rows.append(row)

        return np.asarray(rows, dtype=float)
