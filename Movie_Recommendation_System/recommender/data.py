from __future__ import annotations

from io import BytesIO
import re

import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer


stemmer = PorterStemmer()


def _split_pipe(raw: object, limit: int | None = None) -> list[str]:
    if not isinstance(raw, str) or not raw.strip():
        return []
    tokens = [token.strip() for token in raw.split("|") if token.strip()]
    return tokens[:limit] if limit is not None else tokens


def _normalize_words(tokens: list[str]) -> list[str]:
    cleaned: list[str] = []
    for token in tokens:
        lowered = token.lower().replace(" ", "")
        lowered = re.sub(r"[^a-z0-9]", "", lowered)
        if lowered:
            cleaned.append(stemmer.stem(lowered))
    return cleaned


def _normalize_text(text: object) -> list[str]:
    if not isinstance(text, str):
        return []
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stemmer.stem(word) for word in words]


def _min_max_scale(series: pd.Series) -> pd.Series:
    min_v, max_v = series.min(), series.max()
    if pd.isna(min_v) or pd.isna(max_v) or min_v == max_v:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - min_v) / (max_v - min_v)


def load_and_prepare_movies(dataset_source) -> pd.DataFrame:
    if isinstance(dataset_source, (bytes, bytearray)):
        df = pd.read_csv(BytesIO(dataset_source))
    else:
        df = pd.read_csv(dataset_source)

    rename_map = {"original_title": "title", "id": "movie_id"}
    df = df.rename(columns=rename_map)

    required = {"movie_id", "title", "overview", "genres", "keywords", "cast", "director"}
    missing = required - set(df.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    numeric_defaults = {
        "release_year": 0,
        "vote_average": 0.0,
        "vote_count": 0,
        "runtime": 0,
        "popularity": 0.0,
    }
    for col, fallback in numeric_defaults.items():
        if col not in df.columns:
            df[col] = fallback

    df = df[
        [
            "movie_id",
            "title",
            "overview",
            "genres",
            "keywords",
            "cast",
            "director",
            "release_year",
            "vote_average",
            "vote_count",
            "runtime",
            "popularity",
        ]
    ].copy()
    df.dropna(subset=["title", "overview"], inplace=True)
    df.drop_duplicates(subset=["title"], inplace=True)

    df["genre_list"] = df["genres"].apply(_split_pipe)
    df["keyword_list"] = df["keywords"].apply(_split_pipe)
    df["cast_list"] = df["cast"].apply(lambda value: _split_pipe(value, limit=4))
    df["director_list"] = df["director"].apply(lambda value: _split_pipe(value, limit=1))
    df["overview_tokens"] = df["overview"].apply(_normalize_text)

    # Weighted tags: genres and director get extra emphasis for better relevance.
    df["tags"] = (
        df["overview_tokens"]
        + df["genre_list"].apply(lambda v: _normalize_words(v * 3))
        + df["keyword_list"].apply(_normalize_words)
        + df["cast_list"].apply(lambda v: _normalize_words(v * 2))
        + df["director_list"].apply(lambda v: _normalize_words(v * 3))
    ).apply(lambda words: " ".join(words))

    df["genre_names"] = df["genre_list"].apply(lambda values: ", ".join(values) if values else "Unknown")
    df["description"] = df["overview"].fillna("")

    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").fillna(0).astype(int)
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0)
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)
    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce").fillna(0).astype(int)
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0.0)

    rating_norm = _min_max_scale(df["vote_average"])
    pop_norm = _min_max_scale(np.log1p(df["popularity"]))
    vote_count_norm = _min_max_scale(np.log1p(df["vote_count"]))
    df["quality_score"] = 0.55 * rating_norm + 0.25 * pop_norm + 0.20 * vote_count_norm

    final_cols = [
        "movie_id",
        "title",
        "tags",
        "genre_names",
        "description",
        "release_year",
        "vote_average",
        "vote_count",
        "runtime",
        "quality_score",
    ]
    return df[final_cols].reset_index(drop=True)
