from __future__ import annotations

from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from recommender.schemas import MovieRecommendation


def train_content_model(
    movies_df: pd.DataFrame,
    vectorizer_name: str = "tfidf",
    max_features: int = 7000,
):
    vectorizer_name = vectorizer_name.lower().strip()
    if vectorizer_name == "count":
        vectorizer = CountVectorizer(max_features=max_features, stop_words="english")
    else:
        vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english", ngram_range=(1, 2))

    vectors = vectorizer.fit_transform(movies_df["tags"].values.astype("U"))
    title_to_index = {title.lower(): idx for idx, title in enumerate(movies_df["title"])}
    return vectorizer, vectors, title_to_index


def save_model_artifacts(
    path: str,
    movies_df: pd.DataFrame,
    vectorizer,
    vectors,
    title_to_index: dict[str, int],
) -> None:
    payload = {
        "movies_df": movies_df,
        "vectorizer": vectorizer,
        "vectors": vectors,
        "title_to_index": title_to_index,
    }
    joblib.dump(payload, path)


def load_model_artifacts(path: str):
    payload = joblib.load(path)
    return (
        payload["movies_df"],
        payload["vectorizer"],
        payload["vectors"],
        payload["title_to_index"],
    )


def _apply_filters(
    movies_df: pd.DataFrame,
    genre_filter: str | None,
    year_range: tuple[int, int] | None,
    min_vote: float,
) -> np.ndarray:
    mask = np.ones(len(movies_df), dtype=bool)
    if genre_filter and genre_filter != "All":
        mask = mask & movies_df["genre_names"].str.contains(genre_filter, case=False, na=False).values
    if year_range:
        mask = mask & movies_df["release_year"].between(year_range[0], year_range[1]).values
    mask = mask & (movies_df["vote_average"] >= min_vote).values
    return mask


def get_hybrid_recommendations(
    movie_name: str,
    movies_df: pd.DataFrame,
    vectors,
    title_to_index: dict[str, int],
    top_n: int = 10,
    similarity_weight: float = 0.85,
    genre_filter: str | None = None,
    year_range: tuple[int, int] | None = None,
    min_vote: float = 0.0,
) -> list[tuple[int, float, float]]:
    selected_index = title_to_index.get(movie_name.lower().strip())
    if selected_index is None:
        raise ValueError(f"Movie '{movie_name}' not found in catalog.")

    content_scores = cosine_similarity(vectors[selected_index], vectors).flatten()
    hybrid_scores = (
        similarity_weight * content_scores
        + (1.0 - similarity_weight) * movies_df["quality_score"].values
    )
    hybrid_scores[selected_index] = -1.0

    mask = _apply_filters(movies_df, genre_filter, year_range, min_vote)
    hybrid_scores = np.where(mask, hybrid_scores, -1.0)

    ranked = np.argsort(hybrid_scores)[::-1]
    output: list[tuple[int, float, float]] = []
    for idx in ranked:
        if hybrid_scores[idx] < 0:
            continue
        output.append((int(idx), float(content_scores[idx]), float(hybrid_scores[idx])))
        if len(output) >= top_n:
            break
    return output


def get_trending_movies(
    movies_df: pd.DataFrame,
    top_n: int = 10,
    genre_filter: str | None = None,
    year_range: tuple[int, int] | None = None,
    min_vote: float = 0.0,
) -> list[int]:
    mask = _apply_filters(movies_df, genre_filter, year_range, min_vote)
    candidates = movies_df[mask].copy()
    if candidates.empty:
        return []
    ranked = candidates.sort_values("quality_score", ascending=False).head(top_n)
    return ranked.index.tolist()


def format_recommendations(
    ranked_items: list[tuple[int, float, float]],
    movies_df: pd.DataFrame,
    poster_fetcher,
) -> list[dict]:
    results: list[dict] = []
    for idx, similarity_score, hybrid_score in ranked_items:
        record = movies_df.iloc[idx]
        item = MovieRecommendation(
            title=record["title"],
            poster_url=poster_fetcher(int(record["movie_id"])),
            genre=record["genre_names"] or "Unknown",
            description=record["description"][:220] + ("..." if len(record["description"]) > 220 else ""),
            release_year=int(record["release_year"]),
            vote_average=round(float(record["vote_average"]), 1),
            similarity_score=round(similarity_score, 4),
            hybrid_score=round(hybrid_score, 4),
        )
        results.append(asdict(item))
    return results

