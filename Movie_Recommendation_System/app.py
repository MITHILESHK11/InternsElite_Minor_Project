from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from recommender.data import load_and_prepare_movies
from recommender.engine import (
    format_recommendations,
    get_hybrid_recommendations,
    get_trending_movies,
    load_model_artifacts,
    save_model_artifacts,
    train_content_model,
)
from recommender.tmdb import fetch_poster_url


st.set_page_config(page_title="Movie Recommender Pro", page_icon=":clapper:", layout="wide")


def _safe_secret(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, default))
    except Exception:  # noqa: BLE001
        return default


def _render_cards(items: list[dict], cols_per_row: int = 5) -> None:
    if not items:
        st.info("No movies found for current filters.")
        return
    cols = st.columns(min(cols_per_row, len(items)))
    for idx, movie in enumerate(items):
        with cols[idx % len(cols)]:
            st.image(movie["poster_url"], use_container_width=True)
            st.markdown(f"**{movie['title']}**")
            st.caption(f"{movie['genre']}")
            st.caption(f"Year: {movie['release_year']} | Rating: {movie['vote_average']}")
            st.write(movie["description"] or "No description available.")
            if "similarity_score" in movie:
                st.caption(
                    f"Similarity: {movie['similarity_score']} | Hybrid: {movie.get('hybrid_score', 0)}"
                )


@st.cache_resource(show_spinner=True)
def build_or_load_engine(
    dataset_source,
    vectorizer_name: str,
    max_features: int,
    artifact_path: str,
    use_artifact: bool,
):
    artifact_file = Path(artifact_path)
    if use_artifact and artifact_file.exists():
        return load_model_artifacts(str(artifact_file))

    movies_df = load_and_prepare_movies(dataset_source)
    vectorizer, vectors, title_to_index = train_content_model(
        movies_df=movies_df,
        vectorizer_name=vectorizer_name,
        max_features=max_features,
    )
    if use_artifact:
        artifact_file.parent.mkdir(parents=True, exist_ok=True)
        save_model_artifacts(str(artifact_file), movies_df, vectorizer, vectors, title_to_index)
    return movies_df, vectorizer, vectors, title_to_index


st.title("Movie Recommender Pro")
st.caption(
    "Fast hybrid recommendations: content similarity + movie quality signals (rating, popularity, votes)."
)

with st.sidebar:
    st.header("Settings")
    default_dataset = _safe_secret("DATASET_URL", os.getenv("DATASET_URL", ""))
    uploaded_csv = st.file_uploader("Upload dataset CSV", type=["csv"])
    dataset_path = st.text_input(
        "Dataset CSV path or URL",
        value=default_dataset,
        help="Use URL on Streamlit Cloud, or local path for local runs.",
    )
    vectorizer_name = st.selectbox("Vectorizer", ["tfidf", "count"], index=0)
    max_features = st.slider("Max features", 2000, 12000, 7000, 500)
    use_artifact = st.checkbox("Use cached artifact", value=False)
    artifact_path = st.text_input("Artifact path", value=".streamlit_cache/model.joblib")
    top_n = st.slider("Recommendations count", min_value=5, max_value=10, value=8, step=1)
    similarity_weight = st.slider("Content similarity weight", 0.60, 0.95, 0.85, 0.01)
    tmdb_api_key = st.text_input(
        "TMDB API key (optional)",
        value=_safe_secret("TMDB_API_KEY", os.getenv("TMDB_API_KEY", "")),
        type="password",
    )

if uploaded_csv is not None:
    dataset_source = uploaded_csv.getvalue()
elif dataset_path.strip():
    dataset_source = dataset_path.strip()
else:
    st.info("Upload a CSV file or provide a public CSV URL/path to start.")
    st.stop()

try:
    movies_df, _, vectors, title_to_index = build_or_load_engine(
        dataset_source=dataset_source,
        vectorizer_name=vectorizer_name,
        max_features=max_features,
        artifact_path=artifact_path,
        use_artifact=use_artifact,
    )
except FileNotFoundError:
    st.error("Dataset file not found. Verify the path in sidebar.")
    st.stop()
except Exception as exc:  # noqa: BLE001
    st.error(f"Failed to initialize engine: {exc}")
    st.stop()

if movies_df.empty:
    st.warning("No movies available after preprocessing.")
    st.stop()

genres = sorted({g.strip() for item in movies_df["genre_names"] for g in item.split(",") if g.strip()})
min_year = int(movies_df["release_year"].min())
max_year = int(movies_df["release_year"].max())

st.markdown("### Filters")
f1, f2, f3 = st.columns(3)
with f1:
    genre_filter = st.selectbox("Genre", ["All"] + genres, index=0)
with f2:
    year_range = st.slider("Release year range", min_year, max_year, (min_year, max_year))
with f3:
    min_vote = st.slider("Minimum rating", 0.0, 10.0, 5.0, 0.1)

tab_reco, tab_trending, tab_data = st.tabs(["Recommendations", "Trending", "Dataset"])

with tab_reco:
    st.subheader("Find Similar Movies")
    query = st.text_input("Search movie title", value="")
    movie_list = sorted(movies_df["title"].tolist())
    if query.strip():
        options = [title for title in movie_list if query.lower() in title.lower()][:300]
        if not options:
            options = movie_list[:300]
    else:
        options = movie_list[:300]

    selected_movie = st.selectbox("Select movie", options=options, index=0)
    if st.button("Recommend", type="primary"):
        try:
            ranked = get_hybrid_recommendations(
                movie_name=selected_movie,
                movies_df=movies_df,
                vectors=vectors,
                title_to_index=title_to_index,
                top_n=top_n,
                similarity_weight=similarity_weight,
                genre_filter=genre_filter,
                year_range=year_range,
                min_vote=min_vote,
            )
            results = format_recommendations(
                ranked_items=ranked,
                movies_df=movies_df,
                poster_fetcher=lambda movie_id: fetch_poster_url(movie_id, tmdb_api_key),
            )
            st.success(f"Top {len(results)} recommendations for {selected_movie}")
            _render_cards(results)
            with st.expander("Structured Output"):
                st.json(results)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Recommendation failed: {exc}")

with tab_trending:
    st.subheader("Trending / Popular Picks")
    trending_idx = get_trending_movies(
        movies_df=movies_df,
        top_n=top_n,
        genre_filter=genre_filter,
        year_range=year_range,
        min_vote=min_vote,
    )
    trending_ranked = [(idx, 0.0, float(movies_df.iloc[idx]["quality_score"])) for idx in trending_idx]
    trending = format_recommendations(
        ranked_items=trending_ranked,
        movies_df=movies_df,
        poster_fetcher=lambda movie_id: fetch_poster_url(movie_id, tmdb_api_key),
    )
    _render_cards(trending)
    with st.expander("Structured Output"):
        st.json(trending)

with tab_data:
    st.subheader("Dataset Snapshot")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Movies", f"{len(movies_df):,}")
    d2.metric("Genres", f"{len(genres):,}")
    d3.metric("Year range", f"{min_year}-{max_year}")
    d4.metric("Average rating", f"{movies_df['vote_average'].mean():.2f}")
    st.dataframe(
        movies_df[["title", "genre_names", "release_year", "vote_average", "runtime"]].head(100),
        use_container_width=True,
    )
