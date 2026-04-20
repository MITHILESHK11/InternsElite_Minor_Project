from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from recommender.data import load_and_prepare_movies
from recommender.engine import save_model_artifacts, train_content_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train and export movie recommendation artifacts.")
    parser.add_argument(
        "--dataset",
        default=r"C:\Users\DELL\Desktop\tmdb_movies_data.csv",
        help="Path to TMDB dataset CSV.",
    )
    parser.add_argument(
        "--output",
        default="artifacts/model.joblib",
        help="Output artifact file path.",
    )
    parser.add_argument(
        "--vectorizer",
        default="tfidf",
        choices=["tfidf", "count"],
        help="Vectorizer type.",
    )
    parser.add_argument("--max-features", default=7000, type=int, help="Maximum vocabulary size.")
    return parser.parse_args()


def main():
    args = parse_args()
    movies_df = load_and_prepare_movies(args.dataset)
    vectorizer, vectors, title_to_index = train_content_model(
        movies_df=movies_df,
        vectorizer_name=args.vectorizer,
        max_features=args.max_features,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_model_artifacts(
        path=str(output_path),
        movies_df=movies_df,
        vectorizer=vectorizer,
        vectors=vectors,
        title_to_index=title_to_index,
    )
    print(f"Saved artifact: {output_path.resolve()}")
    print(f"Movies: {len(movies_df)} | Vectors shape: {vectors.shape}")


if __name__ == "__main__":
    main()
