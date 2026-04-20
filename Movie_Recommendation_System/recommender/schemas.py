from dataclasses import dataclass


@dataclass(frozen=True)
class MovieRecommendation:
    title: str
    poster_url: str | None
    genre: str
    description: str
    release_year: int
    vote_average: float
    similarity_score: float
    hybrid_score: float
