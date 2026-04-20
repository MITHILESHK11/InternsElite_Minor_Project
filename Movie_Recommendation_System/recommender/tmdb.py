from __future__ import annotations

from functools import lru_cache

import requests


PLACEHOLDER_POSTER = "https://via.placeholder.com/500x750?text=No+Poster"


@lru_cache(maxsize=4096)
def fetch_poster_url(movie_id: int, api_key: str | None, timeout: int = 5) -> str:
    if not api_key:
        return PLACEHOLDER_POSTER

    endpoint = f"https://api.themoviedb.org/3/movie/{movie_id}"
    params = {"api_key": api_key, "language": "en-US"}

    try:
        response = requests.get(endpoint, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        poster_path = payload.get("poster_path")
        if not poster_path:
            return PLACEHOLDER_POSTER
        return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except requests.RequestException:
        return PLACEHOLDER_POSTER
