# Movie Recommender Pro

Hybrid movie recommendation app built with Streamlit.

## Features
- Content-based similarity from metadata (`genres`, `keywords`, `cast`, `director`, `overview`)
- Hybrid ranking with quality signals (`vote_average`, `popularity`, `vote_count`)
- Streamlit UI with filters, trending tab, and structured JSON output
- TMDB poster support with graceful fallback
- Works locally and on Streamlit Cloud

## Project Structure

```text
ZOHO2/
  app.py
  requirements.txt
  .streamlit/
    config.toml
    secrets.toml.example
  scripts/
    train_model.py
  notebooks/
    movie_recommender_training_colab.ipynb
  recommender/
    data.py
    engine.py
    schemas.py
    tmdb.py
```

## Local Run (PowerShell)

```powershell
cd C:\Users\DELL\Desktop\ZOHO2
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

In app sidebar, provide dataset by either:
- Uploading CSV (`tmdb_movies_data.csv`)
- Path/URL in `Dataset CSV path or URL`

## Deploy on Streamlit Cloud

1. Push this project to GitHub.
2. In Streamlit Cloud:
   - New app -> pick your repo
   - Main file path: `app.py`
3. Add Secrets in Streamlit Cloud (`App settings -> Secrets`):

```toml
TMDB_API_KEY = "your_tmdb_api_key"
DATASET_URL = "https://raw.githubusercontent.com/<user>/<repo>/main/data/tmdb_movies_data.csv"
```

4. Deploy.

### Dataset options for Cloud
- Best: commit dataset under `data/` in your repo (if size/license allows).
- Or host CSV at a public URL and set `DATASET_URL` secret.
- Or upload dataset through app UI each session.

## Train Artifact (Optional)

```powershell
python scripts\train_model.py --dataset "C:\Users\DELL\Desktop\tmdb_movies_data.csv" --output "artifacts\model.joblib" --vectorizer tfidf --max-features 7000
```

On Streamlit Cloud, artifact caching is optional; app can train in-memory from dataset source.

## Expected Dataset Columns

- `id`
- `original_title`
- `overview`
- `genres`
- `keywords`
- `cast`
- `director`
- `release_year`
- `vote_average`
- `vote_count`
- `runtime`
- `popularity`

