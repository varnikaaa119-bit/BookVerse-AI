# BookVerse AI

[![BookVerse checks](https://github.com/varnikaaa119-bit/BookVerse-AI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/varnikaaa119-bit/BookVerse-AI/actions/workflows/tests.yml)

**Discover your next chapter with machine-learning-powered book recommendations.**

BookVerse AI is a Streamlit application that helps readers discover books, explore a catalogue, view popular titles and understand recommendation signals. It uses a content-based TF-IDF model with a weighted-rating ranking component.

<p align="center">
  <a href="https://my-bookverse-ai.streamlit.app/"><strong>Open the live application</strong></a>
  ·
  <a href="https://github.com/varnikaaa119-bit/BookVerse-AI"><strong>View source code</strong></a>
</p>

## Features

- **Book recommendations:** TF-IDF text features and cosine similarity.
- **Hybrid ranking:** combines content similarity (80%) and weighted rating quality (20%).
- **Catalogue search:** search by title, author, category, description or publisher when those fields are present.
- **Popular reads:** rank titles using a Bayesian-style weighted rating.
- **Analytics:** inspect rating distributions, author counts and metadata coverage.
- **Book covers:** retrieve covers through Google Books and Open Library, with an in-memory generated fallback.
- **Responsive layout:** desktop, tablet and mobile-oriented CSS refinements.
- **Automated tests:** pytest suite and GitHub Actions workflow.

## How the recommendation model works

1. The data loader locates and validates `data/books.csv`.
2. The recommender normalizes column names, cleans values, removes rows without titles and removes duplicate title/author pairs.
3. Available title, author, category, description, publisher, language and publication-year fields are combined into a text document.
4. `TfidfVectorizer` converts the documents into sparse numerical feature vectors.
5. Cosine similarity compares the selected book with the rest of the catalogue.
6. A Bayesian-style weighted rating balances each book's average rating against the catalogue average and its rating count.
7. The final ranking score is:

   ```text
   final_score = 0.80 * similarity + 0.20 * rating_score
   ```

The recommendation cards display **Content Match** (cosine similarity). The final ordering also considers weighted rating, so Content Match and final ranking score are not the same metric.

The model is trained from the CSV when the Streamlit process starts and cached for that process. There is no separately saved pre-trained model artifact.

## Dataset limitations

The committed Goodreads CSV contains titles, authors, average ratings, rating counts, ISBN identifiers and additional catalogue fields such as publisher, language and publication date. It does **not** currently contain populated genre/category or description metadata.

As a result:
- Recommendations currently depend mainly on title and author text, with available publisher/language/year information as additional context.
- Genre and description features are supported by the model but only become informative when the dataset contains reliable values.
- The Analytics page reports metadata coverage so missing fields are visible rather than implied to be available.

Collaborative filtering, user accounts, personal reading histories and feedback-trained personalization are not currently implemented.

## Technology stack

| Area | Tools |
|---|---|
| Language | Python |
| Application | Streamlit |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn, TF-IDF, cosine similarity |
| Visualization | Plotly |
| Book covers | Requests, Google Books API, Open Library Covers |
| Image processing | Pillow |
| Testing | pytest, GitHub Actions |

## Project structure

```text
BookVerse-AI/
├── .github/
│   └── workflows/
│       └── tests.yml
├── assets/
│   └── style.css
├── data/
│   └── books.csv
├── src/
│   ├── app.py
│   ├── models/
│   │   └── recommender.py
│   └── utils/
│       └── data_loader.py
├── tests/
│   └── test_recommender.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/varnikaaa119-bit/BookVerse-AI.git
cd BookVerse-AI
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv venv
.\\venv\\Scripts\\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run src/app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`.

## Run tests

```bash
python -m pytest -q
```

The GitHub Actions workflow runs the same test command on pushes to the audit branch and on pull requests targeting `main`.

## Deployment

The existing public deployment is hosted on Streamlit Community Cloud:

**[https://my-bookverse-ai.streamlit.app/](https://my-bookverse-ai.streamlit.app/)**

The configured app entry point is `src/app.py`, and dependencies are installed from `requirements.txt`. The dataset is committed at `data/books.csv`, so deployment does not depend on a local Windows path.

Changes on `audit/cleanup-2026-12-08` do not change the production app when Streamlit Cloud is connected to `main`. Review and merge the pull request only after tests and deployment checks pass and the project owner approves.

If the deployed app does not reflect a merged change, inspect the app's deployment logs and reboot it from Streamlit Community Cloud.

## Roadmap

- Add verified genre, category and description metadata.
- Evaluate recommendation quality using a suitable labelled or interaction dataset (for example Precision@K, Recall@K and NDCG@K).
- Explore collaborative filtering once user-item interaction data is available.
- Add optional accounts, saved books, reading history and feedback.
- Expand tests for data quality, model behavior and the Streamlit user journey.

## Author

**Varnika Srivastava**
