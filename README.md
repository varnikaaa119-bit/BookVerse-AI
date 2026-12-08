# BookVerse AI

**Discover your next chapter with machine-learning-powered book recommendations.**

BookVerse AI is an interactive book discovery application built with Python, Streamlit and scikit-learn. It helps readers explore a book catalogue, find titles similar to a book they enjoy, browse popular reads and inspect catalogue analytics.

- **Live application:** https://my-bookverse-ai.streamlit.app/
- **Source code:** https://github.com/varnikaaa119-bit/BookVerse-AI

## Features

- **Content-based recommendations** using TF-IDF text features and cosine similarity.
- **Hybrid ranking** that combines content similarity (80%) with a Bayesian-style weighted rating score (20%).
- **Book discovery** through title, author and category search.
- **Popular reads** ranked using weighted ratings.
- **Interactive analytics** for rating distribution and author catalogue counts.
- **Book cover retrieval** through Google Books and Open Library, with a generated fallback cover when an image is unavailable. The fallback is generated in memory by the application; no placeholder image asset is required.
- **Responsive Streamlit interface** with a custom dark theme and interactive book cards.

> **Dataset note:** The committed CSV currently includes book titles, authors, average ratings, rating counts and ISBN identifiers. It does not currently provide populated genre/category or description fields, so those optional features are supported by the application but may not contribute to recommendations until such metadata is added.

## How recommendations work

1. The data loader locates and validates `data/books.csv`.
2. The recommender normalizes column names, cleans text, removes invalid rows and duplicate title/author pairs.
3. Text from the available title, author, category and description fields is combined into a feature document for each book.
4. `TfidfVectorizer` converts those documents into numerical feature vectors.
5. Cosine similarity identifies books with similar content.
6. A weighted rating score helps rank books using both average rating and the number of ratings.
7. The final ranking combines similarity and rating quality:

   `final_score = 0.80 × similarity + 0.20 × rating_score`

The model is initialized when the Streamlit app starts and cached for the active application process.

## Technology stack

| Area | Tools |
|---|---|
| Language | Python |
| App framework | Streamlit |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn, TF-IDF, cosine similarity |
| Visualizations | Plotly |
| Book cover lookup | Requests, Google Books API, Open Library Covers |
| Image processing | Pillow |
| Tests | pytest |

## Project structure

```text
BookVerse-AI/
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
.\venv\Scripts\Activate.ps1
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

### 4. Check the dataset

The repository includes `data/books.csv`. The CSV must contain a book title field (the current dataset uses `title`).

If you want to use a different CSV, set `BOOKVERSE_DATA_PATH` to its path before launching the app.

**Windows PowerShell**

```powershell
$env:BOOKVERSE_DATA_PATH = "C:\path\to\your\books.csv"
```

**macOS / Linux**

```bash
export BOOKVERSE_DATA_PATH="/path/to/your/books.csv"
```

### 5. Start the application

```bash
streamlit run src/app.py
```

Streamlit will print a local URL (usually http://localhost:8501) in the terminal.

## Deploy on Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Choose **Create app** and select this repository.
4. Set the branch to `main`.
5. Set **Main file path** to `src/app.py`.
6. Deploy the app.

The dependency installer reads `requirements.txt`. The dataset is committed at `data/books.csv`, so no local Windows file path is required for cloud deployment.

**Existing deployment:** [my-bookverse-ai.streamlit.app](https://my-bookverse-ai.streamlit.app/)

When a new commit is pushed to the connected branch, Streamlit Community Cloud normally detects it and rebuilds the app. If it does not, use the app management menu to reboot the app and inspect its logs.

## Run tests

Install the project dependencies, then run:

```bash
pytest -q
```

## Dataset and deployment considerations

- Keep the dataset in `data/books.csv` or configure `BOOKVERSE_DATA_PATH`.
- Do not commit virtual environments, cache folders, private credentials or Streamlit secrets.
- Book cover lookup uses external services and therefore requires network access. A fallback cover is generated when a cover cannot be retrieved.
- The current dataset does not contain genre/description values; add reliable metadata if you want those fields to influence recommendations and analytics.

## Future enhancements

- Add genre, description and richer book metadata.
- Explore collaborative or hybrid user-item recommendation methods.
- Add user accounts, saved books and reading history.
- Add recommendation feedback and evaluation metrics.
- Add automated deployment checks and expanded test coverage.

## Author

**Varnika Srivastava**

---

If BookVerse AI helps you discover a good read, consider starring the repository.
