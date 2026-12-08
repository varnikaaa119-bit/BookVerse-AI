# ======================================================
# BOOKVERSE AI - RECOMMENDATION ENGINE
# ======================================================

import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class BookRecommender:
    """Content-based book recommender with Bayesian-style rating ranking."""

    TEXT_COLUMNS = (
        "title",
        "authors",
        "categories",
        "description",
        "publisher",
        "language_code",
    )

    def __init__(self):
        self.books = None
        self.tfidf = None
        self.tfidf_matrix = None

    @staticmethod
    def clean_text(value):
        """Normalize missing values and punctuation before vectorization."""
        if pd.isna(value):
            return ""
        value = str(value).lower()
        value = re.sub(r"[^a-z0-9\s]", " ", value)
        return re.sub(r"\s+", " ", value).strip()

    @staticmethod
    def _normalize_columns(df):
        df = df.copy()
        df.columns = (
            df.columns.astype(str)
            .str.lower()
            .str.strip()
            .str.replace(r"[^a-z0-9]+", "_", regex=True)
            .str.strip("_")
        )
        return df

    def prepare_data(self, df):
        """Clean the catalogue and build text and rating features."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Dataset must be a pandas DataFrame.")
        if df.empty:
            raise ValueError("Dataset is empty.")

        df = self._normalize_columns(df)

        aliases = {
            "book_title": "title",
            "book_name": "title",
            "name": "title",
            "author": "authors",
            "book_author": "authors",
            "genre": "categories",
            "genres": "categories",
            "category": "categories",
            "summary": "description",
            "rating": "average_rating",
            "ratings": "average_rating",
            "num_ratings": "ratings_count",
            "ratingscount": "ratings_count",
            "image_url": "thumbnail",
            "cover": "thumbnail",
            "language": "language_code",
            "publication_year": "published_year",
            "year": "published_year",
        }
        for old, new in aliases.items():
            if old in df.columns and new not in df.columns:
                df = df.rename(columns={old: new})

        if "title" not in df.columns:
            raise ValueError("Dataset must have a title column.")

        optional_text = [
            "authors", "categories", "description", "thumbnail",
            "publisher", "language_code", "published_year",
        ]
        for column in optional_text:
            if column not in df.columns:
                df[column] = ""

        for column in optional_text + ["title"]:
            df[column] = df[column].fillna("").astype(str).str.strip()

        # Extract a year when the source has a full publication date.
        if "publication_date" in df.columns:
            date_year = pd.to_datetime(
                df["publication_date"], errors="coerce", format="mixed"
            ).dt.year
            missing_year = df["published_year"].eq("")
            df.loc[missing_year, "published_year"] = (
                date_year.loc[missing_year].astype("Int64").astype("string").fillna("")
            )

        for column in ("average_rating", "ratings_count"):
            if column not in df.columns:
                df[column] = 0
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            ).fillna(0)

        df["average_rating"] = df["average_rating"].clip(0, 5)
        df["ratings_count"] = df["ratings_count"].clip(lower=0)

        df = df.loc[df["title"].str.strip().ne("")].copy()
        df = df.drop_duplicates(
            subset=["title", "authors"]
        ).reset_index(drop=True)

        if len(df) < 2:
            raise ValueError("At least two valid books are required.")

        # Preserve the original title/author/category/description signals.
        # Publisher, language and publication year add useful context when present.
        df["combined_features"] = (
            "title " + df["title"].map(self.clean_text)
            + " author " + df["authors"].map(self.clean_text)
            + " genre " + df["categories"].map(self.clean_text)
            + " description " + df["description"].map(self.clean_text)
            + " publisher " + df["publisher"].map(self.clean_text)
            + " language " + df["language_code"].map(self.clean_text)
            + " year " + df["published_year"].map(self.clean_text)
        )

        global_mean = float(df["average_rating"].mean())
        rating_count_prior = float(df["ratings_count"].quantile(0.70))

        if rating_count_prior <= 0:
            df["weighted_rating"] = df["average_rating"]
        else:
            denominator = df["ratings_count"] + rating_count_prior
            df["weighted_rating"] = (
                (df["ratings_count"] / denominator) * df["average_rating"]
                + (rating_count_prior / denominator) * global_mean
            )

        df["weighted_rating"] = df["weighted_rating"].clip(0, 5)
        self.books = df
        self.tfidf = None
        self.tfidf_matrix = None
        return self.books

    def fit(self):
        """Fit TF-IDF features for the prepared catalogue."""
        if self.books is None:
            raise ValueError("Prepare data before training.")

        self.tfidf = TfidfVectorizer(
            stop_words="english",
            max_features=20000,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.tfidf.fit_transform(
            self.books["combined_features"]
        )
        return self

    def recommend(self, title, number=10, min_rating=0):
        """Return ranked recommendations and their score components."""
        if self.books is None or self.tfidf_matrix is None:
            raise ValueError("Prepare data and fit the model before recommending.")
        if not isinstance(title, str) or not title.strip():
            return pd.DataFrame()
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            raise ValueError("number must be a positive integer.")
        try:
            min_rating = float(min_rating)
        except (TypeError, ValueError) as exc:
            raise ValueError("min_rating must be a number between 0 and 5.") from exc
        if not 0 <= min_rating <= 5:
            raise ValueError("min_rating must be between 0 and 5.")

        matches = self.books["title"].str.casefold().eq(title.strip().casefold())
        if not matches.any():
            return pd.DataFrame()

        index = self.books.index[matches][0]
        similarity = cosine_similarity(
            self.tfidf_matrix[index], self.tfidf_matrix
        ).ravel()

        result = self.books.copy()
        result["similarity"] = similarity
        result = result.drop(index=index)
        result = result.loc[result["average_rating"] >= min_rating].copy()

        result["rating_score"] = (result["weighted_rating"] / 5).clip(0, 1)
        result["final_score"] = (
            0.80 * result["similarity"] + 0.20 * result["rating_score"]
        )
        return (
            result.sort_values(
                ["final_score", "similarity", "weighted_rating"],
                ascending=False,
                kind="stable",
            )
            .head(number)
            .reset_index(drop=True)
        )

    def popular_books(self, number=12):
        if self.books is None:
            raise ValueError("Prepare data before requesting popular books.")
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            raise ValueError("number must be a positive integer.")
        return (
            self.books.sort_values(
                ["weighted_rating", "ratings_count"],
                ascending=False,
                kind="stable",
            )
            .head(number)
            .reset_index(drop=True)
        )

    def search_books(self, query):
        if self.books is None:
            raise ValueError("Prepare data before searching the catalogue.")
        query = str(query).strip().casefold()
        if not query:
            return self.books.head(0)

        searchable = [
            column for column in (
                "title", "authors", "categories", "description", "publisher"
            )
            if column in self.books.columns
        ]
        mask = pd.Series(False, index=self.books.index)
        for column in searchable:
            mask |= self.books[column].str.casefold().str.contains(
                query, regex=False, na=False
            )
        return self.books.loc[mask].head(30).reset_index(drop=True)

    def metadata_coverage(self):
        """Report how much usable metadata is available in the catalogue."""
        if self.books is None:
            raise ValueError("Prepare data before checking metadata coverage.")
        fields = {
            "Authors": "authors",
            "Genres/categories": "categories",
            "Descriptions": "description",
            "Publisher": "publisher",
            "Language": "language_code",
            "Publication year": "published_year",
        }
        total = len(self.books)
        return {
            label: {
                "available": int(self.books[column].astype(str).str.strip().ne("").sum()),
                "total": total,
                "percentage": round(
                    100 * self.books[column].astype(str).str.strip().ne("").mean(), 1
                ),
            }
            for label, column in fields.items()
        }
