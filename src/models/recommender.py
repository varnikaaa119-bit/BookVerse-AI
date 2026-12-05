

# ======================================================
# BOOKVERSE AI - RECOMMENDATION ENGINE
# ======================================================

import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class BookRecommender:

    def __init__(self):
        self.books = None
        self.tfidf = None
        self.tfidf_matrix = None

    # --------------------------------------------------
    # 1. CLEAN TEXT
    # --------------------------------------------------

    @staticmethod
    def clean_text(value):

        if pd.isna(value):
            return ""

        value = str(value).lower()

        value = re.sub(
            r"[^a-z0-9\s]",
            " ",
            value
        )

        return re.sub(
            r"\s+",
            " ",
            value
        ).strip()

    # --------------------------------------------------
    # 2. PREPARE DATASET
    # --------------------------------------------------

    def prepare_data(self, df):

        df = df.copy()

        df.columns = (
            df.columns.astype(str)
            .str.lower()
            .str.strip()
            .str.replace(
                r"[^a-z0-9]+",
                "_",
                regex=True
            )
            .str.strip("_")
        )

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
            "cover": "thumbnail"
        }

        for old, new in aliases.items():

            if old in df.columns and new not in df.columns:
                df.rename(
                    columns={old: new},
                    inplace=True
                )

        if "title" not in df.columns:
            raise ValueError(
                "Dataset must have a title column."
            )

        optional = [
            "authors",
            "categories",
            "description",
            "average_rating",
            "ratings_count",
            "thumbnail"
        ]

        for col in optional:

            if col not in df.columns:
                df[col] = ""

        # Clean text columns
        for col in [
            "title",
            "authors",
            "categories",
            "description",
            "thumbnail"
        ]:

            df[col] = (
                df[col]
                .fillna("")
                .astype(str)
                .str.strip()
            )

        # Numeric conversion
        for col in [
            "average_rating",
            "ratings_count"
        ]:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            ).fillna(0)

        df["average_rating"] = (
            df["average_rating"].clip(0, 5)
        )

        df["ratings_count"] = (
            df["ratings_count"].clip(lower=0)
        )

        # Remove invalid books
        df = df[
            df["title"].str.strip() != ""
        ].copy()

        df = df.drop_duplicates(
            subset=["title", "authors"]
        ).reset_index(drop=True)

        if len(df) < 2:
            raise ValueError(
                "At least two valid books are required."
            )

        # Build text features
        df["combined_features"] = (
            "title " + df["title"].map(self.clean_text)
            + " author " + df["authors"].map(self.clean_text)
            + " genre " + df["categories"].map(self.clean_text)
            + " description " + df["description"].map(self.clean_text)
        )

        # Calculate Bayesian weighted ratings
        average = df["average_rating"].mean()

        threshold = df["ratings_count"].quantile(0.70)

        if threshold <= 0:
            df["weighted_rating"] = df["average_rating"]

        else:

            df["weighted_rating"] = (
                (
                    df["ratings_count"]
                    / (df["ratings_count"] + threshold)
                ) * df["average_rating"]
                +
                (
                    threshold
                    / (df["ratings_count"] + threshold)
                ) * average
            )

        self.books = df

        return self.books

    # --------------------------------------------------
    # 3. TRAIN CONTENT MODEL
    # --------------------------------------------------

    def fit(self):

        if self.books is None:
            raise ValueError(
                "Prepare data before training."
            )

        self.tfidf = TfidfVectorizer(
            stop_words="english",
            max_features=20000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        self.tfidf_matrix = self.tfidf.fit_transform(
            self.books["combined_features"]
        )

        return self

    # --------------------------------------------------
    # 4. RECOMMEND SIMILAR BOOKS
    # --------------------------------------------------

    def recommend(
        self,
        title,
        number=10,
        min_rating=0
    ):

        matches = self.books[
            self.books["title"].str.casefold()
            == title.casefold()
        ]

        if matches.empty:
            return pd.DataFrame()

        index = matches.index[0]

        similarity = cosine_similarity(
            self.tfidf_matrix[index],
            self.tfidf_matrix
        ).flatten()

        result = self.books.copy()

        result["similarity"] = similarity

        # Remove selected book
        result = result.drop(index=index)

        # Apply optional rating filter
        result = result[
            result["average_rating"] >= min_rating
        ]

        # Normalize rating to a 0-1 scale
        result["rating_score"] = (
            result["weighted_rating"] / 5
        ).clip(0, 1)

        # Hybrid-style content and rating ranking
        result["final_score"] = (
            0.80 * result["similarity"]
            +
            0.20 * result["rating_score"]
        )

        result = result.sort_values(
            "final_score",
            ascending=False
        )

        return result.head(number).reset_index(drop=True)

    # --------------------------------------------------
    # 5. POPULAR BOOKS
    # --------------------------------------------------

    def popular_books(self, number=12):

        return (
            self.books.sort_values(
                "weighted_rating",
                ascending=False
            ).head(number).reset_index(drop=True)
        )

    # --------------------------------------------------
    # 6. SEARCH BOOKS
    # --------------------------------------------------

    def search_books(self, query):

        query = str(query).strip().casefold()

        if not query:
            return self.books.head(0)

        mask = (
            self.books["title"].str.casefold().str.contains(
                query, regex=False
            )
            |
            self.books["authors"].str.casefold().str.contains(
                query, regex=False
            )
            |
            self.books["categories"].str.casefold().str.contains(
                query, regex=False
            )
        )

        return self.books[mask].head(30).reset_index(drop=True)
