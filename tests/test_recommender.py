import pandas as pd
import pytest

from src.models.recommender import BookRecommender
from src.utils.data_loader import validate_dataset


@pytest.fixture
def sample_books():
    return pd.DataFrame(
        {
            "title": [
                "The Hobbit",
                "The Fellowship of the Ring",
                "The Two Towers",
                "A Brief History of Time",
                "The Hobbit",  # duplicate title/author should be removed
            ],
            "authors": [
                "J. R. R. Tolkien",
                "J. R. R. Tolkien",
                "J. R. R. Tolkien",
                "Stephen Hawking",
                "J. R. R. Tolkien",
            ],
            "average_rating": [4.8, 4.7, 4.6, 4.2, 4.8],
            "ratings_count": [1000, 900, 800, 700, 1000],
            "description": [
                "A fantasy adventure about a hobbit and a dragon",
                "A fantasy quest to destroy a powerful ring",
                "A fantasy journey through Middle-earth",
                "An introduction to cosmology and the universe",
                "A fantasy adventure about a hobbit and a dragon",
            ],
        }
    )


def build_model(sample_books):
    model = BookRecommender()
    model.prepare_data(sample_books)
    model.fit()
    return model


def test_prepare_data_normalizes_columns_and_removes_duplicates(sample_books):
    model = BookRecommender()
    books = model.prepare_data(sample_books)

    assert "combined_features" in books.columns
    assert len(books) == 4
    assert books["title"].notna().all()
    assert books["average_rating"].between(0, 5).all()
    assert books["weighted_rating"].between(0, 5).all()


def test_prepare_data_accepts_book_title_alias():
    data = pd.DataFrame(
        {
            "Book Title": ["First Story", "Second Story"],
            "Author": ["Writer One", "Writer Two"],
            "Rating": [4.0, 4.5],
        }
    )

    model = BookRecommender()
    books = model.prepare_data(data)

    assert books["title"].tolist() == ["First Story", "Second Story"]
    assert "authors" in books.columns


def test_prepare_data_requires_title_column():
    model = BookRecommender()

    with pytest.raises(ValueError, match="title column"):
        model.prepare_data(pd.DataFrame({"author": ["Unknown"]}))


def test_recommend_returns_similar_books_without_selected_title(sample_books):
    model = build_model(sample_books)

    recommendations = model.recommend("The Hobbit", number=3)

    assert not recommendations.empty
    assert "The Hobbit" not in recommendations["title"].tolist()
    assert recommendations["final_score"].is_monotonic_decreasing
    assert len(recommendations) <= 3


def test_recommend_unknown_title_returns_empty_dataframe(sample_books):
    model = build_model(sample_books)

    recommendations = model.recommend("A title that is not in the catalogue")

    assert recommendations.empty


def test_recommend_respects_minimum_rating(sample_books):
    model = build_model(sample_books)

    recommendations = model.recommend(
        "The Hobbit",
        number=10,
        min_rating=4.7,
    )

    assert (recommendations["average_rating"] >= 4.7).all()


def test_search_books_is_case_insensitive(sample_books):
    model = BookRecommender()
    model.prepare_data(sample_books)

    results = model.search_books("TOLKIEN")

    assert not results.empty
    assert results["authors"].str.contains("Tolkien").all()


def test_validate_dataset_checks_for_title_column(tmp_path):
    valid_csv = tmp_path / "valid_books.csv"
    invalid_csv = tmp_path / "not_books.csv"

    pd.DataFrame({"title": ["Book One"], "authors": ["Author One"]}).to_csv(
        valid_csv, index=False
    )
    pd.DataFrame({"product": ["Item One"]}).to_csv(invalid_csv, index=False)

    assert validate_dataset(valid_csv) is True
    assert validate_dataset(invalid_csv) is False


def test_prepare_data_uses_available_catalogue_metadata():
    data = pd.DataFrame(
        {
            "title": ["First Story", "Second Story"],
            "author": ["Writer One", "Writer Two"],
            "publisher": ["North Press", "South Press"],
            "language_code": ["eng", "en-US"],
            "publication_date": ["2001-04-02", "2010-09-12"],
        }
    )
    model = BookRecommender()
    books = model.prepare_data(data)

    assert books["published_year"].tolist() == ["2001", "2010"]
    assert "north press" in books.loc[0, "combined_features"]
    assert "eng" in books.loc[0, "combined_features"]


def test_recommend_rejects_invalid_limits(sample_books):
    model = build_model(sample_books)

    with pytest.raises(ValueError, match="positive integer"):
        model.recommend("The Hobbit", number=0)

    with pytest.raises(ValueError, match="between 0 and 5"):
        model.recommend("The Hobbit", min_rating=6)


def test_recommend_requires_fitted_model(sample_books):
    model = BookRecommender()
    model.prepare_data(sample_books)

    with pytest.raises(ValueError, match="fit the model"):
        model.recommend("The Hobbit")


def test_search_books_includes_publisher(sample_books):
    sample_books["publisher"] = [
        "North Press", "South Press", "North Press", "Science House", "North Press"
    ]
    model = build_model(sample_books)

    results = model.search_books("science house")

    assert results["title"].tolist() == ["A Brief History of Time"]


def test_metadata_coverage_reports_missing_genres(sample_books):
    model = build_model(sample_books)

    coverage = model.metadata_coverage()

    assert coverage["Genres/categories"]["available"] == 0
    assert coverage["Genres/categories"]["percentage"] == 0.0
    assert coverage["Authors"]["available"] == 4


def test_popular_books_rejects_invalid_limit(sample_books):
    model = build_model(sample_books)

    with pytest.raises(ValueError, match="positive integer"):
        model.popular_books(0)
