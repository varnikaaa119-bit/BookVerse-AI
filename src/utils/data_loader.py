
from pathlib import Path
import os
import pandas as pd

from src.models.recommender import BookRecommender


# Project root directory
ROOT = Path(__file__).resolve().parents[2]


def normalize_columns(columns):
    """Normalize column names for reliable dataset validation."""
    return (
        pd.Index(columns)
        .astype(str)
        .str.lower()
        .str.strip()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )


def validate_dataset(path):
    """Check whether a CSV actually contains book dataset columns."""

    try:
        preview = pd.read_csv(
            path,
            encoding="utf-8",
            nrows=5,
            on_bad_lines="skip"
        )

        columns = set(normalize_columns(preview.columns))

        valid_title_columns = {
            "title",
            "book_title",
            "book_name",
            "name"
        }

        if not columns.intersection(valid_title_columns):
            return False

        return True

    except Exception:
        return False


def find_dataset():

    candidates = []

    # 1. User-configured dataset path
    custom_path = os.getenv("BOOKVERSE_DATA_PATH")

    if custom_path:
        candidates.append(Path(custom_path).expanduser())

    # 2. Project dataset
    candidates.append(ROOT / "data" / "books.csv")

    # 3. Dataset in project root
    candidates.append(ROOT / "books.csv")

    # 4. Original Downloads dataset
    candidates.append(
        Path(
            r"C:\Users\Acer\Documents\Downloads\archive\books.csv"
        )
    )

    checked_paths = []

    for path in candidates:

        if not path.is_file():
            continue

        checked_paths.append(str(path))

        if validate_dataset(path):
            print(f"Valid book dataset found: {path}")
            return path

        print(f"Skipping invalid CSV file: {path}")

    raise FileNotFoundError(
        "No valid book dataset was found.\n"
        "Please check these locations:\n"
        + "\n".join(checked_paths)
        + "\n\nThe CSV must contain a title column."
    )


def load_recommender():

    data_path = find_dataset()

    df = pd.read_csv(
        data_path,
        encoding="utf-8",
        on_bad_lines="skip"
    )

    if df.empty:
        raise ValueError("The book dataset is empty.")

    # Validate actual book data
    normalized = set(normalize_columns(df.columns))

    if not normalized.intersection(
        {"title", "book_title", "book_name", "name"}
    ):
        raise ValueError(
            "Invalid dataset: a book title column was not found."
        )

    print("\nDataset loaded successfully!")
    print("Dataset path:", data_path)
    print("Total rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("\nDataset preview:")
    print(df.head())

    # Prepare recommendation engine
    model = BookRecommender()

    model.prepare_data(df)

    model.fit()

    print("\nBookVerse recommendation model trained successfully!")

    return model


if __name__ == "__main__":

    recommender = load_recommender()

    print("Model is ready!")
