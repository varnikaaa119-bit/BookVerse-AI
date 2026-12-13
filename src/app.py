# ==========================================================
# BOOKVERSE AI - STREAMLIT APPLICATION
# ==========================================================

import base64
import html
import io
import re
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import plotly.express as px
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.data_loader import load_recommender

st.set_page_config(
    page_title="BookVerse AI | Discover Your Next Chapter",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = ROOT / "assets" / "style.css"
if CSS_PATH.exists():
    st.markdown(
        f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )

# Fix low-contrast Streamlit success messages and keep the existing theme.
st.markdown(
    """
    <style>
    div[data-testid="stAlert"][kind="success"] {
        background: rgba(34, 197, 94, .13) !important;
        border: 1px solid rgba(74, 222, 128, .38) !important;
    }
    div[data-testid="stAlert"][kind="success"] p,
    div[data-testid="stAlert"][kind="success"] div {
        color: #dcfce7 !important;
        opacity: 1 !important;
    }
    .book-card { height: 100%; }
    .book-cover-container {
        height: 260px;
        display: flex;
        align-items: center;
        justify-content: center;
        overflow: hidden;
        border-radius: 12px;
        background: #171c35;
    }
    .book-cover {
        width: 100%;
        height: 100%;
        object-fit: contain;
        display: block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training the BookVerse recommendation model...")
def get_model():
    return load_recommender()


try:
    model = get_model()
    books = model.books.copy()
except Exception as exc:
    st.error(f"Unable to load the recommendation model: {exc}")
    st.stop()

# Defensive defaults for the Goodreads CSV, which does not contain genres.
for col, default in {
    "title": "", "authors": "", "categories": "", "description": "",
    "isbn": "", "isbn13": "", "thumbnail": "", "average_rating": 0,
    "ratings_count": 0,
}.items():
    if col not in books.columns:
        books[col] = default

for col in ["title", "authors", "categories", "description", "isbn", "isbn13", "thumbnail"]:
    books[col] = books[col].fillna("").astype(str).str.strip()

for col in ["average_rating", "ratings_count"]:
    books[col] = pd.to_numeric(books[col], errors="coerce").fillna(0)


def plain(value, fallback=""):
    if value is None:
        return fallback
    try:
        if pd.isna(value):
            return fallback
    except (TypeError, ValueError):
        pass
    value = str(value).strip()
    return value if value else fallback


def escaped(value, fallback=""):
    return html.escape(plain(value, fallback), quote=True)


def make_placeholder():
    """Create a local image so missing covers never show broken-image icons."""
    image = Image.new("RGB", (420, 620), "#171c35")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
        small = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()

    draw.rounded_rectangle((25, 25, 395, 595), radius=22, outline="#9b72ff", width=4)
    draw.text((210, 270), "BOOKVERSE", fill="#e9dfff", font=font, anchor="mm")
    draw.text((210, 325), "Cover unavailable", fill="#a6a9c4", font=small, anchor="mm")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


PLACEHOLDER_BYTES = make_placeholder()


def normalize_isbn(value):
    return re.sub(r"[^0-9Xx]", "", plain(value)).upper()


def image_bytes_from_url(url):
    try:
        response = requests.get(
            url,
            timeout=9,
            headers={"User-Agent": "Mozilla/5.0 BookVerseAI/1.0"},
        )
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if "image" not in content_type or not response.content:
            return None
        # Verify that the response really is a decodable image.
        with Image.open(io.BytesIO(response.content)) as img:
            img.verify()
        return response.content
    except (requests.RequestException, OSError, ValueError):
        return None


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_cover_bytes(isbn, isbn13, title, author):
    """
    Try Google Books by ISBN, Google Books by title/author,
    then Open Library by ISBN. Return image bytes, not an HTML placeholder URL.
    """
    isbn = normalize_isbn(isbn)
    isbn13 = normalize_isbn(isbn13)
    title = plain(title)
    author = plain(author)

    queries = []
    if isbn:
        queries.append(f"isbn:{isbn}")
    if isbn13 and isbn13 != isbn:
        queries.append(f"isbn:{isbn13}")
    if title:
        queries.append(f'intitle:"{title}"' + (f"+inauthor:{author}" if author else ""))

    for query in queries:
        try:
            response = requests.get(
                "https://www.googleapis.com/books/v1/volumes",
                params={"q": query, "maxResults": 5},
                timeout=8,
                headers={"User-Agent": "Mozilla/5.0 BookVerseAI/1.0"},
            )
            response.raise_for_status()
            items = response.json().get("items") or []

            for item in items:
                volume = item.get("volumeInfo", {})
                links = volume.get("imageLinks", {})
                cover_url = (
                    links.get("extraLarge")
                    or links.get("large")
                    or links.get("medium")
                    or links.get("thumbnail")
                    or links.get("smallThumbnail")
                )
                if cover_url:
                    cover_url = cover_url.replace("http://", "https://")
                    data = image_bytes_from_url(cover_url)
                    if data:
                        return data
        except (requests.RequestException, ValueError, TypeError):
            continue

    # Open Library uses ISBN directly; try both ISBN-13 and ISBN-10.
    for code in [isbn13, isbn]:
        if code:
            url = f"https://covers.openlibrary.org/b/isbn/{code}-L.jpg?default=false"
            data = image_bytes_from_url(url)
            if data:
                return data

    return PLACEHOLDER_BYTES


def get_cover_bytes(book):
    existing = plain(book.get("thumbnail"))
    if existing.startswith(("https://", "http://")):
        found = image_bytes_from_url(existing)
        if found:
            return found

    return fetch_cover_bytes(
        plain(book.get("isbn")),
        plain(book.get("isbn13")),
        plain(book.get("title")),
        plain(book.get("authors")),
    )


def rating_value(value):
    try:
        number = float(value)
        if pd.isna(number):
            return 0.0
        return min(5.0, max(0.0, number))
    except (TypeError, ValueError):
        return 0.0


def show_book_card(book, score=None):
    title = escaped(book.get("title"), "Untitled")
    author = escaped(book.get("authors"), "Unknown author")
    category = escaped(book.get("categories"), "Genre not listed")
    rating = rating_value(book.get("average_rating"))

    cover_b64 = base64.b64encode(get_cover_bytes(book)).decode("ascii")
    score_markup = ""
    if score is not None:
        try:
            score_number = float(score)
            if pd.notna(score_number):
                score_number = max(0.0, min(1.0, score_number))
                score_markup = (
                    f'<p class="match-score">✨ Content Match: {score_number * 100:.1f}%</p>'
                )
        except (TypeError, ValueError):
            pass

    card = f"""
    <div class="book-card">
      <div class="book-cover-container">
        <img class="book-cover"
             src="data:image/png;base64,{cover_b64}"
             alt="{title}" loading="lazy">
      </div>
      <div class="book-details">
        <h3>{title}</h3>
        <p>✍️ {author}</p>
        <p>📚 {category}</p>
        <p class="book-rating">⭐ {rating:.1f} / 5</p>
        {score_markup}
      </div>
    </div>
    """
    st.html(card)


def show_book_grid(data, columns=4, scores=None):
    if data is None or data.empty:
        st.info("No books found. Try another search or adjust the filters.")
        return

    rows = list(data.iterrows())
    columns = max(1, int(columns))

    for start in range(0, len(rows), columns):
        slots = st.columns(columns)
        for position, (index, book) in enumerate(rows[start:start + columns]):
            score = scores.get(index) if scores is not None else None
            with slots[position]:
                show_book_card(book, score)


def go_to_recommendations():
    st.session_state["page_navigation"] = "✨ AI Recommendations"


with st.sidebar:
    st.markdown(
        """
        <h1 style="font-family:Georgia;color:#B69AFF;font-size:29px;">
            📚 BookVerse AI
        </h1>
        <p style="color:#A6A9C4;">Your intelligent reading universe</p>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["🏠 Home", "✨ AI Recommendations", "🔎 Explore Library", "📊 Analytics"],
        key="page_navigation",
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("POWERED BY MACHINE LEARNING")
    st.caption("TF-IDF · Cosine Similarity · Weighted Ratings")


def hero_section():
    st.markdown(
        """
        <div class="hero-tag">✦ YOUR PERSONAL AI LIBRARY ✦</div>
        <h1>Discover Your<br>Next <span>Chapter.</span></h1>
        <p>Explore a universe of stories. Find books that match your interests
        through intelligent recommendations.</p>
        """,
        unsafe_allow_html=True,
    )


# HOME
if page == "🏠 Home":
    hero_section()

    c1, c2, c3, c4 = st.columns(4)
    author_count = books.loc[books["authors"] != "", "authors"].nunique()
    genre_count = books.loc[books["categories"] != "", "categories"].nunique()

    c1.metric("📚 Total Books", f"{len(books):,}")
    c2.metric("✍️ Authors", f"{author_count:,}")
    c3.metric("⭐ Average Rating", f"{books['average_rating'].mean():.2f}")
    c4.metric("🎭 Genres", f"{genre_count:,}")

    st.markdown('<div class="section-title">🔥 Popular Reads</div>', unsafe_allow_html=True)
    show_book_grid(model.popular_books(8), columns=4)

    st.markdown('<div class="section-title">✨ Explore Your Library</div>', unsafe_allow_html=True)
    st.button(
        "Explore AI Recommendations",
        use_container_width=True,
        on_click=go_to_recommendations,
    )


# AI RECOMMENDATIONS
elif page == "✨ AI Recommendations":
    hero_section()
    st.markdown(
        '<div class="section-title">✨ Find Your Next Favorite Book</div>',
        unsafe_allow_html=True,
    )

    title_options = sorted(
        books.loc[books["title"].str.strip() != "", "title"].drop_duplicates().tolist(),
        key=str.casefold,
    )

    if not title_options:
        st.warning("No book titles are available in the dataset.")
    else:
        selected = st.selectbox("Choose a book you like", title_options)
        col1, col2 = st.columns(2)
        with col1:
            number = st.slider("Number of recommendations", 3, 20, 8)
        with col2:
            min_rating = st.slider("Minimum book rating", 0.0, 5.0, 0.0, 0.5)

        if st.button(
            "✨ Generate AI Recommendations",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Finding books with similar stories..."):
                recommendations = model.recommend(
                    selected, number=number, min_rating=min_rating
                )

            if recommendations is None or recommendations.empty:
                st.warning("No matching recommendations found. Try lowering the minimum rating.")
            else:
                st.success(f"Found {len(recommendations)} books for you!")
                st.caption(
                    "Content Match shows TF-IDF cosine similarity. "
                    "The final ranking also considers the book's weighted rating."
                )
                st.markdown(
                    '<div class="section-title">Your Recommended Books</div>',
                    unsafe_allow_html=True,
                )
                scores = (
                    dict(zip(recommendations.index, recommendations["similarity"]))
                    if "final_score" in recommendations.columns
                    else None
                )
                show_book_grid(recommendations, columns=4, scores=scores)


# EXPLORE LIBRARY
elif page == "🔎 Explore Library":
    hero_section()
    st.markdown('<div class="section-title">🔎 Explore the Library</div>', unsafe_allow_html=True)

    query = st.text_input(
        "Search books or authors",
        placeholder="Try Harry Potter, Tolkien, Pride and Prejudice...",
    )

    results = model.search_books(query) if query.strip() else model.popular_books(40)
    st.caption(f"Showing {len(results)} books")
    show_book_grid(results, columns=4)


# ANALYTICS
elif page == "📊 Analytics":
    st.markdown('<div class="section-title">📊 BookVerse Analytics</div>', unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            books, x="average_rating", nbins=20,
            title="Book Rating Distribution",
            color_discrete_sequence=["#9B72FF"],
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        authors = (
            books.loc[books["authors"] != "", "authors"]
            .value_counts().head(10)
            .rename_axis("Author").reset_index(name="Books")
        )
        if not authors.empty:
            fig = px.bar(
                authors, x="Books", y="Author", orientation="h",
                title="Top 10 Authors", color="Books",
                color_continuous_scale="Purples",
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No author information is available.")

    st.info(
        "The current catalogue has limited descriptive metadata. "
        "Recommendations currently rely mainly on titles and authors; "
        "genre and description signals become useful when those fields are populated."
    )

    st.subheader("Catalogue Metadata Coverage")
    coverage = model.metadata_coverage()
    coverage_frame = pd.DataFrame(
        [
            {
                "Metadata": label,
                "Books with data": details["available"],
                "Total books": details["total"],
                "Coverage": f'{details["percentage"]:.1f}%',
            }
            for label, details in coverage.items()
        ]
    )
    st.dataframe(coverage_frame, hide_index=True, use_container_width=True)

    st.subheader("Dataset Preview")
    preview_cols = [
        col for col in ["title", "authors", "average_rating", "ratings_count", "isbn"]
        if col in books.columns
    ]
    st.dataframe(books[preview_cols].head(100), use_container_width=True)


st.markdown(
    """
    <div style="margin-top:60px;padding:30px;text-align:center;
                border-top:1px solid rgba(255,255,255,.12);color:#A6A9C4;">
      <h3 style="color:#B69AFF;">📚 BOOKVERSE AI</h3>
      Discover your next chapter.
      <p style="font-size:12px;">Built with Python · Machine Learning · Streamlit · Plotly</p>
      <p style="font-size:11px;">© BookVerse AI | Machine Learning Portfolio Project</p>
    </div>
    """,
    unsafe_allow_html=True,
)
