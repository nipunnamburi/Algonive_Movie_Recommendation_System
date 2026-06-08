import streamlit as st
import pandas as pd
import pickle
import requests
import nltk
import numpy as np
import os
from html import escape
from nltk.sentiment import SentimentIntensityAnalyzer

# ======================
# CONFIG & THEME
# ======================
st.set_page_config(
    page_title="Cinematique | Advanced Movie Engine",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500;600&display=swap');

    /* ── Base ── */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    html, body, .stApp, .main, [data-testid="stAppViewContainer"] {
        background: #050814 !important;
        color: #e5e7eb;
    }
    [data-testid="stHeader"] {
        background: rgba(5, 8, 20, 0.92) !important;
    }
    [data-testid="stSidebar"], [data-testid="stToolbar"] {
        background: #050814 !important;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    /* ── Hero Title ── */
    .hero-title {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 4.5rem;
        letter-spacing: 0.12em;
        background: linear-gradient(135deg, #ffffff 30%, #e50914 80%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1;
        margin-bottom: 0;
    }
    .hero-sub {
        color: #6b7280;
        font-size: 0.85rem;
        letter-spacing: 0.25em;
        text-transform: uppercase;
        margin-top: 4px;
        margin-bottom: 2rem;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
        background: #0e1520;
        border-radius: 10px;
        padding: 4px;
        border: 1px solid #1e2a3a;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        color: #6b7280;
        background: transparent;
        transition: all 0.2s;
    }
    .stTabs [aria-selected="true"] {
        background: #e50914 !important;
        color: #ffffff !important;
    }

    /* ── Movie Cards ── */
    .movie-card {
        background: linear-gradient(160deg, #0f1824 0%, #0a1018 100%);
        border: 1px solid #1a2535;
        border-radius: 12px;
        padding: 14px;
        height: 100%;
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        position: relative;
        overflow: hidden;
    }
    .movie-card:hover {
        transform: translateY(-5px);
        border-color: var(--accent-color, #e50914);
        box-shadow: 0 12px 40px rgba(229, 9, 20, 0.18);
    }
    .movie-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--accent-color, #e50914), transparent);
        opacity: 0;
        transition: opacity 0.25s;
    }
    .movie-card:hover::before { opacity: 1; }

    .movie-poster {
        width: 100%;
        border-radius: 8px;
        aspect-ratio: 2/3;
        object-fit: cover;
        display: block;
    }
    .movie-title {
        font-family: 'DM Sans', sans-serif;
        font-weight: 600;
        font-size: 0.92rem;
        color: #f1f5f9;
        margin: 10px 0 4px;
        line-height: 1.3;
    }
    .movie-meta {
        font-size: 0.75rem;
        color: #64748b;
        margin-bottom: 4px;
    }
    .movie-rating {
        font-size: 0.82rem;
        font-weight: 600;
        color: #fbbf24;
    }
    .movie-overview {
        font-size: 0.75rem;
        color: #94a3b8;
        line-height: 1.55;
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px solid #1e2a3a;
    }

    /* ── Peer Card ── */
    .peer-card {
        background: #0e1520;
        border: 1px solid #1a2535;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        transition: border-color 0.2s;
    }
    .peer-card:hover { border-color: #3b82f6; }
    .peer-id {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 1.8rem;
        color: #60a5fa;
        line-height: 1;
    }
    .peer-label {
        font-size: 0.7rem;
        color: #64748b;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-top: 2px;
    }
    .peer-score {
        display: inline-block;
        margin-top: 8px;
        background: rgba(59,130,246,0.15);
        color: #60a5fa;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 20px;
    }

    /* ── Section headers ── */
    .section-label {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 1.5rem;
        letter-spacing: 0.1em;
        color: #e2e8f0;
        margin: 1.5rem 0 0.5rem;
    }
    .section-sub {
        font-size: 0.78rem;
        color: #64748b;
        letter-spacing: 0.05em;
        margin-bottom: 1.2rem;
    }

    /* ── Sentiment Bars ── */
    .sentiment-row {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
    }
    .sentiment-label {
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        width: 72px;
        color: #94a3b8;
    }
    .sentiment-bar-track {
        flex: 1;
        height: 8px;
        background: #1a2535;
        border-radius: 4px;
        overflow: hidden;
    }
    .sentiment-bar-fill {
        height: 100%;
        border-radius: 4px;
    }
    .sentiment-value {
        font-size: 0.78rem;
        font-weight: 700;
        color: #e2e8f0;
        width: 40px;
        text-align: right;
    }

    /* ── Metrics ── */
    div[data-testid="stMetricLabel"] { color: #64748b !important; font-size: 0.72rem !important; letter-spacing: 0.08em; text-transform: uppercase; }
    div[data-testid="stMetricValue"] { color: #f1f5f9 !important; font-size: 1.8rem !important; font-weight: 700 !important; }
    div[data-testid="stMetricDelta"] svg { display: none; }

    /* ── Buttons ── */
    .stButton > button {
        width: 100%;
        background: #e50914;
        color: #ffffff;
        font-family: 'DM Sans', sans-serif;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        cursor: pointer;
        transition: background 0.2s, box-shadow 0.2s;
    }
    .stButton > button:hover {
        background: #c0070f;
        box-shadow: 0 4px 20px rgba(229,9,20,0.4);
    }

    /* ── Selectbox & Inputs ── */
    .stSelectbox label, .stNumberInput label {
        color: #64748b !important;
        font-size: 0.75rem !important;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    div[data-baseweb="select"] > div {
        background: #0e1520 !important;
        border-color: #1a2535 !important;
        border-radius: 8px !important;
    }

    /* ── Divider ── */
    hr { border-color: #1a2535; margin: 2rem 0; }

    /* ── Dataframe ── */
    .stDataFrame { border-radius: 10px; overflow: hidden; }

    /* ── Expander ── */
    details { border: 1px solid #1a2535 !important; border-radius: 8px !important; }
    summary { color: #64748b !important; font-size: 0.78rem !important; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #080c14; }
    ::-webkit-scrollbar-thumb { background: #1e2a3a; border-radius: 3px; }
    </style>
""", unsafe_allow_html=True)

# ======================
# NLTK INITIALIZATION
# ======================
@st.cache_resource
def setup_nltk():
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
    return SentimentIntensityAnalyzer()

sia = setup_nltk()

# ======================
# TMDB CONFIG
# ======================
def get_tmdb_api_key():
    try:
        return st.secrets["TMDB_API_KEY"]
    except Exception:
        return os.getenv("TMDB_API_KEY", "3a011f1d29d2a7e3d94c10a386bcb9ba")


API_KEY = get_tmdb_api_key()
FALLBACK_POSTER = "https://images.unsplash.com/photo-1594909122845-11baa439b7bf?q=80&w=500"

# ======================
# DATA LOADING
# ======================
@st.cache_resource
def load_models():
    with open("models/trained/movies_list.pkl", "rb") as file:
        movies = pickle.load(file)
    with open("models/trained/similarity.pkl", "rb") as file:
        similarity = pickle.load(file)
    with open("models/trained/user_movie_matrix.pkl", "rb") as file:
        user_movie_matrix = pickle.load(file)
    with open("models/trained/user_similarity.pkl", "rb") as file:
        user_similarity = pickle.load(file)
    integrated_movies = pd.read_csv("models/trained/integrated_movies.csv")
    return movies, similarity, user_movie_matrix, user_similarity, integrated_movies

movies, similarity, user_movie_matrix, user_similarity, integrated_movies = load_models()

# Normalize known model schemas.
MOVIE_ID_COL = "movie_id"
INTEGRATED_MOVIE_ID_COL = "movieId"

if INTEGRATED_MOVIE_ID_COL in integrated_movies.columns:
    integrated_movies[INTEGRATED_MOVIE_ID_COL] = pd.to_numeric(
        integrated_movies[INTEGRATED_MOVIE_ID_COL], errors='coerce'
    )

# ======================
# TMDB UTILITIES
# ======================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_movie_details(movie_id, title=None):
    """Fetch poster, overview, rating, release from TMDB. Falls back to title search."""
    if pd.isna(movie_id):
        return fetch_movie_details_by_title(title)
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            poster_path = data.get("poster_path")
            return {
                "poster": f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else FALLBACK_POSTER,
                "overview": data.get("overview") or "No description available.",
                "rating": data.get("vote_average", 0.0),
                "release": data.get("release_date", "Unknown")[:4] if data.get("release_date") else "N/A",
            }
    except Exception:
        pass
    return fetch_movie_details_by_title(title)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_movie_details_by_title(title):
    """Search TMDB by title when the stored movie id is not a TMDB id."""
    title = clean_text(title, "")
    if not title:
        return {"poster": FALLBACK_POSTER, "overview": "Data currently unavailable.", "rating": 0.0, "release": "N/A"}

    try:
        url = "https://api.themoviedb.org/3/search/movie"
        response = requests.get(
            url,
            params={"api_key": API_KEY, "query": title},
            timeout=5
        )
        if response.status_code == 200:
            results = response.json().get("results", [])
            if results:
                data = results[0]
                poster_path = data.get("poster_path")
                return {
                    "poster": f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else FALLBACK_POSTER,
                    "overview": data.get("overview") or "No description available.",
                    "rating": data.get("vote_average", 0.0),
                    "release": data.get("release_date", "Unknown")[:4] if data.get("release_date") else "N/A",
                }
    except Exception:
        pass
    return {"poster": FALLBACK_POSTER, "overview": "Data currently unavailable.", "rating": 0.0, "release": "N/A"}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_reviews(movie_id):
    if pd.isna(movie_id):
        return []
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}/reviews?api_key={API_KEY}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            return [rev["content"] for rev in response.json().get("results", [])]
    except Exception:
        pass
    return []


# ======================
# ENGINE LOGIC
# ======================
def row_has_column(row, column):
    return hasattr(row, "index") and column in row.index


def get_row_value(row, column, fallback=None):
    if row_has_column(row, column):
        value = row[column]
        return fallback if pd.isna(value) else value
    return fallback


def get_movie_id(row):
    return get_row_value(row, MOVIE_ID_COL)


def get_integrated_movie_id(row):
    return get_row_value(row, INTEGRATED_MOVIE_ID_COL)


def get_movie_title(row):
    title = get_row_value(row, "title", "Unknown")
    return "Unknown" if pd.isna(title) else str(title)


def clean_text(value, fallback="N/A"):
    if value is None or pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback


def clean_rating(value, fallback=0.0):
    if value is None or pd.isna(value):
        return fallback
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def build_local_movie_details(row):
    release = clean_text(get_row_value(row, "release_date", None), "")
    year = release[:4] if release else "N/A"
    rating = get_row_value(row, "vote_average", np.nan)
    if pd.isna(rating):
        rating = get_row_value(row, "average_rating", 0.0)

    return {
        "poster": FALLBACK_POSTER,
        "overview": clean_text(get_row_value(row, "overview", None), "No description available."),
        "rating": clean_rating(rating),
        "release": year,
    }


def recommend(movie_name):
    try:
        idx = movies[movies["title"] == movie_name].index[0]
        distances = similarity[idx]
        movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
        return [movies.iloc[i[0]] for i in movie_list]
    except (IndexError, Exception):
        return []


def recommend_user_movies(user_id):
    """
    Collaborative Filtering.
    FIX: Cast user_id to match matrix index dtype to avoid silent misses.
    FIX: Guard against empty rec list before calling st.columns(0).
    """
    # Coerce type so int input matches int64 index
    try:
        idx_list = list(user_movie_matrix.index)
        # Match against both int and str representations
        if user_id not in idx_list:
            user_id_str = str(user_id)
            if user_id_str in idx_list:
                user_id = user_id_str
            else:
                return [], []
    except Exception:
        return [], []

    user_idx = list(user_movie_matrix.index).index(user_id)
    if not hasattr(user_similarity, "iloc"):
        return [], []

    similarity_row = user_similarity.iloc[user_idx].to_numpy()
    sim_scores = sorted(
        list(enumerate(similarity_row)),
        key=lambda x: x[1], reverse=True
    )[1:6]

    similar_users = [user_movie_matrix.index[x[0]] for x in sim_scores]
    similarity_pct = [round(float(x[1]) * 100, 1) for x in sim_scores]

    target_user_profile = user_movie_matrix.loc[user_id]
    watched_movies = target_user_profile[target_user_profile > 0].index.tolist()

    recommended_movie_ids = []
    for peer in similar_users:
        peer_profile = user_movie_matrix.loc[peer]
        high_rated = peer_profile[
            (peer_profile >= 3.5) & (~peer_profile.index.isin(watched_movies))
        ].index.tolist()
        recommended_movie_ids.extend(high_rated)

    unique_recs = list(dict.fromkeys(recommended_movie_ids))

    rec_movie_rows = []
    if INTEGRATED_MOVIE_ID_COL not in integrated_movies.columns:
        return rec_movie_rows, list(zip(similar_users, similarity_pct))

    for m_id in unique_recs:
        numeric_m_id = pd.to_numeric(m_id, errors="coerce")
        if pd.isna(numeric_m_id):
            continue
        matched = integrated_movies[integrated_movies[INTEGRATED_MOVIE_ID_COL] == numeric_m_id]
        if not matched.empty:
            rec_movie_rows.append(matched.iloc[0])
        if len(rec_movie_rows) == 5:
            break

    return rec_movie_rows, list(zip(similar_users, similarity_pct))


def analyze_reviews(movie_id):
    reviews = fetch_reviews(movie_id)
    if not reviews:
        return None
    pos, neu, neg = 0, 0, 0
    for review in reviews:
        score = sia.polarity_scores(review)["compound"]
        if score > 0.05:
            pos += 1
        elif score < -0.05:
            neg += 1
        else:
            neu += 1
    total = len(reviews)
    return {
        "positive": round(pos / total * 100, 1),
        "neutral": round(neu / total * 100, 1),
        "negative": round(neg / total * 100, 1),
        "count": total,
    }


# ======================
# REUSABLE COMPONENTS
# ======================
def render_movie_card(item, accent_color="#e50914"):
    movie_id = get_movie_id(item)
    integrated_movie_id = get_integrated_movie_id(item)
    title = get_movie_title(item)

    if movie_id is not None:
        details = fetch_movie_details(movie_id, title)
    elif integrated_movie_id is not None:
        details = build_local_movie_details(item)
        searched_details = fetch_movie_details_by_title(title)
        details["poster"] = searched_details["poster"]
    else:
        details = {
            "poster": FALLBACK_POSTER,
            "overview": "No description available.",
            "rating": 0.0,
            "release": "N/A",
        }

    poster = escape(clean_text(details.get("poster"), FALLBACK_POSTER))
    safe_title = escape(title)
    release = escape(clean_text(details.get("release"), "N/A"))
    overview = escape(clean_text(details.get("overview"), "No description available."))
    rating = clean_rating(details.get("rating", 0.0))
    overview_preview = overview[:180]

    st.markdown(
        f"""<div class="movie-card" style="--accent-color:{accent_color};">
<img class="movie-poster" src="{poster}" alt="{safe_title}">
<div class="movie-title">{safe_title}</div>
<div class="movie-meta">📅 {release}</div>
<div class="movie-rating">⭐ {rating:.1f}</div>
<div class="movie-overview">{overview_preview}...</div>
</div>""",
        unsafe_allow_html=True
    )


# ======================
# HEADER
# ======================
col_logo, col_spacer = st.columns([3, 1])
with col_logo:
    st.markdown('<div class="hero-title">CINEMATIQUE</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Hybrid Collaborative · Content-Based · Sentiment Intelligence</div>', unsafe_allow_html=True)

st.markdown("---")

# ======================
# TABS
# ======================
tab1, tab2, tab3 = st.tabs([
    "🎯  Content Discovery",
    "👥  User Profiles",
    "📊  Sentiment Analysis",
])

# ─────────────────────────────────────────
# TAB 1 — CONTENT-BASED FILTERING
# ─────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-label">Content-Based Discovery</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Recommends films with similar genres, cast, keywords, and metadata profiles.</div>', unsafe_allow_html=True)

    col_sel, col_btn = st.columns([4, 1])
    with col_sel:
        movie_name = st.selectbox("Select a benchmark title:", movies["title"].values, key="content_select", label_visibility="visible")
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)  # vertical align
        run_content = st.button("Find Similar Films", key="btn_content")

    if run_content:
        recs = recommend(movie_name)
        if recs:
            cols = st.columns(5, gap="small")
            for idx, item in enumerate(recs):
                with cols[idx]:
                    render_movie_card(item)
        else:
            st.error("⚠️ Could not find matching content profiles for this title.")


# ─────────────────────────────────────────
# TAB 2 — USER-BASED COLLABORATIVE FILTERING
# ─────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-label">Personalized Viewing Matrix</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Calculates user alignment based on historical ratings to surface unseen titles.</div>', unsafe_allow_html=True)

    col_uid, col_ubtn = st.columns([3, 1])
    with col_uid:
        user_id = st.number_input("Enter User Profile ID:", min_value=1, step=1, value=1)
    with col_ubtn:
        st.markdown("<br>", unsafe_allow_html=True)
        run_user = st.button("Get Recommendations", key="btn_user")

    if run_user:
        rec_movies, peers = recommend_user_movies(user_id)

        if peers:
            # Section A: Peer Analysis
            st.markdown('<div class="section-label" style="font-size:1.1rem; margin-top:1.5rem;">🧬 Taste-Twin Analysis</div>', unsafe_allow_html=True)
            peer_cols = st.columns(5, gap="small")
            for idx, (peer_id, score) in enumerate(peers):
                with peer_cols[idx]:
                    st.markdown(f"""
                    <div class="peer-card">
                        <div class="peer-label">Twin #{idx + 1}</div>
                        <div class="peer-id">{peer_id}</div>
                        <div class="peer-score">{score}% match</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("---")

            # Section B: Recommendations
            st.markdown('<div class="section-label" style="font-size:1.1rem;">🍿 Recommended For You</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Films your taste-twins rated highly that you haven\'t seen yet.</div>', unsafe_allow_html=True)

            # FIX: Guard against empty rec list (would cause st.columns(0) crash)
            if rec_movies:
                num_recs = len(rec_movies)
                m_cols = st.columns(num_recs, gap="small")
                for idx, item in enumerate(rec_movies):
                    with m_cols[idx]:
                        render_movie_card(item, accent_color="#3b82f6")
            else:
                st.info("🎉 Your taste-twins haven't uncovered any new hidden gems you haven't already watched!")
        else:
            st.warning("⚠️ User ID not found in the ratings matrix. Try a different ID.")


# ─────────────────────────────────────────
# TAB 3 — SENTIMENT ANALYSIS
# ─────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-label">Review Sentiment Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Real-time VADER lexicon analysis of live TMDB audience reviews.</div>', unsafe_allow_html=True)

    col_rs, col_rb = st.columns([4, 1])
    with col_rs:
        movie_name_review = st.selectbox("Select title to analyze:", movies["title"].values, key="review_select")
    with col_rb:
        st.markdown("<br>", unsafe_allow_html=True)
        run_sentiment = st.button("Analyze Sentiment", key="btn_sentiment")

    if run_sentiment:
        matched_rows = movies[movies["title"] == movie_name_review]
        if not matched_rows.empty and MOVIE_ID_COL in matched_rows.columns:
            movie_id = matched_rows.iloc[0][MOVIE_ID_COL]
            result = analyze_reviews(movie_id)

            if result:
                # Metric row
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Reviews Analyzed", f"{result['count']}")
                m2.metric("Positive", f"{result['positive']}%")
                m3.metric("Neutral", f"{result['neutral']}%")
                m4.metric("Negative", f"{result['negative']}%")

                st.markdown("<br>", unsafe_allow_html=True)

                # Custom sentiment bars
                bars = [
                    ("Positive", result["positive"], "#22c55e"),
                    ("Neutral",  result["neutral"],  "#f59e0b"),
                    ("Negative", result["negative"], "#ef4444"),
                ]
                for label, value, color in bars:
                    st.markdown(f"""
                    <div class="sentiment-row">
                        <div class="sentiment-label">{label}</div>
                        <div class="sentiment-bar-track">
                            <div class="sentiment-bar-fill" style="width:{value}%; background:{color};"></div>
                        </div>
                        <div class="sentiment-value">{value}%</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No text reviews found on TMDB for this title.")
        else:
            st.error("Selected title could not be matched in the dataset.")
