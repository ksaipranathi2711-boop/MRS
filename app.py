"""
🎬 Movie Recommendation System — Streamlit App
----------------------------------------------
Netflix-style UI powered by content-based filtering
(CountVectorizer + Cosine Similarity).

Run locally:
    streamlit run app.py
"""

import os
import pickle
import requests
import streamlit as st

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="🎬 CineMatch | AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- Custom CSS (Netflix-style) ----------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #0b0b0f 0%, #141418 100%);
        color: #f5f5f5;
    }
    #MainMenu, footer {visibility: hidden;}

    .hero {
        background: linear-gradient(135deg, #e50914 0%, #831010 100%);
        padding: 60px 40px;
        border-radius: 18px;
        margin-bottom: 30px;
        box-shadow: 0 12px 40px rgba(229,9,20,0.35);
    }
    .hero h1 {
        color: #fff; font-size: 48px; font-weight: 800;
        margin: 0 0 10px 0; letter-spacing: -1px;
    }
    .hero p { color: #f3f3f3; font-size: 18px; margin: 0; opacity: .95; }

    .movie-card {
        background: #1c1c22;
        border-radius: 14px;
        padding: 14px;
        height: 100%;
        border: 1px solid #2a2a32;
        transition: transform .25s ease, box-shadow .25s ease;
    }
    .movie-card:hover {
        transform: translateY(-6px);
        box-shadow: 0 12px 30px rgba(229,9,20,.35);
        border-color: #e50914;
    }
    .movie-title {
        font-size: 17px; font-weight: 700; color: #fff;
        margin: 10px 0 6px 0;
    }
    .movie-meta { color: #b3b3b3; font-size: 13px; margin-bottom: 6px; }
    .similarity-badge {
        display: inline-block;
        background: #e50914; color: white;
        padding: 3px 10px; border-radius: 20px;
        font-size: 12px; font-weight: 700; margin-bottom: 8px;
    }
    .overview { color: #d0d0d0; font-size: 13px; line-height: 1.45; }

    .stButton > button {
        background: linear-gradient(90deg, #e50914, #b00710);
        color: white; border: none; border-radius: 10px;
        padding: 12px 28px; font-weight: 700; font-size: 16px;
        width: 100%;
    }
    .stButton > button:hover { transform: scale(1.02); }

    section[data-testid="stSidebar"] {
        background: #0f0f13;
        border-right: 1px solid #25252d;
    }
    .footer {
        text-align: center; color: #888;
        padding: 30px 0 10px 0; margin-top: 50px;
        border-top: 1px solid #25252d;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- Load Artifacts ----------------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    if not (os.path.exists("movies.pkl") and os.path.exists("similarity.pkl")):
        return None, None
    with open("movies.pkl", "rb") as f:
        movies = pickle.load(f)
    with open("similarity.pkl", "rb") as f:
        similarity = pickle.load(f)
    return movies, similarity


# ---------------- TMDB Poster (optional) ----------------
@st.cache_data(show_spinner=False)
def fetch_poster(movie_id):
    """Try TMDB API for a poster; gracefully fall back to a placeholder."""
    api_key = os.environ.get("TMDB_API_KEY", "").strip()
    if api_key and isinstance(movie_id, (int, float)) and movie_id > 100:
        try:
            url = f"https://api.themoviedb.org/3/movie/{int(movie_id)}?api_key={api_key}"
            r = requests.get(url, timeout=5)
            if r.ok:
                path = r.json().get("poster_path")
                if path:
                    return f"https://image.tmdb.org/t/p/w500{path}"
        except Exception:
            pass
    return "https://via.placeholder.com/500x750/1c1c22/e50914?text=🎬+Movie"


# ---------------- Recommend ----------------
def recommend(movie_title, movies, similarity, top_n=5):
    idx = movies[movies['title'].str.lower() == movie_title.lower()].index
    if len(idx) == 0:
        return []
    idx = idx[0]
    distances = list(enumerate(similarity[idx]))
    distances = sorted(distances, key=lambda x: x[1], reverse=True)[1:top_n + 1]

    results = []
    for i, score in distances:
        row = movies.iloc[i]
        results.append({
            "title": row['title'],
            "overview": row.get('overview', 'No description available.'),
            "genres": row.get('genres', 'N/A'),
            "score": round(float(score) * 100, 2),
            "movie_id": row.get('movie_id', None),
        })
    return results


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## 🎬 CineMatch")
    st.markdown("---")
    st.markdown("### 📌 About Project")
    st.write("An AI-powered movie recommendation system that suggests films "
             "similar to your favorites using content-based filtering.")

    st.markdown("### 🧠 Recommendation Technique")
    st.write("- Content-Based Filtering\n- CountVectorizer (Bag of Words)\n- Cosine Similarity")

    st.markdown("### 📊 Dataset")
    st.write("TMDB 5000 Movies Dataset (Kaggle). Falls back to a built-in demo set.")

    st.markdown("### 🛠 Technologies")
    st.write("Python • Pandas • Scikit-learn • NLTK • Streamlit")

    st.markdown("### 👨‍💻 Developer")
    st.write("**AI/ML Internship Project**\nBuilt with ❤️ using Streamlit")

    st.markdown("---")
    st.caption("© 2026 CineMatch")


# ---------------- Hero ----------------
st.markdown("""
<div class="hero">
    <h1>🎬 CineMatch</h1>
    <p>Discover your next favorite movie — AI-powered recommendations in one click.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- Main ----------------
movies, similarity = load_artifacts()

if movies is None:
    st.error("⚠️ `movies.pkl` / `similarity.pkl` not found. Run `python train_model.py` first.")
    st.stop()

col1, col2 = st.columns([3, 1])
with col1:
    selected = st.selectbox(
        "🔍 Search and select a movie:",
        sorted(movies['title'].unique()),
        index=0,
    )
with col2:
    st.write("")
    st.write("")
    go = st.button("✨ Recommend Movies")

if go:
    with st.spinner("🍿 Finding movies you'll love..."):
        recs = recommend(selected, movies, similarity, top_n=5)

    if not recs:
        st.warning("No recommendations found. Try another movie.")
    else:
        st.markdown(f"### 🎯 Top 5 movies similar to *{selected}*")
        cols = st.columns(5)
        for col, r in zip(cols, recs):
            with col:
                poster = fetch_poster(r['movie_id'])
                st.markdown(f"""
                <div class="movie-card">
                    <img src="{poster}" style="width:100%; border-radius:10px;" />
                    <div class="movie-title">{r['title']}</div>
                    <div class="similarity-badge">⭐ {r['score']}% match</div>
                    <div class="movie-meta">🎭 {r['genres']}</div>
                    <div class="overview">{(r['overview'][:140] + '...') if len(str(r['overview'])) > 140 else r['overview']}</div>
                </div>
                """, unsafe_allow_html=True)
else:
    st.info("👆 Pick a movie above and hit **Recommend Movies** to get started.")


# ---------------- Footer ----------------
st.markdown("""
<div class="footer">
    Built with ❤️ using Streamlit • Powered by Content-Based Filtering & Cosine Similarity<br/>
    <small>AI/ML Internship Submission Project</small>
</div>
""", unsafe_allow_html=True)
