"""
Movie Recommendation System - Training Script
---------------------------------------------
Loads TMDB 5000 dataset, performs feature engineering,
builds tags, vectorizes using CountVectorizer, computes
cosine similarity, and saves movies.pkl & similarity.pkl.

USAGE:
    python train_model.py

DATASET:
    Download these two files from Kaggle:
      https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
    Place them in the same folder:
      - tmdb_5000_movies.csv
      - tmdb_5000_credits.csv

If the CSVs are not found, the script will fall back to a
small built-in demo dataset so the app still runs end-to-end.
"""

import os
import ast
import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()


# ---------- Helpers ----------
def safe_parse(obj):
    try:
        return ast.literal_eval(obj)
    except Exception:
        return []


def convert(obj):
    return [i['name'] for i in safe_parse(obj)]


def convert_cast(obj, top_n=3):
    return [i['name'] for i in safe_parse(obj)[:top_n]]


def fetch_director(obj):
    for i in safe_parse(obj):
        if i.get('job') == 'Director':
            return [i['name']]
    return []


def clean_list(lst):
    return [str(x).replace(" ", "").lower() for x in lst]


def stem(text):
    return " ".join(ps.stem(w) for w in text.split())


# ---------- Load Data ----------
def load_tmdb():
    movies_path = "tmdb_5000_movies.csv"
    credits_path = "tmdb_5000_credits.csv"

    if not (os.path.exists(movies_path) and os.path.exists(credits_path)):
        print("⚠️  TMDB CSVs not found. Using built-in demo dataset.")
        return build_demo_dataset()

    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)
    movies = movies.merge(credits, on='title')

    movies = movies[['movie_id', 'title', 'overview', 'genres',
                     'keywords', 'cast', 'crew']]
    movies.dropna(inplace=True)

    movies['genres'] = movies['genres'].apply(convert)
    movies['keywords'] = movies['keywords'].apply(convert)
    movies['cast'] = movies['cast'].apply(convert_cast)
    movies['crew'] = movies['crew'].apply(fetch_director)
    movies['overview'] = movies['overview'].apply(lambda x: x.split())

    movies['genres_clean'] = movies['genres'].apply(clean_list)
    movies['keywords_clean'] = movies['keywords'].apply(clean_list)
    movies['cast_clean'] = movies['cast'].apply(clean_list)
    movies['crew_clean'] = movies['crew'].apply(clean_list)

    movies['tags'] = (movies['overview'] + movies['genres_clean'] +
                      movies['keywords_clean'] + movies['cast_clean'] +
                      movies['crew_clean'])

    df = pd.DataFrame({
        'movie_id': movies['movie_id'],
        'title': movies['title'],
        'overview': movies['overview'].apply(lambda x: " ".join(x)),
        'genres': movies['genres'].apply(lambda x: ", ".join(x)),
        'tags': movies['tags'].apply(lambda x: " ".join(x).lower()),
    })
    return df


def build_demo_dataset():
    """Fallback so the app works without Kaggle download."""
    data = [
        ("The Dark Knight", "Batman fights the Joker in Gotham City.",
         "Action, Crime, Drama", "batman joker crime hero gotham action thriller"),
        ("Inception", "A thief enters dreams to steal secrets.",
         "Action, Sci-Fi, Thriller", "dream heist mind sci-fi thriller nolan dicaprio"),
        ("Interstellar", "Explorers travel through a wormhole in space.",
         "Adventure, Drama, Sci-Fi", "space wormhole nasa science fiction nolan love"),
        ("The Matrix", "A hacker discovers reality is a simulation.",
         "Action, Sci-Fi", "hacker simulation reality neo matrix action future"),
        ("Avengers Endgame", "Heroes assemble to undo Thanos' snap.",
         "Action, Adventure, Sci-Fi", "marvel superhero thanos time travel action team"),
        ("Titanic", "A love story aboard the doomed ship.",
         "Drama, Romance", "ship love romance disaster ocean iceberg jack rose"),
        ("The Godfather", "The aging patriarch transfers his empire.",
         "Crime, Drama", "mafia family crime italian godfather power loyalty"),
        ("Pulp Fiction", "Intersecting stories of crime in LA.",
         "Crime, Drama", "crime gangster tarantino nonlinear violence dialogue"),
        ("Forrest Gump", "A simple man witnesses historic events.",
         "Drama, Romance", "life journey love history vietnam running simple"),
        ("The Shawshank Redemption", "Two prisoners bond over years.",
         "Drama", "prison friendship hope escape redemption justice"),
        ("Gladiator", "A Roman general seeks revenge.",
         "Action, Adventure, Drama", "rome gladiator revenge empire warrior arena"),
        ("Joker", "A failed comedian descends into madness.",
         "Crime, Drama, Thriller", "joker madness gotham comedian society villain"),
        ("Avatar", "A marine on Pandora joins the Na'vi.",
         "Action, Adventure, Sci-Fi", "pandora navi alien planet nature war sci-fi"),
        ("Iron Man", "An industrialist builds a powered armor suit.",
         "Action, Adventure, Sci-Fi", "marvel ironman stark armor tech superhero"),
        ("Spider-Man", "A teen gains spider powers.",
         "Action, Adventure, Sci-Fi", "spiderman marvel superhero teen powers newyork"),
        ("Doctor Strange", "A surgeon learns mystic arts.",
         "Action, Adventure, Fantasy", "marvel magic mystic strange multiverse sorcerer"),
        ("Black Panther", "T'Challa defends Wakanda.",
         "Action, Adventure, Sci-Fi", "marvel wakanda africa superhero king vibranium"),
        ("Thor", "An arrogant god is banished to Earth.",
         "Action, Adventure, Fantasy", "marvel thor asgard hammer god norse mythology"),
        ("Frozen", "A princess with ice powers flees her kingdom.",
         "Animation, Adventure, Family", "disney princess ice sisters animation song"),
        ("Toy Story", "Toys come to life when humans are away.",
         "Animation, Adventure, Comedy", "pixar toys friendship animation woody buzz"),
    ]
    df = pd.DataFrame(data, columns=['title', 'overview', 'genres', 'tags'])
    df.insert(0, 'movie_id', range(1, len(df) + 1))
    return df


# ---------- Train ----------
def train():
    print("📥 Loading dataset...")
    df = load_tmdb()
    print(f"✅ {len(df)} movies loaded.")

    df['tags'] = df['tags'].astype(str).apply(stem)

    print("🔤 Vectorizing with CountVectorizer...")
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(df['tags']).toarray()

    print("📐 Computing cosine similarity...")
    similarity = cosine_similarity(vectors)

    print("💾 Saving movies.pkl and similarity.pkl...")
    with open("movies.pkl", "wb") as f:
        pickle.dump(df, f)
    with open("similarity.pkl", "wb") as f:
        pickle.dump(similarity, f)

    print("🎉 Done! Files: movies.pkl, similarity.pkl")


if __name__ == "__main__":
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        pass
    train()
