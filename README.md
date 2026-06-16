# 🎬 CineMatch — Movie Recommendation System

An end-to-end **AI/ML project** that recommends movies similar to one you love, using **Content-Based Filtering** with **CountVectorizer** and **Cosine Similarity**. Wrapped in a modern **Netflix-style Streamlit UI** and ready to deploy on **Streamlit Cloud**.

---

## 📌 Project Overview
CineMatch analyzes movie metadata (overview, genres, keywords, cast, crew) to build a tag-based representation of each film. It then computes pairwise cosine similarity and returns the top-5 most similar movies for any title you select.

## ✨ Features
- 🎯 Content-based filtering (CountVectorizer + Cosine Similarity)
- 🔍 Searchable movie dropdown
- 🎬 Top-5 recommendations with similarity score, genres, description, and poster
- 🎨 Modern Netflix-style UI with custom CSS
- 📱 Responsive layout
- 🧠 Trained pipeline saved as `movies.pkl` & `similarity.pkl`
- 🛡️ Graceful error handling & friendly empty/error states

## 📊 Dataset
**TMDB 5000 Movies Dataset** — https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Download and place these two files next to `train_model.py`:
- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

> If the CSVs are missing, `train_model.py` automatically falls back to a built-in demo dataset of 20 popular movies so the app still runs end-to-end.

## 🧠 Machine Learning Approach
1. Load TMDB movies + credits and merge on `title`
2. Clean missing values
3. Feature engineering: parse `genres`, `keywords`, `cast` (top 3), `crew` (director)
4. Build a combined `tags` string per movie (overview + genres + keywords + cast + crew)
5. Apply Porter stemming
6. Vectorize with `CountVectorizer(max_features=5000, stop_words='english')`
7. Compute pairwise `cosine_similarity`
8. Persist `movies.pkl` and `similarity.pkl`

## 🛠 Installation
```bash
git clone <your-repo-url>
cd Movie_Recommendation_System
pip install -r requirements.txt
```

## 🚀 Usage
**Step 1 — Train (creates the .pkl files):**
```bash
python train_model.py
```

**Step 2 — Launch the app:**
```bash
streamlit run app.py
```

Open http://localhost:8501.

### Optional: Real movie posters
Set a TMDB API key as an environment variable before running:
```bash
export TMDB_API_KEY="your_api_key"
```

## 📸 Screenshots
| Hero & Search | Recommendations |
| --- | --- |
| _Add a screenshot here_ | _Add a screenshot here_ |

## ☁️ Deployment on Streamlit Cloud
1. Push this folder to a public GitHub repo (including `movies.pkl` and `similarity.pkl`).
2. Go to https://share.streamlit.io → **New app**.
3. Pick your repo, branch, and set **Main file path** to `app.py`.
4. (Optional) Under **Advanced settings → Secrets** add:
   ```
   TMDB_API_KEY="your_api_key"
   ```
5. Click **Deploy** — your app goes live at `https://<your-app>.streamlit.app`.

> ⚠️ If `similarity.pkl` exceeds GitHub's 100 MB limit, use **Git LFS** or regenerate it on first run.

## 🗂 Folder Structure
```
Movie_Recommendation_System/
├── app.py
├── train_model.py
├── movies.pkl
├── similarity.pkl
├── requirements.txt
└── README.md
```

## 🔮 Future Improvements
- Hybrid recommender (collaborative + content-based)
- TF-IDF and sentence-transformer embeddings
- User accounts, watchlists, and ratings
- Filter by genre / year / language
- Trailer previews via YouTube API

## 👨‍💻 Author
Built as an **AI/ML internship submission** project. Feel free to fork, star ⭐, and showcase on LinkedIn.

---
_Built with ❤️ using Python, Scikit-learn, and Streamlit._
