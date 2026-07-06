# 🎬 Movie Recommendation System

🔗 **Live Demo:** [Try it here](https://toshani-movie-recommender.streamlit.app/)

## About
A content-based movie recommendation system that suggests similar movies 
based on genres, cast, director, and keywords using TF-IDF vectorization 
and cosine similarity.

## Tech Stack
- Python
- Pandas
- Scikit-learn (TF-IDF, Cosine Similarity)
- Streamlit (for deployment)

## Dataset
TMDB 5000 Movies Dataset (Kaggle)

## How it works
1. Combines movie features (genres, keywords, tagline, cast, director) into a single text field
2. Converts text into TF-IDF feature vectors
3. Computes cosine similarity between all movies
4. Given a movie name, finds the closest match and returns top N similar movies

## Run Locally
\`\`\`bash
git clone https://github.com/toshanitiwari/Movie-Recommendation-System-
cd Movie-Recommendation-System-
pip install -r requirements.txt
streamlit run app.py
\`\`\`
