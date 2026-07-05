import streamlit as st
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Page config ----------
st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="centered")

# ---------- Load data & build model (cached so it runs only once) ----------
@st.cache_data
def load_data():
    movies_data = pd.read_csv('movies.csv')

    selected_features = ['genres', 'keywords', 'tagline', 'cast', 'director']
    for feature in selected_features:
        movies_data[feature] = movies_data[feature].fillna('')

    combined_features = (
        movies_data['genres'] + ' ' +
        movies_data['keywords'] + ' ' +
        movies_data['tagline'] + ' ' +
        movies_data['cast'] + ' ' +
        movies_data['director']
    )

    vectorizer = TfidfVectorizer()
    feature_vectors = vectorizer.fit_transform(combined_features)

    similarity = cosine_similarity(feature_vectors)

    return movies_data, similarity


movies_data, similarity = load_data()
list_of_all_titles = movies_data['title'].tolist()

# ---------- UI ----------
st.title("🎬 Movie Recommendation System")
st.write("Enter a movie you like, and get similar movie recommendations based on genre, cast, director, and keywords.")

movie_name = st.text_input("Enter your favourite movie name:", "")

num_recommendations = st.slider("Number of recommendations", min_value=5, max_value=30, value=10)

if st.button("Recommend"):
    if movie_name.strip() == "":
        st.warning("Please enter a movie name first.")
    else:
        find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles)

        if not find_close_match:
            st.error(f"Sorry, couldn't find any movie matching '{movie_name}'. Try a different spelling.")
        else:
            close_match = find_close_match[0]
            index_of_the_movie = movies_data[movies_data.title == close_match]['index'].values[0]

            similarity_score = list(enumerate(similarity[index_of_the_movie]))
            sorted_similar_movies = sorted(similarity_score, key=lambda x: x[1], reverse=True)

            st.success(f"Showing recommendations based on: **{close_match}**")
            st.subheader("Movies suggested for you:")

            i = 1
            for movie in sorted_similar_movies:
                index = movie[0]
                title_from_index = movies_data[movies_data.index == index]['title'].values[0]
                if i <= num_recommendations and title_from_index != close_match:
                    st.write(f"{i}. {title_from_index}")
                    i += 1
                if i > num_recommendations:
                    break

st.markdown("---")
st.caption("Built with TF-IDF + Cosine Similarity on the TMDB 5000 Movies dataset.")
