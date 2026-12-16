import streamlit as st
import pickle

# Page Configuration
st.set_page_config(
    page_title="Netflix Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

# Load Data
movies = pickle.load(open('movie_list.pkl', 'rb'))
similarity = pickle.load(open('similarity.pkl', 'rb'))

# Recommendation Function
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for i in movies_list:
        recommended_movies.append(movies.iloc[i[0]].title)

    return recommended_movies


# ---------------- UI ----------------

st.title("🎬 Netflix Movie Recommendation System")
st.write("Select a movie and get 5 similar movie recommendations.")

selected_movie = st.selectbox(
    "🎥 Select a Movie",
    movies['title'].values
)

if st.button("🚀 Recommend"):
    recommendations = recommend(selected_movie)

    st.success("Top 5 Recommended Movies")

    for i, movie in enumerate(recommendations, start=1):
        st.write(f"**{i}. {movie}**")