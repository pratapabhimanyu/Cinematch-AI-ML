# Cinematch-AI-ML
# CineMatch AI — Content-Based Movie Recommendation System

**CineMatch AI** is a Machine Learning-based movie recommendation system developed during a summer internship at **NIELIT Patna**. It uses **Content-Based Filtering** with **TF-IDF Vectorization** and **Cosine Similarity** to recommend similar movies across multiple film industries while solving the cold-start problem for new users.

- **Live Web App:** https://cinematch-ai-gamma.vercel.app/

---

## Key Highlights
- **Multi-Industry Dataset:** Curated catalog of 92 movies spanning **Hollywood, Bollywood, South Indian, Korean, and Punjabi** cinema.
- **Content-Based Filtering:** Recommends movies using movie metadata (`genres`, `director`, `cast`, `rating`, `year`, `industry`, and `description`) without requiring historical user ratings.
- **Weighted Metadata Representation:** Combines movie attributes into a weighted text "soup" (giving higher weight to genres and director) for stronger content matching.
- **Model Evaluation:** Evaluated using **Precision@5** (achieving ~1.00 across tested seed movies) and **Intra-list Diversity** (~0.85 average diversity).
- **Explainable Recommendations:** Provides clear match percentages, score breakdowns, and plain-English reasons for each recommendation.

---

## Machine Learning Pipeline
1. **Data Loading & Preprocessing (`Pandas`):**
   - Reads the movie dataset (`CSV`) and cleans text fields (`description`, `director`).
   - Splits pipe-delimited (`|`) `genres` and `cast` strings into structured lists.
2. **Feature Engineering:**
   - **Metadata Soup:** Concatenates weighted `genres`, `director`, `cast`, and `description` into a single text feature per movie.
   - **One-Hot Encoding (`MultiLabelBinarizer`):** Encodes genre categories into binary vectors for genre distribution analysis.
3. **TF-IDF Vectorization (`scikit-learn`):**
   - Uses `TfidfVectorizer(stop_words="english", max_features=500)` to convert movie metadata into numerical feature vectors.
4. **Similarity Computation (`Cosine Similarity`):**
   - Computes pairwise cosine similarity across all movies to generate a `92 × 92` similarity matrix and rank top recommendations.
5. **Evaluation & Visualization (`Matplotlib`, `Seaborn`):**
   - Evaluates recommendations with **Precision@5** and **Intra-list Diversity**, and generates industry distribution, top genres, similarity heatmap, and evaluation charts.

---

## Tech Stack
- **Language:** Python 3.9+
- **Libraries:** Pandas, NumPy, scikit-learn, Matplotlib, Seaborn
- **Environment & Deployment:** Jupyter Notebook / Google Colab, GitHub, Vercel

---

## Repository Files
- `netflix_movie_recommendation.ipynb` — Complete Python ML pipeline (data preprocessing, TF-IDF vectorization, cosine similarity, evaluation metrics, and visualizations)
- `app.py` — Python application script
- `tmdb_5000_movies.csv` — Movie metadata CSV file

---

## How to Run the Python Pipeline
```bash
# Install required Python libraries
pip install pandas numpy scikit-learn matplotlib seaborn

# Open and run the Jupyter Notebook
jupyter notebook netflix_movie_recommendation.ipynb
