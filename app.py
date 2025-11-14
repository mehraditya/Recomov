from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = Flask(__name__)

# Load dataset
DATASET_PATH = "dataset/movies.csv"  # Assuming dataset is in a 'dataset' folder

if os.path.exists(DATASET_PATH):
    try:
        new_df = pd.read_csv(DATASET_PATH)
        new_df = new_df.fillna('')  # Fill missing values with empty strings
    except Exception as e:
        new_df = pd.DataFrame(columns=["Title", "Description", "Plot", "Genre", "Director", "Star1", "Star2", "IMDB_Rating", "Released_Year"])
        print(f"Error loading dataset: {e}")
else:
    new_df = pd.DataFrame(columns=["Title", "Description", "Plot", "Genre", "Director", "Star1", "Star2", "IMDB_Rating", "Released_Year"])
    print(f"Warning: Dataset file not found at {DATASET_PATH}. Recommendation will not work.")

# Ensure required columns exist
required_columns = ["Description", "Plot", "Genre", "Director", "Star1", "Star2"]
for col in required_columns:
    if col not in new_df.columns:
        new_df[col] = ""  # Add missing columns with empty strings

# Normalize actor names
actor_columns = ["Star1", "Star2", "Star3", "Star4"]
for col in actor_columns:
    if col in new_df.columns:  # Check if column exists before processing
        new_df[col] = new_df[col].astype(str).str.lower()

# Ensure all values are strings before aggregation
if not new_df.empty:
    new_df["combined_features"] = new_df[required_columns].astype(str).apply(lambda row: " ".join(row), axis=1)

    # TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(new_df["combined_features"])
else:
    vectorizer = None
    tfidf_matrix = None

available_genres = ['Action', 'Comedy', 'Drama', 'Thriller', 'Horror', 'Sci-Fi', 'Romance', 'Fantasy', 'Mystery', 'Adventure', 'Crime', 'Animation', 'Biography']

def recommend_movies(user_query, preferred_actors, min_rating, include_genres, exclude_genres, top_n=5):
    if new_df.empty or vectorizer is None or tfidf_matrix is None:
        return []

    filtered_df = new_df.copy()
    actor_columns_check = ['Star1', 'Star2', 'Star3', 'Star4']

    # Actor filtering
    if preferred_actors and any(preferred_actors):
        filtered_df = filtered_df[
            filtered_df[actor_columns_check].apply(lambda row: any(actor in row.values for actor in preferred_actors), axis=1)
        ]

    # Rating filtering
    if min_rating is not None:
        filtered_df = filtered_df[filtered_df['IMDB_Rating'].astype(float) >= min_rating]

    # Genre filtering
    if include_genres and any(include_genres):
        filtered_df = filtered_df[filtered_df["Genre"].str.contains("|".join(include_genres), case=False, na=False)]

    # Exclude genres
    if exclude_genres and any(exclude_genres):
        filtered_df = filtered_df[~filtered_df["Genre"].str.contains("|".join(exclude_genres), case=False, na=False)]

    if filtered_df.empty:
        return []

    # Compute similarity
    filtered_tfidf_matrix = vectorizer.transform(filtered_df["combined_features"])
    query_vector = vectorizer.transform([user_query])
    similarity = cosine_similarity(query_vector, filtered_tfidf_matrix).flatten()

    # Get top N results
    top_indices = similarity.argsort()[-top_n:][::-1]

    return filtered_df.iloc[top_indices][['Title', 'IMDB_Rating', 'Released_Year']].to_dict(orient="records")

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        user_query = request.form.get("query", "").strip()
        actors = request.form.get("actors", "").strip().lower().split(",")
        min_rating = request.form.get("min_rating", type=float)
        include_genres = request.form.get("include_genres", "").strip().title().split(",")
        exclude_genres = request.form.get("exclude_genres", "").strip().title().split(",")

        recommended_movies = recommend_movies(user_query, actors, min_rating, include_genres, exclude_genres)

        return render_template("results.html", movies=recommended_movies)

    return render_template("home.html", available_genres=available_genres)

if __name__ == "__main__":
    app.run(debug=True)