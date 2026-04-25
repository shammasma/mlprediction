"""
Movie Rating Prediction - Flask Backend API

REST API endpoints for movie rating prediction.

Endpoints:
  GET  /                    → serve index.html
  POST /predict             → predict rating for user-movie pair
  GET  /movies              → list all movies (for autocomplete)
  GET  /users               → list all user IDs
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
from flask import Flask, jsonify, request, render_template, send_from_directory
from flask_cors import CORS

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ==================== CONSTANTS ====================
DATA_DIR = "data"
MODELS_DIR = "models"
EXTRACT_DIR = os.path.join(DATA_DIR, "ml-100k")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
ENCODERS_PATH = os.path.join(MODELS_DIR, "encoders.pkl")

# Global variables to store model and data (loaded once at startup)
model = None
encoders = None
movies_df = None
ratings_df = None
movie_metadata = None


def load_model_and_data():
    """
    Load the trained model, encoders, and dataset metadata at startup.
    
    Returns:
        model, encoders, movies_df, ratings_df, movie_metadata
    """
    global model, encoders, movies_df, ratings_df, movie_metadata
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Please run train.py first.")
    
    # Load model
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    # Load encoders
    with open(ENCODERS_PATH, 'rb') as f:
        encoders = pickle.load(f)
    
    # Load enhanced movie metadata
    import json
    metadata_path = os.path.join(MODELS_DIR, "movie_metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r', encoding='utf-8') as f:
            movie_metadata_list = json.load(f)
            movie_metadata = {m['movie_id']: m for m in movie_metadata_list}
        print(f"  ✓ Loaded metadata for {len(movie_metadata)} movies")
    else:
        print(f"  ⚠ Movie metadata file not found at {metadata_path}")
        movie_metadata = {}
    
    # Load custom dataset from CSV
    ratings_file = os.path.join(DATA_DIR, "ratings.csv")
    movies_file = os.path.join(DATA_DIR, "movies.csv")
    
    ratings_df = pd.read_csv(ratings_file)
    movies_df = pd.read_csv(movies_file)
    
    # Rename 'id' column to 'movie_id' for consistency
    movies_df = movies_df.rename(columns={'id': 'movie_id'})
    
    print("✓ Model and data loaded successfully")


def create_app():
    """
    Create and configure the Flask application.
    
    Returns:
        app (Flask): Configured Flask app
    """
    app = Flask(__name__, template_folder='templates', static_folder='static')
    CORS(app)
    
    return app


app = create_app()


@app.route('/', methods=['GET'])
def index():
    """
    Serve the main HTML frontend.
    
    Returns:
        Rendered index.html template
    """
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict_rating():
    """
    Predict a movie rating for a user.
    
    Request body (JSON):
        {
            "user_id": int,
            "movie_id": int
        }
    
    Response:
        {
            "predicted_rating": float,
            "confidence": str,
            "movie_title": str,
            "movie_genres": str,
            "recommendations": [
                {"movie_id": int, "title": str, "genres": str, "avg_rating": float},
                ...
            ]
        }
    """
    try:
        data = request.json
        user_id = int(data.get('user_id'))
        movie_id = int(data.get('movie_id'))
        
        # Validate inputs
        if user_id not in ratings_df['user_id'].unique():
            return jsonify({'error': f'User ID {user_id} not found'}), 400
        
        if movie_id not in movies_df['movie_id'].unique():
            return jsonify({'error': f'Movie ID {movie_id} not found'}), 400
        
        # Get movie info
        movie_title = movies_df[movies_df['movie_id'] == movie_id]['title'].values[0]
        movie_genres = movies_df[movies_df['movie_id'] == movie_id]['genres'].values[0]
        
        # Engineer features
        features = engineer_features(user_id, movie_id)
        
        # Make prediction
        feature_columns = encoders['feature_columns']
        X = np.array([[features[col] for col in feature_columns]])
        predicted_rating = float(model.predict(X)[0])
        predicted_rating = np.clip(predicted_rating, 1.0, 10.0)
        
        # Get confidence
        confidence = get_confidence_label(predicted_rating)
        
        # Get recommendations
        recommendations = find_similar_movies(movie_id, n_recommendations=5)
        
        return jsonify({
            'user_id': user_id,
            'movie_id': movie_id,
            'movie_title': movie_title,
            'movie_genres': movie_genres,
            'predicted_rating': round(predicted_rating, 2),
            'confidence': confidence,
            'recommendations': recommendations
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/movies', methods=['GET'])
def get_movies():
    """
    Return list of all movies (for autocomplete).
    
    Response:
        [
            {"movie_id": int, "title": str, "genres": str},
            ...
        ]
    """
    try:
        movies_list = movies_df[['movie_id', 'title', 'genres']].to_dict('records')
        return jsonify(movies_list)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/users', methods=['GET'])
def get_users():
    """
    Return list of all user IDs.
    
    Response:
        [1, 2, 3, ..., 943]
    """
    try:
        user_ids = sorted(ratings_df['user_id'].unique().tolist())
        return jsonify(user_ids)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/movie-details/<int:movie_id>', methods=['GET'])
def get_movie_details(movie_id):
    """
    Get detailed information about a specific movie.
    
    Response:
        {
            "movie_id": int,
            "title": str,
            "release_year": int,
            "primary_genre": str,
            "genres": str,
            "director": str,
            "actors": [str],
            "plot": str,
            "imdb_url": str,
            "avg_rating": float,
            "rating_count": int
        }
    """
    try:
        if movie_id not in movie_metadata:
            return jsonify({'error': f'Movie ID {movie_id} not found'}), 404
        
        # Get metadata
        metadata = movie_metadata[movie_id]
        
        # Get rating stats
        movie_ratings = ratings_df[ratings_df['movie_id'] == movie_id]
        avg_rating = float(movie_ratings['rating'].mean()) if len(movie_ratings) > 0 else 0
        rating_count = len(movie_ratings)
        
        result = {
            **metadata,
            'avg_rating': round(avg_rating, 2),
            'rating_count': rating_count
        }
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def engineer_features(user_id, movie_id):
    """
    Engineer features for prediction.
    
    Args:
        user_id (int): User ID
        movie_id (int): Movie ID
    
    Returns:
        dict: Engineered features
    """
    # Calculate global mean from user ratings only
    global_mean = ratings_df['rating'].mean()
    
    # User statistics
    user_ratings = ratings_df[ratings_df['user_id'] == user_id]
    user_mean_rating = user_ratings['rating'].mean() if len(user_ratings) > 0 else global_mean
    user_rating_count = len(user_ratings)
    
    # Movie statistics
    movie_ratings = ratings_df[ratings_df['movie_id'] == movie_id]
    movie_mean_rating = movie_ratings['rating'].mean() if len(movie_ratings) > 0 else global_mean
    movie_rating_count = len(movie_ratings)
    
    # Movie genre
    movie_genre = movies_df[movies_df['movie_id'] == movie_id]['genres'].values[0]
    
    # User-genre preference - rename columns to avoid conflicts
    user_genre_ratings = ratings_df[ratings_df['user_id'] == user_id].copy()
    user_genre_ratings = user_genre_ratings.rename(columns={'rating': 'user_rating'})
    
    # Merge with movie info
    user_genre_ratings = user_genre_ratings.merge(
        movies_df[['movie_id', 'genres']], on='movie_id', how='left'
    )
    
    user_genre_avg = user_genre_ratings[user_genre_ratings['genres'] == movie_genre]['user_rating'].mean()
    if pd.isna(user_genre_avg):
        user_genre_avg = global_mean
    
    user_movie_genre_match = 1.0 if user_genre_avg > global_mean else 0.5
    
    # Rating deviation
    rating_deviation = user_mean_rating - global_mean
    
    return {
        'user_mean_rating': user_mean_rating,
        'movie_mean_rating': movie_mean_rating,
        'user_rating_count': user_rating_count,
        'movie_rating_count': movie_rating_count,
        'user_movie_genre_match': user_movie_genre_match,
        'rating_deviation': rating_deviation
    }


def get_confidence_label(predicted_rating):
    """
    Get confidence label based on predicted rating.
    
    Args:
        predicted_rating (float): Predicted rating
    
    Returns:
        str: Confidence level
    """
    if predicted_rating >= 4.0:
        return "High"
    elif predicted_rating >= 3.0:
        return "Medium"
    else:
        return "Low"


def find_similar_movies(movie_id, n_recommendations=5):
    """
    Find similar movies based on genre.
    
    Args:
        movie_id (int): Target movie ID
        n_recommendations (int): Number of recommendations
    
    Returns:
        list: Recommended movies
    """
    target_genres = movies_df[movies_df['movie_id'] == movie_id]['genres'].values[0]
    primary_genre = target_genres.split('|')[0].strip()
    
    # Match on primary genre (first genre) instead of exact genre string
    similar_movies = movies_df[movies_df['genres'].str.contains(primary_genre, case=False, na=False)].copy()
    similar_movies = similar_movies[similar_movies['movie_id'] != movie_id]
    
    # Sort by average rating
    movie_ratings_map = ratings_df.groupby('movie_id')['rating'].mean()
    similar_movies['avg_rating'] = similar_movies['movie_id'].map(movie_ratings_map)
    similar_movies = similar_movies.sort_values('avg_rating', ascending=False)
    
    recommendations = []
    for idx, row in similar_movies.head(n_recommendations).iterrows():
        recommendations.append({
            'movie_id': int(row['movie_id']),
            'title': row['title'],
            'genres': row['genres'],
            'avg_rating': round(float(row['avg_rating']), 2)
        })
    
    return recommendations


if __name__ == '__main__':
    print("Loading model and data...")
    load_model_and_data()
    print("\n🎬 Starting Flask server...")
    app.run(debug=False, host='0.0.0.0', port=5000)
