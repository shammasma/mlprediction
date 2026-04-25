"""
Movie Rating Prediction - Prediction Utility Script

Command-line utility to make predictions for specific user-movie pairs.

Usage:
    python predict.py --user_id 42 --movie_id 302
"""

import os
import pickle
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ==================== CONSTANTS ====================
DATA_DIR = "data"
MODELS_DIR = "models"
EXTRACT_DIR = os.path.join(DATA_DIR, "ml-100k")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
ENCODERS_PATH = os.path.join(MODELS_DIR, "encoders.pkl")


def load_metadata():
    """
    Load movies and ratings data from the dataset.
    
    Returns:
        movies (pd.DataFrame): Movie information
        ratings (pd.DataFrame): All user ratings
    """
    ratings_file = os.path.join(EXTRACT_DIR, "u.data")
    movies_file = os.path.join(EXTRACT_DIR, "u.item")
    
    # Load ratings
    ratings = pd.read_csv(
        ratings_file,
        sep='\t',
        names=['user_id', 'movie_id', 'rating', 'timestamp'],
        engine='python'
    )
    
    # Load movies
    movies = pd.read_csv(
        movies_file,
        sep='|',
        names=['movie_id', 'title', 'release_date', 'video_release_date', 'imdb_url', 
               'unknown', 'action', 'adventure', 'animation', 'childrens', 'comedy',
               'crime', 'documentary', 'drama', 'fantasy', 'film_noir', 'horror',
               'musical', 'mystery', 'romance', 'sci_fi', 'thriller', 'war', 'western'],
        engine='python',
        encoding='latin1'
    )
    
    # Create genres column (just the primary genre)
    genre_cols = ['unknown', 'action', 'adventure', 'animation', 'childrens', 'comedy',
                  'crime', 'documentary', 'drama', 'fantasy', 'film_noir', 'horror',
                  'musical', 'mystery', 'romance', 'sci_fi', 'thriller', 'war', 'western']
    movies['genres'] = movies[genre_cols].idxmax(axis=1)
    movies = movies[['movie_id', 'title', 'genres']]
    
    return movies, ratings


def engineer_prediction_features(user_id, movie_id, movies, ratings):
    """
    Engineer features for a specific user-movie pair.
    
    Args:
        user_id (int): User ID
        movie_id (int): Movie ID
        movies (pd.DataFrame): Movie metadata
        ratings (pd.DataFrame): All ratings
    
    Returns:
        features (dict): Engineered features for the pair
        movie_title (str): Title of the movie
        error_msg (str): Error message if data not found, else None
    """
    # Validate user and movie exist
    if user_id not in ratings['user_id'].unique():
        return None, None, f"Error: User ID {user_id} not found in dataset"
    
    if movie_id not in movies['movie_id'].unique():
        return None, None, f"Error: Movie ID {movie_id} not found in dataset"
    
    # Get movie title
    movie_title = movies[movies['movie_id'] == movie_id]['title'].values[0]
    movie_genre = movies[movies['movie_id'] == movie_id]['genres'].values[0]
    
    # Global statistics
    global_mean = ratings['rating'].mean()
    
    # User statistics
    user_ratings = ratings[ratings['user_id'] == user_id]
    user_mean_rating = user_ratings['rating'].mean()
    user_rating_count = len(user_ratings)
    
    # Movie statistics
    movie_ratings = ratings[ratings['movie_id'] == movie_id]
    movie_mean_rating = movie_ratings['rating'].mean()
    movie_rating_count = len(movie_ratings)
    
    # User-genre preference
    user_genre_ratings = ratings[ratings['user_id'] == user_id].merge(
        movies, on='movie_id', how='left'
    )
    user_genre_avg = user_genre_ratings[user_genre_ratings['genres'] == movie_genre]['rating'].mean()
    if pd.isna(user_genre_avg):
        user_genre_avg = global_mean
    
    user_movie_genre_match = 1.0 if user_genre_avg > global_mean else 0.5
    
    # Rating deviation
    rating_deviation = user_mean_rating - global_mean
    
    # Package features
    features = {
        'user_mean_rating': user_mean_rating,
        'movie_mean_rating': movie_mean_rating,
        'user_rating_count': user_rating_count,
        'movie_rating_count': movie_rating_count,
        'user_movie_genre_match': user_movie_genre_match,
        'rating_deviation': rating_deviation
    }
    
    return features, movie_title, None


def get_confidence_label(predicted_rating, actual_ratings_std=None):
    """
    Assign confidence level based on predicted rating.
    
    Args:
        predicted_rating (float): Predicted rating value (1-5)
        actual_ratings_std (float): Standard deviation (unused, for future enhancement)
    
    Returns:
        str: Confidence label (Low, Medium, High)
    """
    # Simple heuristic: higher ratings = higher confidence
    if predicted_rating >= 4.0:
        return "High"
    elif predicted_rating >= 3.0:
        return "Medium"
    else:
        return "Low"


def find_similar_movies(movie_id, movies, ratings, n_recommendations=5):
    """
    Find the top N movies most similar to the given movie based on genre and rating patterns.
    
    Args:
        movie_id (int): Target movie ID
        movies (pd.DataFrame): Movie metadata
        ratings (pd.DataFrame): All ratings
        n_recommendations (int): Number of recommendations
    
    Returns:
        list: List of (movie_id, title, genres) tuples for similar movies
    """
    # Get target movie genre
    target_genre = movies[movies['movie_id'] == movie_id]['genres'].values[0]
    
    # Find movies with same genre
    similar_movies = movies[movies['genres'] == target_genre].copy()
    similar_movies = similar_movies[similar_movies['movie_id'] != movie_id]
    
    # Sort by average rating
    movie_ratings_map = ratings.groupby('movie_id')['rating'].mean()
    similar_movies['avg_rating'] = similar_movies['movie_id'].map(movie_ratings_map)
    similar_movies = similar_movies.sort_values('avg_rating', ascending=False)
    
    # Return top N
    recommendations = []
    for idx, row in similar_movies.head(n_recommendations).iterrows():
        recommendations.append({
            'movie_id': int(row['movie_id']),
            'title': row['title'],
            'genres': row['genres'],
            'avg_rating': round(float(row['avg_rating']), 2)
        })
    
    return recommendations


def load_model_and_encoders():
    """
    Load the trained model and encoders from disk.
    
    Returns:
        model: Trained sklearn model
        encoders (dict): Metadata about the model
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Please run train.py first.")
    
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    with open(ENCODERS_PATH, 'rb') as f:
        encoders = pickle.load(f)
    
    return model, encoders


def predict(user_id, movie_id):
    """
    Make a prediction for a user-movie pair.
    
    Args:
        user_id (int): User ID
        movie_id (int): Movie ID
    
    Returns:
        dict: Result dictionary containing prediction, confidence, recommendations, etc.
    """
    # Load model and metadata
    model, encoders = load_model_and_encoders()
    movies, ratings = load_metadata()
    
    # Engineer features
    features, movie_title, error_msg = engineer_prediction_features(user_id, movie_id, movies, ratings)
    
    if error_msg:
        return {'error': error_msg}
    
    # Create feature vector in correct order
    feature_columns = encoders['feature_columns']
    X = np.array([[features[col] for col in feature_columns]])
    
    # Make prediction
    predicted_rating = float(model.predict(X)[0])
    predicted_rating = np.clip(predicted_rating, 1.0, 5.0)
    
    # Get confidence
    confidence = get_confidence_label(predicted_rating)
    
    # Get similar movies
    recommendations = find_similar_movies(movie_id, movies, ratings, n_recommendations=5)
    
    result = {
        'user_id': user_id,
        'movie_id': movie_id,
        'movie_title': movie_title,
        'predicted_rating': round(predicted_rating, 2),
        'confidence': confidence,
        'recommendations': recommendations,
        'model_name': encoders['model_name']
    }
    
    return result


def print_prediction_result(result):
    """
    Pretty-print the prediction result.
    
    Args:
        result (dict): Result dictionary from predict()
    """
    if 'error' in result:
        print(f"\n❌ {result['error']}")
        return
    
    print("\n" + "="*70)
    print("PREDICTION RESULT")
    print("="*70)
    print(f"User ID:           {result['user_id']}")
    print(f"Movie ID:          {result['movie_id']}")
    print(f"Movie Title:       {result['movie_title']}")
    print(f"Model:             {result['model_name']}")
    print(f"\n⭐ Predicted Rating: {result['predicted_rating']}/5.0")
    print(f"📊 Confidence:      {result['confidence']}")
    
    print(f"\n🎬 You might also like:")
    for i, rec in enumerate(result['recommendations'], 1):
        print(f"   {i}. {rec['title']} ({rec['genres']}) - avg rating: {rec['avg_rating']}")
    
    print("="*70 + "\n")


def main():
    """Main prediction CLI."""
    parser = argparse.ArgumentParser(
        description='Predict movie ratings for a user-movie pair'
    )
    parser.add_argument('--user_id', type=int, required=True, help='User ID (1-943)')
    parser.add_argument('--movie_id', type=int, required=True, help='Movie ID')
    
    args = parser.parse_args()
    
    result = predict(args.user_id, args.movie_id)
    print_prediction_result(result)


if __name__ == "__main__":
    main()
