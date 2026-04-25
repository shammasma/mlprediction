"""
Movie Rating Prediction - Model Training Script

This script uses a custom Indian and Hollywood movies dataset,
engineers features, trains models, evaluates them, and saves the best one.
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)

# ==================== CONSTANTS ====================
DATA_DIR = "data"
MODELS_DIR = "models"
MOVIES_FILE = os.path.join(DATA_DIR, "movies.csv")
RATINGS_FILE = os.path.join(DATA_DIR, "ratings.csv")


def load_data():
    """
    Load ratings and movies data from custom dataset.
    
    Returns:
        ratings (pd.DataFrame): User-movie ratings with columns [user_id, movie_id, rating, timestamp]
        movies (pd.DataFrame): Movie info with columns [id, title, genres]
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Check if custom dataset exists
    if not os.path.exists(MOVIES_FILE) or not os.path.exists(RATINGS_FILE):
        print("[ERROR] Custom dataset not found!")
        print("Please run: python build_dataset.py")
        sys.exit(1)
    
    # Load ratings
    ratings = pd.read_csv(RATINGS_FILE)
    
    # Load movies
    movies = pd.read_csv(MOVIES_FILE)
    movies = movies.rename(columns={'id': 'movie_id'})
    
    return ratings, movies


def engineer_features(ratings, movies):
    """
    Engineer features for the ML model.
    
    Engineered features:
    - user_mean_rating: average rating given by the user
    - movie_mean_rating: average rating received by the movie
    - user_rating_count: number of movies the user has rated
    - movie_rating_count: number of ratings the movie has received
    - user_movie_genre_match: does the user prefer this movie's genre?
    - rating_deviation: user_mean_rating - global_mean_rating
    
    Args:
        ratings (pd.DataFrame): Raw ratings data
        movies (pd.DataFrame): Movie information
    
    Returns:
        features (pd.DataFrame): Engineered features with target variable
    """
    print("Engineering features...")
    
    # Rename rating column to avoid conflicts
    ratings = ratings.rename(columns={'rating': 'user_rating'})
    
    # Merge data
    data = ratings.merge(movies, on='movie_id', how='left')
    
    # Use the correct column name
    data['rating'] = data['user_rating']
    
    # Global mean rating
    global_mean = data['rating'].mean()
    
    # User-level statistics
    user_stats = data.groupby('user_id').agg({
        'rating': ['mean', 'count']
    }).reset_index()
    user_stats.columns = ['user_id', 'user_mean_rating', 'user_rating_count']
    
    # Movie-level statistics
    movie_stats = data.groupby('movie_id').agg({
        'rating': ['mean', 'count']
    }).reset_index()
    movie_stats.columns = ['movie_id', 'movie_mean_rating', 'movie_rating_count']
    
    # Genre preference: compute average genre rating per user
    user_genre_pref = data.groupby(['user_id', 'genres'])['rating'].mean().reset_index()
    user_genre_pref.columns = ['user_id', 'genres', 'user_genre_avg']
    
    # Merge features
    features = data.merge(user_stats, on='user_id', how='left')
    features = features.merge(movie_stats, on='movie_id', how='left')
    features = features.merge(user_genre_pref, on=['user_id', 'genres'], how='left')
    
    # Generate user_movie_genre_match: does user's average rating for this genre > global mean?
    features['user_movie_genre_match'] = (features['user_genre_avg'] > global_mean).astype(float)
    features['user_movie_genre_match'] = features['user_movie_genre_match'].fillna(0.5)
    
    # Rating deviation
    features['rating_deviation'] = features['user_mean_rating'] - global_mean
    
    # Handle missing values
    features['user_genre_avg'] = features['user_genre_avg'].fillna(global_mean)
    
    # Select final features
    feature_cols = [
        'user_mean_rating',
        'movie_mean_rating',
        'user_rating_count',
        'movie_rating_count',
        'user_movie_genre_match',
        'rating_deviation'
    ]
    
    X = features[feature_cols].fillna(global_mean)
    y = features['rating']
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Features: {feature_cols}")
    
    return X, y, features[['user_id', 'movie_id', 'title', 'genres']]


def train_models(X_train, y_train, X_test, y_test):
    """
    Train 3 different models and evaluate them.
    
    Models:
    1. Linear Regression (baseline)
    2. Random Forest Regressor
    3. Gradient Boosting Regressor
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
    
    Returns:
        dict: Contains all trained models and their evaluation metrics
    """
    print("\nTraining models...")
    results = {}
    
    # 1. Linear Regression
    print("  • Linear Regression...", end='', flush=True)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    y_pred_lr = np.clip(y_pred_lr, 1.0, 5.0)
    rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
    mae_lr = mean_absolute_error(y_test, y_pred_lr)
    results['Linear Regression'] = {
        'model': lr,
        'rmse': rmse_lr,
        'mae': mae_lr,
        'y_pred': y_pred_lr
    }
    print(f" RMSE={rmse_lr:.4f}, MAE={mae_lr:.4f}")
    
    # 2. Random Forest Regressor
    print("  • Random Forest Regressor...", end='', flush=True)
    rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    y_pred_rf = np.clip(y_pred_rf, 1.0, 5.0)
    rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
    mae_rf = mean_absolute_error(y_test, y_pred_rf)
    results['Random Forest'] = {
        'model': rf,
        'rmse': rmse_rf,
        'mae': mae_rf,
        'y_pred': y_pred_rf
    }
    print(f" RMSE={rmse_rf:.4f}, MAE={mae_rf:.4f}")
    
    # 3. Gradient Boosting Regressor
    print("  • Gradient Boosting Regressor...", end='', flush=True)
    gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    y_pred_gb = np.clip(y_pred_gb, 1.0, 5.0)
    rmse_gb = np.sqrt(mean_squared_error(y_test, y_pred_gb))
    mae_gb = mean_absolute_error(y_test, y_pred_gb)
    results['Gradient Boosting'] = {
        'model': gb,
        'rmse': rmse_gb,
        'mae': mae_gb,
        'y_pred': y_pred_gb
    }
    print(f" RMSE={rmse_gb:.4f}, MAE={mae_gb:.4f}")
    
    return results


def save_best_model(best_model, best_model_name, scaler):
    """
    Save the best trained model and encoders/scalers.
    
    Args:
        best_model: The trained model object
        best_model_name: Name of the best model
        scaler: StandardScaler object (if used)
    """
    print(f"\nSaving best model: {best_model_name}")
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Save best model
    model_path = os.path.join(MODELS_DIR, 'best_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
    
    # Save encoders and metadata
    encoders_path = os.path.join(MODELS_DIR, 'encoders.pkl')
    encoders = {
        'model_name': best_model_name,
        'feature_columns': [
            'user_mean_rating', 'movie_mean_rating', 'user_rating_count',
            'movie_rating_count', 'user_movie_genre_match', 'rating_deviation'
        ]
    }
    with open(encoders_path, 'wb') as f:
        pickle.dump(encoders, f)
    
    print(f"  ✓ Model saved: {model_path}")
    print(f"  ✓ Encoders saved: {encoders_path}")


def print_results_table(results):
    """
    Print a formatted comparison table of all trained models.
    
    Args:
        results (dict): Training results from train_models()
    """
    print("\n" + "="*70)
    print("MODEL COMPARISON TABLE")
    print("="*70)
    print(f"{'Model Name':<25} {'RMSE':<15} {'MAE':<15}")
    print("-"*70)
    
    for model_name, metrics in sorted(results.items(), key=lambda x: x[1].get('rmse', float('inf')) if x[1].get('rmse') else float('inf')):
        rmse = metrics.get('rmse')
        mae = metrics.get('mae')
        
        if rmse is not None:
            print(f"{model_name:<25} {rmse:<15.4f} {mae:<15.4f}")
        else:
            print(f"{model_name:<25} {'N/A':<15} {'N/A':<15}")
    
    print("="*70)


def main():
    """Main training pipeline."""
    print("="*70)
    print("[CUSTOM DATASET] MOVIE RATING PREDICTION - TRAINING")
    print("="*70)
    
    # Step 1: Load data (custom Indian & Hollywood dataset)
    print("\n[*] Loading custom dataset (Indian & Hollywood movies)...")
    ratings, movies = load_data()
    print(f"\n[OK] Dataset loaded:")
    print(f"  - Total Movies: {len(movies)} records")
    print(f"  - Ratings: {len(ratings)} records")
    print(f"  - Rating range: {ratings['rating'].min()}-{ratings['rating'].max()}")
    
    # Step 2: Engineer features
    X, y, metadata = engineer_features(ratings, movies)
    
    # Step 3: Split data
    print(f"\n[*] Splitting data (80/20 train/test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  • Train set: {len(X_train)} samples")
    print(f"  • Test set: {len(X_test)} samples")
    
    # Step 4: Train models
    results = train_models(X_train, y_train, X_test, y_test)
    
    # Step 5: Print comparison table
    print_results_table(results)
    
    # Step 6: Select best model (lowest RMSE)
    best_model_name = None
    best_rmse = float('inf')
    best_model = None
    
    for model_name, metrics in results.items():
        if metrics.get('rmse') is not None:
            if metrics['rmse'] < best_rmse:
                best_rmse = metrics['rmse']
                best_model_name = model_name
                best_model = metrics['model']
    
    print(f"\n🏆 BEST MODEL: {best_model_name} (RMSE: {best_rmse:.4f})")
    
    # Step 8: Save best model
    scaler = StandardScaler()
    save_best_model(best_model, best_model_name, scaler)
    
    print("\n✓ Training complete!")
    print("="*70)


if __name__ == "__main__":
    main()
