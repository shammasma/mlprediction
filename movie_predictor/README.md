# 🎬 Movie Rating Prediction ML Project

A complete end-to-end machine learning project for predicting movie ratings using collaborative filtering and ensemble learning. Includes a Flask backend API and an interactive dark-themed web UI.

## 📋 Features

- **Automatic Dataset Download**: Fetches MovieLens 100K dataset automatically
- **Feature Engineering**: 6 engineered features including user/movie statistics and genre preferences
- **Multiple Models**: 
  - Linear Regression (baseline)
  - Random Forest Regressor (200 trees, max_depth=10)
  - Gradient Boosting Regressor (200 estimators, learning_rate=0.05)
- **Model Comparison**: Automatic evaluation and selection of best model based on RMSE
- **REST API**: Flask backend with CORS support
- **Interactive Web UI**: Dark cinema theme with smooth animations
- **Movie Recommendations**: Content-based recommendations based on genre similarity
- **Prediction History**: Local storage of recent predictions

## 📁 Project Structure

```
movie_predictor/
├── data/                      # Dataset files
│   └── movies.csv            # Movie metadata (titles, genres)
├── models/                    # Saved models (.pkl files)
│   ├── best_model.pkl        # Best trained model
│   ├── encoders.pkl          # Feature encoders and metadata
│   └── movie_metadata.json   # Movie details for UI display
├── app/
│   ├── app.py                # Flask backend API
│   └── templates/
│       └── index.html        # Frontend UI
├── build_dataset.py          # Dataset generation script
├── train.py                  # Model training script
├── predict.py                # Prediction utility script
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the Dataset

```bash
python build_dataset.py
```

This generates `data/ratings.csv` with synthetic user ratings.

### 3. Train the Model

```bash
python train.py
```

This will:
- Load the movie and ratings data
- Engineer 6 features from the raw data
- Train and compare 3 different models
- Save the best model to `models/best_model.pkl`
- Print a comparison table of all models

**Expected Runtime**: 2-5 minutes (depends on system)

### 4. Run the Web Application

```bash
python app/app.py
```

Then open http://localhost:5000 in your browser.

### 5. Make Predictions (Optional - CLI)

In a separate terminal, use the prediction utility:

```bash
python predict.py --user_id 42 --movie_id 302
```

Output:
```
======================================================================
PREDICTION RESULT
======================================================================
User ID:           42
Movie ID:          302
Movie Title:       Terminator 2: Judgment Day (1991)
Model:             Gradient Boosting

⭐ Predicted Rating: 4.32/5.0
📊 Confidence:      High

🎬 You might also like:
   1. Terminator, The (1984) (action) - avg rating: 4.12
   2. True Lies (1994) (action) - avg rating: 3.98
   3. Mission: Impossible (1996) (action) - avg rating: 3.87
   ...
======================================================================
```

## 🎯 API Endpoints

### GET /
Serves the main HTML frontend.

### POST /predict
Predicts a movie rating for a user.

**Request:**
```json
{
  "user_id": 42,
  "movie_id": 302
}
```

**Response:**
```json
{
  "user_id": 42,
  "movie_id": 302,
  "movie_title": "Terminator 2: Judgment Day (1991)",
  "movie_genres": "action",
  "predicted_rating": 4.32,
  "confidence": "High",
  "recommendations": [
    {
      "movie_id": 1,
      "title": "Terminator, The (1984)",
      "genres": "action",
      "avg_rating": 4.12
    },
    ...
  ]
}
```

### GET /movies
Returns list of all movies for autocomplete.

**Response:**
```json
[
  {"movie_id": 1, "title": "Movie Title 1", "genres": "action"},
  {"movie_id": 2, "title": "Movie Title 2", "genres": "comedy"},
  ...
]
```

### GET /users
Returns list of all valid user IDs.

**Response:**
```json
[1, 2, 3, ..., 943]
```

## 🧠 Feature Engineering

The model uses 6 engineered features:

1. **user_mean_rating**: Average rating given by the user
2. **movie_mean_rating**: Average rating received by the movie
3. **user_rating_count**: Number of movies the user has rated
4. **movie_rating_count**: Number of ratings the movie has received
5. **user_movie_genre_match**: Binary indicator if user prefers the movie's genre
6. **rating_deviation**: Difference between user's mean rating and global mean

## 📊 Model Performance

The training script evaluates all 3 models on the test set (20% of data) and automatically selects the best one based on lowest RMSE.

Example output:
```
======================================================================
MODEL COMPARISON TABLE
======================================================================
Model Name              RMSE            MAE
------================================================================
Gradient Boosting       0.7234          0.5621
Random Forest           0.7456          0.5834
Linear Regression       0.8123          0.6412
======================================================================

🏆 BEST MODEL: Gradient Boosting (RMSE: 0.7234)
```

## 🎨 UI Features

- **Dark Cinema Theme**: Deep navy/black background with gold accents
- **Animated Film Strip**: Wiggling film strip at the top
- **Movie Search**: Live autocomplete dropdown with genre info
- **User ID Input**: Numeric input (1-943)
- **Prediction Results**:
  - Animated star rating display (★☆)
  - Confidence badge (Low/Medium/High with color coding)
  - Movie title and genre information
  - 5 recommended movies based on genre similarity
- **History Tracking**: Recent 5 predictions stored in localStorage
- **Smooth Animations**: Fade and slide transitions throughout
- **Responsive Design**: Works on desktop and mobile

## 🔍 Edge Cases Handled

- ✅ Unknown user ID → Error message with guidance
- ✅ Unknown movie ID → Error message with guidance
- ✅ Missing user-genre data → Fallback to global mean
- ✅ Invalid predictions → Clamped to [1.0, 5.0] range
- ✅ No recommendations found → Shows message

## 🛠️ Technical Stack

- **Backend**: Flask, Flask-CORS
- **ML**: scikit-learn, pandas, numpy
- **Frontend**: Vanilla JavaScript (no frameworks), HTML5, CSS3
- **Fonts**: Google Fonts (Playfair Display, Inter)
- **Icons**: Font Awesome via CDN

## 📦 Dependencies

See `requirements.txt`:
```
pandas           # Data manipulation
numpy            # Numerical computing
scikit-learn     # ML algorithms
flask            # Web framework
flask-cors       # Cross-origin requests
matplotlib       # Visualization (for exploration)
seaborn          # Statistical visualization
```

## 🎓 Dataset Information

- **Source**: Custom Indian & Hollywood movies dataset (generated via `build_dataset.py`)
- **Rating Scale**: 1-5 stars
- **Genres**: Action, Drama, Comedy, Thriller, Romance, Sci-Fi, and more

## 🔧 Configuration

### Random Seed
All models use `seed=42` for reproducibility.

### Train/Test Split
80/20 split with shuffle enabled.

### Model Hyperparameters

**Random Forest:**
- n_estimators: 200
- max_depth: 10
- n_jobs: -1 (parallel processing)

**Gradient Boosting:**
- n_estimators: 200
- learning_rate: 0.05

## 💡 Tips

1. Run `build_dataset.py` first to generate the ratings data
2. Model training takes 1-3 minutes depending on system specs
3. Use User IDs 1-943 for predictions (from the dataset)
4. Movie IDs range from 1-1682
5. Check browser console for API debugging

## 🐛 Troubleshooting

**Port 5000 already in use:**
```bash
# On Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# On macOS/Linux
lsof -i :5000
kill -9 <PID>
```

**Model not found:**
Make sure to run `python train.py` first before starting the app.

**Dataset not found:**
Run `python build_dataset.py` to generate the ratings data first.

## 📈 Future Enhancements

- [ ] User-based collaborative filtering
- [ ] Deep learning models (neural networks)
- [ ] Real-time model retraining
- [ ] Database integration for prediction history
- [ ] User rating submission and model feedback
- [ ] Genre-specific models
- [ ] A/B testing framework for model comparison

## 📄 License

This project is open source. Feel free to use the code for learning and research purposes.

## 🤝 Contributing

Feel free to fork, modify, and improve this project!

---

Built with ❤️ for movie enthusiasts and ML practitioners.
