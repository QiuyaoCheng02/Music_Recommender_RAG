import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import joblib
import os
import sys


sys.path.append(os.getcwd())
try:
    from app.recommender_core import MusicRecommender
except ImportError:
    print("❌ Error: Cannot find app.recommender_core. Please run this script from the project root.")
    sys.exit(1)

print("="*60)
print("Starting model training (scikit-learn v1.7+)")
print("="*60)

# path settings
DATA_PATH = 'data/spotify_songs.csv'
MODELS_DIR = 'models'

if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)

# load data
print(f"📂 Reading data: {DATA_PATH}...")
if not os.path.exists(DATA_PATH):
    print(f"❌ Error: {DATA_PATH} not found.")
    sys.exit(1)

df = pd.read_csv(DATA_PATH).dropna()

# feature engineering
print("⚙️ Feature Engineering...")
# popularity tier (used for display/filtering)
df['popularity_tier'], bin_edges = pd.qcut(df['track_popularity'], q=5, labels=[0, 1, 2, 3, 4], retbins=True)
# time features
df['track_album_release_date'] = pd.to_datetime(df['track_album_release_date'], errors='coerce')
df['track_age'] = 2025 - df['track_album_release_date'].dt.year.fillna(2020)
# one-hot
df_encoded = pd.get_dummies(df, columns=['playlist_genre', 'playlist_subgenre'], drop_first=True)



# ==========================================
# train recommendation model (using app.recommender_core)
# ==========================================
print("\n🎧 Building Recommendation System...")

# prepare recommendation data (full dataset)
# reload encoded data for recommendation
recommendation_data = df_encoded.copy()
# Add back the original genre column for display
recommendation_data['playlist_genre'] = df['playlist_genre']

# Feature List
audio_features = ['danceability', 'energy', 'key', 'loudness', 'mode',
                  'speechiness', 'acousticness', 'instrumentalness',
                  'liveness', 'valence', 'tempo', 'duration_ms']
genre_cols = [col for col in df_encoded.columns if 'playlist_genre_' in col or 'playlist_subgenre_' in col]
rec_features = audio_features + genre_cols

# train faiss index
scaler = StandardScaler()
X_rec = recommendation_data[rec_features]
X_rec_scaled = scaler.fit_transform(X_rec)

# Normalize for Cosine Similarity
import faiss
X_rec_scaled = np.ascontiguousarray(X_rec_scaled, dtype=np.float32)
faiss.normalize_L2(X_rec_scaled)

# Build FAISS Index (Inner Product)
d = X_rec_scaled.shape[1]
index = faiss.IndexFlatIP(d)
index.add(X_rec_scaled)

print(f"✅ FAISS Index built with {index.ntotal} vectors.")

# encapsulate object (using class from app.recommender_core)
recommender = MusicRecommender(
    scaler=scaler,
    song_data=recommendation_data,
    features=rec_features
)

print("✅ Recommendation Model Encapsulated!")

# Save recommendation model object (without index)
joblib.dump(recommender, os.path.join(MODELS_DIR, 'music_recommender.pkl'))

# Save FAISS index separately
faiss.write_index(index, os.path.join(MODELS_DIR, 'music_recommender.index'))

# Save auxiliary files
joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
recommendation_data.to_csv(os.path.join(MODELS_DIR, '../data/processed_songs.csv'), index=False)

print("\n" + "="*60)
print("🎉 All models retrained and saved locally!")
print("👉 Now please restart: uvicorn app.main:app --reload")
print("="*60)