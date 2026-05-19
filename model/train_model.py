import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# ========================
# STEP 1 - Data Load Karo
# ========================
print("📦 Data load ho raha hai...")

movies  = pd.read_csv(r'C:\MovieRecommender\data\movies.csv')
ratings = pd.read_csv(r'C:\MovieRecommender\data\ratings.csv')

print(f"✅ Movies:  {movies.shape}")
print(f"✅ Ratings: {ratings.shape}")

# ========================
# STEP 2 - Matrix Banao
# ========================
print("\n🔄 User-Movie matrix ban rahi hai...")

# User-Movie pivot table banao
movie_matrix = ratings.pivot_table(
    index='userId',
    columns='movieId',
    values='rating'
)

# Khali jagah 0 se bharo
movie_matrix_filled = movie_matrix.fillna(0)

print(f"✅ Matrix size: {movie_matrix_filled.shape}")

# ========================
# STEP 3 - Similarity
# ========================
print("\n🔄 Movie similarity calculate ho rahi hai...")

# Movies ke beech similarity nikalo
movie_similarity = cosine_similarity(movie_matrix_filled.T)

# DataFrame banao
movie_similarity_df = pd.DataFrame(
    movie_similarity,
    index=movie_matrix.columns,
    columns=movie_matrix.columns
)

print("✅ Similarity matrix ready!")

# ========================
# STEP 4 - Recommendation
# Function Banao
# ========================
def get_recommendations(user_id, n=10):
    # Check karo user exist karta hai ya nahi
    if user_id not in movie_matrix.index:
        return pd.DataFrame()

    # User ki ratings lo
    user_ratings = movie_matrix.loc[user_id].dropna()

    # Score calculate karo
    scores = {}
    for movie_id, rating in user_ratings.items():
        if movie_id not in movie_similarity_df.columns:
            continue
        similar_movies = movie_similarity_df[movie_id]
        for sim_movie_id, sim_score in similar_movies.items():
            if sim_movie_id not in user_ratings.index:
                if sim_movie_id not in scores:
                    scores[sim_movie_id] = 0
                scores[sim_movie_id] += sim_score * rating

    # Top N movies sort karo
    top_movies = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
    top_df = pd.DataFrame(top_movies, columns=['movieId', 'score'])

    # Title add karo
    result = pd.merge(top_df, movies, on='movieId')[
        ['title', 'genres', 'score']
    ]
    return result

# ========================
# STEP 5 - Test Karo
# ========================
print("\n🎬 Test recommendations for User 1:")
recs = get_recommendations(1, 10)
print(recs.to_string(index=False))

# ========================
# STEP 6 - Save Karo
# ========================
print("\n💾 Model save ho raha hai...")

with open(r'C:\MovieRecommender\model\movie_similarity.pkl', 'wb') as f:
    pickle.dump(movie_similarity_df, f)

with open(r'C:\MovieRecommender\model\movie_matrix.pkl', 'wb') as f:
    pickle.dump(movie_matrix, f)

movies.to_csv(r'C:\MovieRecommender\model\movies_clean.csv', index=False)

print("✅ Sab kuch save ho gaya!")
print("\n🎉 Model ready hai — Frontend banana shuru karo!")