import pandas as pd
from sqlalchemy import create_engine

# ⚠️ Apna MySQL password yahan daalo
DB_PASSWORD = "14August.pak"  # jo bhi aapka password hai

# MySQL se connect karo
engine = create_engine(
    f'mysql+pymysql://root:{DB_PASSWORD}@localhost/movie_recommender'
)

# CSV files load karo
print("📦 CSV files load ho rahi hain...")
movies  = pd.read_csv(r'C:\MovieRecommender\data\movies.csv')
ratings = pd.read_csv(r'C:\MovieRecommender\data\ratings.csv')
tags    = pd.read_csv(r'C:\MovieRecommender\data\tags.csv')

print(f"✅ Movies:  {movies.shape}")
print(f"✅ Ratings: {ratings.shape}")
print(f"✅ Tags:    {tags.shape}")

# Database mein push karo
print("\n🔄 Database mein import ho raha hai...")
movies.to_sql('movies',   con=engine, if_exists='replace', index=False)
ratings.to_sql('ratings', con=engine, if_exists='replace', index=False)
tags.to_sql('tags',       con=engine, if_exists='replace', index=False)

print("\n✅ Sab data MySQL mein aa gaya!")