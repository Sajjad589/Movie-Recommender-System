from flask import Flask, request, jsonify, render_template, session
import pickle
import pandas as pd
import hashlib
import json
import os
import requests

app = Flask(__name__)
app.secret_key = 'cinematch_secret_2024'

TMDB_API_KEY = "59f838ed59d182c7166b4410dac33474"
TMDB_BASE    = "https://api.themoviedb.org/3"
TMDB_IMG     = "https://image.tmdb.org/t/p/w500"
TMDB_ORIG    = "https://image.tmdb.org/t/p/original"

print("📦 Model load ho raha hai...")

with open(r'C:\MovieRecommender\model\movie_similarity.pkl', 'rb') as f:
    movie_similarity_df = pickle.load(f)

with open(r'C:\MovieRecommender\model\movie_matrix.pkl', 'rb') as f:
    movie_matrix = pickle.load(f)

movies  = pd.read_csv(r'C:\MovieRecommender\model\movies_clean.csv')
ratings = pd.read_csv(r'C:\MovieRecommender\data\ratings.csv')

movies['clean_title'] = movies['title'].str.replace(
    r'\s*\(\d{4}\)', '', regex=True
).str.strip()

print("✅ Model ready!")

USERS_FILE = r'C:\MovieRecommender\users.json'

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f)

def hash_password(p):
    return hashlib.sha256(p.encode()).hexdigest()

tmdb_cache = {}

def tmdb_search(title):
    if title in tmdb_cache:
        return tmdb_cache[title]
    try:
        r = requests.get(
            f"{TMDB_BASE}/search/movie",
            params={"api_key": TMDB_API_KEY, "query": title, "language": "en-US"},
            timeout=5
        )
        results = r.json().get("results", [])
        if results:
            tmdb_cache[title] = results[0]
            return results[0]
    except:
        pass
    tmdb_cache[title] = None
    return None

def get_trailer(tmdb_id):
    if not tmdb_id:
        return None
    try:
        r = requests.get(
            f"{TMDB_BASE}/movie/{tmdb_id}/videos",
            params={"api_key": TMDB_API_KEY},
            timeout=5
        )
        for v in r.json().get("results", []):
            if v.get("type") == "Trailer" and v.get("site") == "YouTube":
                return f"https://www.youtube.com/embed/{v['key']}?autoplay=1&mute=1"
    except:
        pass
    return None

def get_cast(tmdb_id):
    if not tmdb_id:
        return []
    try:
        r = requests.get(
            f"{TMDB_BASE}/movie/{tmdb_id}/credits",
            params={"api_key": TMDB_API_KEY},
            timeout=5
        )
        cast = r.json().get("cast", [])[:8]
        return [{
            "name":      c.get("name"),
            "character": c.get("character"),
            "photo":     TMDB_IMG + c["profile_path"] if c.get("profile_path") else None
        } for c in cast]
    except:
        return []

def build_movie_obj(row, d=None):
    if d is None:
        d = tmdb_search(row['clean_title'])
    return {
        "movieId":  int(row['movieId']),
        "title":    row['title'],
        "clean":    row['clean_title'],
        "genres":   row['genres'],
        "poster":   TMDB_IMG  + d["poster_path"]   if d and d.get("poster_path")   else None,
        "backdrop": TMDB_ORIG + d["backdrop_path"] if d and d.get("backdrop_path") else None,
        "overview": d.get("overview", "") if d else "",
        "year":     (d.get("release_date") or "")[:4] if d else "",
        "vote":     round(d.get("vote_average", 0), 1) if d else None,
        "tmdb_id":  d.get("id") if d else None,
    }

def search_movies_db(query):
    q = query.lower().strip()
    mask = (
        movies['title'].str.lower().str.contains(q, na=False) |
        movies['clean_title'].str.lower().str.contains(q, na=False)
    )
    matched = movies[mask].copy()
    matched['pos'] = matched['clean_title'].str.lower().str.find(q)
    matched = matched.sort_values('pos')
    return [build_movie_obj(row) for _, row in matched.head(8).iterrows()]

def recommend_by_movie(movie_name, selected_genres=None, n=16):
    q = movie_name.lower().strip()
    mask = (
        movies['title'].str.lower().str.contains(q, na=False) |
        movies['clean_title'].str.lower().str.contains(q, na=False)
    )
    matched = movies[mask]
    if matched.empty:
        return [], None, None

    row      = matched.iloc[0]
    movie_id = row['movieId']
    d        = tmdb_search(row['clean_title'])

    searched_info = build_movie_obj(row, d)
    searched_info['score'] = None

    if movie_id not in movie_similarity_df.columns:
        return [], row['title'], searched_info

    similar = movie_similarity_df[movie_id].sort_values(ascending=False)[1:100]
    top_df  = similar.reset_index()
    top_df.columns = ['movieId', 'score']

    avg_r = ratings.groupby('movieId')['rating'].mean().reset_index()
    avg_r.columns = ['movieId', 'avg_rating']

    result = pd.merge(top_df, movies, on='movieId')
    result = pd.merge(result, avg_r, on='movieId', how='left')

    if selected_genres and len(selected_genres) > 0:
        def has_genre(g):
            return any(sg.lower() in str(g).lower() for sg in selected_genres)
        result = result[result['genres'].apply(has_genre)]

    result = result.head(n)
    out = []
    for _, r in result.iterrows():
        obj = build_movie_obj(r)
        obj['score']      = round(float(r['score']), 2)
        obj['avg_rating'] = round(float(r['avg_rating']), 1) if pd.notna(r['avg_rating']) else None
        out.append(obj)

    return out, row['title'], searched_info

def get_top_movies(genre=None, n=18):
    avg = ratings.groupby('movieId').agg(
        avg_rating=('rating','mean'),
        count=('rating','count')
    ).reset_index()
    avg = avg[avg['count'] >= 50]
    result = pd.merge(avg, movies, on='movieId')
    if genre and genre != 'All':
        result = result[result['genres'].str.contains(genre, case=False, na=False)]
    result = result.sort_values('avg_rating', ascending=False).head(n)
    out = []
    for _, r in result.iterrows():
        obj = build_movie_obj(r)
        obj['avg_rating'] = round(float(r['avg_rating']), 1)
        obj['count']      = int(r['count'])
        out.append(obj)
    return out

def get_trending(n=10):
    top = ratings.groupby('movieId')['rating'].count().reset_index()
    top.columns = ['movieId','count']
    top = top.sort_values('count', ascending=False)
    avg = ratings.groupby('movieId')['rating'].mean().reset_index()
    avg.columns = ['movieId','avg_rating']
    result = pd.merge(pd.merge(top, movies, on='movieId'), avg, on='movieId')
    out = []
    for _, r in result.head(n).iterrows():
        obj = build_movie_obj(r)
        obj['count']      = int(r['count'])
        obj['avg_rating'] = round(float(r['avg_rating']), 1)
        out.append(obj)
    return out

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/search')
def search():
    q = request.args.get('q','')
    if len(q) < 1:
        return jsonify({'results': []})
    return jsonify({'results': search_movies_db(q)})

@app.route('/recommend', methods=['POST'])
def recommend():
    data   = request.get_json()
    name   = data.get('movie_name','')
    genres = data.get('genres',[])
    results, matched_title, searched = recommend_by_movie(name, genres)
    return jsonify({
        'recommendations': results,
        'matched_title':   matched_title,
        'searched_movie':  searched
    })

@app.route('/movie_detail/<int:tmdb_id>')
def movie_detail(tmdb_id):
    try:
        r = requests.get(
            f"{TMDB_BASE}/movie/{tmdb_id}",
            params={"api_key": TMDB_API_KEY, "language": "en-US"},
            timeout=5
        )
        d = r.json()
        return jsonify({
            "title":    d.get("title"),
            "overview": d.get("overview"),
            "poster":   TMDB_IMG  + d["poster_path"]   if d.get("poster_path")   else None,
            "backdrop": TMDB_ORIG + d["backdrop_path"] if d.get("backdrop_path") else None,
            "year":     (d.get("release_date") or "")[:4],
            "vote":     round(d.get("vote_average", 0), 1),
            "runtime":  d.get("runtime"),
            "genres":   [g["name"] for g in d.get("genres", [])],
            "trailer":  get_trailer(tmdb_id),
            "cast":     get_cast(tmdb_id),
        })
    except:
        return jsonify({})

@app.route('/top_movies')
def top_movies():
    genre = request.args.get('genre', None)
    return jsonify({'movies': get_top_movies(genre)})

@app.route('/trending')
def trending():
    return jsonify({'movies': get_trending()})

@app.route('/signup', methods=['POST'])
def signup():
    data     = request.get_json()
    username = data.get('username','').strip()
    password = data.get('password','').strip()
    email    = data.get('email','').strip()
    if not username or not password or not email:
        return jsonify({'success': False, 'message': 'All fields required!'})
    users = load_users()
    if username in users:
        return jsonify({'success': False, 'message': 'Username already exists!'})
    users[username] = {'password': hash_password(password), 'email': email, 'watchlist': []}
    save_users(users)
    session['user'] = username
    return jsonify({'success': True, 'username': username})

@app.route('/login', methods=['POST'])
def login():
    data     = request.get_json()
    username = data.get('username','').strip()
    password = data.get('password','').strip()
    users = load_users()
    if username not in users:
        return jsonify({'success': False, 'message': 'User not found!'})
    if users[username]['password'] != hash_password(password):
        return jsonify({'success': False, 'message': 'Wrong password!'})
    session['user'] = username
    return jsonify({'success': True, 'username': username})

@app.route('/logout', methods=['POST'])
def logout():
    session.pop('user', None)
    return jsonify({'success': True})

@app.route('/watchlist', methods=['GET','POST','DELETE'])
def watchlist():
    if 'user' not in session:
        return jsonify({'success': False, 'message': 'Not logged in'})
    users    = load_users()
    username = session['user']
    if request.method == 'GET':
        return jsonify({'watchlist': users[username].get('watchlist', [])})
    data  = request.get_json()
    movie = data.get('movie', {})
    title = movie.get('title','') if isinstance(movie, dict) else str(movie)
    wl    = users[username].setdefault('watchlist', [])
    if request.method == 'POST':
        if not any((w.get('title') if isinstance(w,dict) else w) == title for w in wl):
            wl.append(movie)
            save_users(users)
        return jsonify({'success': True})
    if request.method == 'DELETE':
        users[username]['watchlist'] = [
            w for w in wsl
            if (w.get('title') if isinstance(w,dict) else w) != title
        ]
        save_users(users)
        return jsonify({'success': True})

@app.route('/session')
def get_session():
    return jsonify({'user': session.get('user', None)})

if __name__ == '__main__':
    print("🚀 http://localhost:5000")
    app.run(debug=True)
