import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import os

app = FastAPI(title="Book Recommendation API")

# Setup CORS for the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading models and data...")
# Load the SVD model
try:
    svd = joblib.load('../svd_model.pkl')
except Exception as e:
    svd = None
    print(f"Failed to load SVD model: {e}")

# Load Book Features and Dataset
try:
    book_features = pd.read_csv('../Book_Features.csv', low_memory=False)
    final_df = pd.read_csv('../Final_Book_Recommendation_Dataset.csv', low_memory=False)
except Exception as e:
    book_features = None
    final_df = None
    print(f"Failed to load data: {e}")

class BookRecommendation(BaseModel):
    title: str
    author: str
    publisher: str
    predicted_rating: float
    isbn: str
    year_of_publication: int
    rating_count: int
    avg_rating: float

@app.get("/recommend/{user_id}", response_model=List[BookRecommendation])
def get_recommendations(user_id: int, n: int = 12):
    if svd is None or book_features is None or final_df is None:
        raise HTTPException(status_code=500, detail="Server not fully initialized with models and data.")
        
    # Get all ISBNs not yet rated by the user
    rated_isbns = set(final_df[final_df['User-ID'] == user_id]['ISBN'])
    all_isbns = set(book_features['ISBN'].dropna())
    unrated_isbns = list(all_isbns - rated_isbns)
    
    if not unrated_isbns:
        return []
    
    # Predict for unrated items (limit to 5000 for speed in real-time API)
    sample_isbns = unrated_isbns[:5000]
    preds = [svd.predict(user_id, isbn) for isbn in sample_isbns]
    preds.sort(key=lambda x: x.est, reverse=True)
    
    top_preds = preds[:n]
    rec_data = []
    for p in top_preds:
        book_match = book_features[book_features['ISBN'] == p.iid]
        if not book_match.empty:
            book_info = book_match.iloc[0]
            rec_data.append({
                'title': str(book_info.get('Book-Title', 'Unknown')),
                'author': str(book_info.get('Book-Author', 'Unknown')),
                'publisher': str(book_info.get('Publisher', 'Unknown')),
                'predicted_rating': round(float(p.est), 2),
                'isbn': str(p.iid),
                'year_of_publication': int(book_info.get('Year-Of-Publication', 0)) if pd.notnull(book_info.get('Year-Of-Publication')) else 0,
                'rating_count': int(book_info.get('Rating-Count', 0)) if pd.notnull(book_info.get('Rating-Count')) else 0,
                'avg_rating': float(book_info.get('Avg-Rating', 0.0)) if pd.notnull(book_info.get('Avg-Rating')) else 0.0
            })
            
    return rec_data

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": svd is not None}
