import streamlit as st
import pandas as pd
import joblib
import os

# Streamlit config
st.set_page_config(page_title="Book Recommendation Engine", layout="wide")

# Custom CSS for "glassmorphism" or at least a modern look
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .book-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        height: 200px;
        overflow: hidden;
    }
    .book-title {
        color: #ffffff;
        font-size: 18px;
        font-weight: bold;
        margin-bottom: 5px;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .book-author {
        color: #b3b3b3;
        font-size: 14px;
        margin-bottom: 10px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .book-rating {
        color: #4CAF50;
        font-size: 14px;
        font-weight: bold;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Define loading functions with caching to prevent reloading on every interaction
@st.cache_resource
def load_model():
    return joblib.load('svd_model.pkl')

@st.cache_data
def load_features():
    return pd.read_csv('Book_Features.zip', low_memory=False, compression='zip')

@st.cache_data
def load_ratings():
    # Read directly from the compressed zip — pandas handles this natively
    return pd.read_csv('Final_Book_Recommendation_Dataset.zip', low_memory=False, compression='zip')

# Load resources
with st.spinner("Loading Recommendation Model and Dataset (this may take a few seconds on first load)..."):
    try:
        svd = load_model()
        book_features = load_features()
        final_df = load_ratings()
        model_loaded = True
    except Exception as e:
        st.error(f"Error loading models or data: {e}")
        model_loaded = False

st.title("📚 Book Recommendation Engine")
st.markdown("Discover your next favorite read using our Hybrid Collaborative Filtering (SVD) model.")

if model_loaded:
    if "user_id" not in st.session_state:
        st.session_state.user_id = 11676

    # Sidebar
    st.sidebar.header("Test with Sample Users")
    st.sidebar.markdown("Click on a power user to quickly test recommendations:")
    
    sample_users = [11676, 98391, 153662, 23902, 277427]
    for su in sample_users:
        if st.sidebar.button(f"User {su}"):
            st.session_state.user_id = su
            
    st.sidebar.markdown("---")
    
    # Input binds directly to st.session_state.user_id via key
    st.number_input("Or enter any User ID manually:", min_value=1, step=1, key="user_id")
    
    # We can fetch the user ID directly from session state now
    user_id = st.session_state.user_id
    
    if st.button("Get Recommendations", type="primary") or True:
        # Since it's fast, we can just always render the recommendations for the current user_id
        st.subheader(f"Top 12 Recommendations for User {user_id}")
        
        with st.spinner("Generating recommendations..."):
            # Get rated books
            rated_isbns = set(final_df[final_df['User-ID'] == user_id]['ISBN'])
            all_isbns = set(book_features['ISBN'].dropna())
            unrated_isbns = list(all_isbns - rated_isbns)
            
            # Predict top N from a subset for speed
            sample_isbns = unrated_isbns[:5000]
            preds = [svd.predict(user_id, isbn) for isbn in sample_isbns]
            preds.sort(key=lambda x: x.est, reverse=True)
            
            top_preds = preds[:12]
            
            # Display results in a grid
            cols = st.columns(3)
            for idx, p in enumerate(top_preds):
                book_match = book_features[book_features['ISBN'] == p.iid]
                if not book_match.empty:
                    b = book_match.iloc[0]
                    with cols[idx % 3]:
                        st.markdown(f"""
                        <div class="book-card">
                            <div class="book-title">{b.get('Book-Title', 'Unknown Title')}</div>
                            <div class="book-author">by {b.get('Book-Author', 'Unknown Author')}</div>
                            <div class="book-author">Publisher: {b.get('Publisher', 'Unknown')}</div>
                            <div class="book-rating">★ Predicted Rating: {p.est:.2f} / 10.0</div>
                        </div>
                        """, unsafe_allow_html=True)
else:
    st.warning("The model and data are not properly initialized. Please ensure the training script was run successfully.")
