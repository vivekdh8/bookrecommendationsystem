import streamlit as st
import pandas as pd
import numpy as np
import json

# Streamlit config
st.set_page_config(page_title="Book Recommendation Engine", layout="wide")

# Custom CSS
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

@st.cache_resource
def load_model_arrays():
    import zipfile, os, tempfile
    # Extract model arrays from zip into a temp directory
    with zipfile.ZipFile('model_arrays.zip', 'r') as z:
        tmp = tempfile.mkdtemp()
        z.extractall(tmp)
    pu = np.load(os.path.join(tmp, 'pu.npy'))
    qi = np.load(os.path.join(tmp, 'qi.npy'))
    bu = np.load(os.path.join(tmp, 'bu.npy'))
    bi = np.load(os.path.join(tmp, 'bi.npy'))
    global_mean = float(np.load(os.path.join(tmp, 'global_mean.npy'))[0])
    with open(os.path.join(tmp, 'user_id_map.json'), 'r') as f:
        user_id_map = json.load(f)
    with open(os.path.join(tmp, 'item_id_map.json'), 'r') as f:
        item_id_map = json.load(f)
    return pu, qi, bu, bi, global_mean, user_id_map, item_id_map

@st.cache_data
def load_features():
    return pd.read_csv('Book_Features.zip', low_memory=False, compression='zip')

@st.cache_data
def load_ratings():
    return pd.read_csv('Final_Book_Recommendation_Dataset.zip', low_memory=False, compression='zip')

def predict_rating(user_id, isbn, pu, qi, bu, bi, global_mean, user_id_map, item_id_map):
    """Pure numpy SVD prediction — no scikit-surprise needed."""
    uid = user_id_map.get(str(user_id))
    iid = item_id_map.get(str(isbn))
    est = global_mean
    if uid is not None:
        est += bu[uid]
    if iid is not None:
        est += bi[iid]
    if uid is not None and iid is not None:
        est += np.dot(pu[uid], qi[iid])
    return float(np.clip(est, 1, 10))

# Load resources
with st.spinner("Loading Recommendation Model and Dataset (first load may take ~30 seconds)..."):
    try:
        pu, qi, bu, bi, global_mean, user_id_map, item_id_map = load_model_arrays()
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

    st.number_input("Or enter any User ID manually:", min_value=1, step=1, key="user_id")

    user_id = st.session_state.user_id

    if st.button("Get Recommendations", type="primary") or True:
        st.subheader(f"Top 12 Recommendations for User {user_id}")

        with st.spinner("Generating recommendations..."):
            rated_isbns = set(final_df[final_df['User-ID'] == user_id]['ISBN'])
            all_isbns = set(book_features['ISBN'].dropna())
            unrated_isbns = list(all_isbns - rated_isbns)

            sample_isbns = unrated_isbns[:5000]
            preds = [(isbn, predict_rating(user_id, isbn, pu, qi, bu, bi, global_mean, user_id_map, item_id_map))
                     for isbn in sample_isbns]
            preds.sort(key=lambda x: x[1], reverse=True)
            top_preds = preds[:12]

            cols = st.columns(3)
            for idx, (isbn, rating) in enumerate(top_preds):
                book_match = book_features[book_features['ISBN'] == isbn]
                if not book_match.empty:
                    b = book_match.iloc[0]
                    with cols[idx % 3]:
                        st.markdown(f"""
                        <div class="book-card">
                            <div class="book-title">{b.get('Book-Title', 'Unknown Title')}</div>
                            <div class="book-author">by {b.get('Book-Author', 'Unknown Author')}</div>
                            <div class="book-author">Publisher: {b.get('Publisher', 'Unknown')}</div>
                            <div class="book-rating">★ Predicted Rating: {rating:.2f} / 10.0</div>
                        </div>
                        """, unsafe_allow_html=True)
else:
    st.warning("The model and data are not properly initialized. Please ensure all model files are present.")
