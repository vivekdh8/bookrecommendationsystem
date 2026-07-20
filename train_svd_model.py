import pandas as pd
from surprise import Dataset, Reader, SVD
import joblib

def main():
    print("Loading explicit rating data...")
    # Load dataset
    final_df = pd.read_csv('Final_Book_Recommendation_Dataset.csv', low_memory=False)
    
    # Prepare data for Surprise (explicit ratings only for accuracy)
    reader = Reader(rating_scale=(1, 10))
    explicit_data = final_df[final_df['Book-Rating'] > 0][['User-ID', 'ISBN', 'Book-Rating']]
    surprise_data = Dataset.load_from_df(explicit_data, reader)
    
    # Train on the full explicit dataset
    print(f"Building full trainset with {len(explicit_data)} ratings...")
    trainset = surprise_data.build_full_trainset()
    
    print("Training SVD Model (Hybrid)...")
    svd = SVD(n_factors=50, random_state=42)
    svd.fit(trainset)
    
    print("Saving model to svd_model.pkl...")
    joblib.dump(svd, 'svd_model.pkl')
    print("Training Complete and Model Saved!")

if __name__ == '__main__':
    main()
