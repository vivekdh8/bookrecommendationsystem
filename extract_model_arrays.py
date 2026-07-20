"""
Extract raw numpy arrays from the trained SVD model.
This allows Streamlit Cloud to serve predictions WITHOUT needing scikit-surprise at runtime.
"""
import joblib
import numpy as np
import json

print("Loading trained SVD model...")
svd = joblib.load('svd_model.pkl')
trainset = svd.trainset

# Extract latent factor matrices and biases
pu = svd.pu        # User factors (n_users, n_factors)
qi = svd.qi        # Item factors (n_items, n_factors)
bu = svd.bu        # User biases
bi = svd.bi        # Item biases
global_mean = trainset.global_mean

# Build inner_id -> raw_id mappings
user_id_map = {trainset.to_raw_uid(inner): int(inner) for inner in range(trainset.n_users)}
item_id_map = {trainset.to_raw_iid(inner): int(inner) for inner in range(trainset.n_items)}

# Save numpy arrays
np.save('pu.npy', pu)
np.save('qi.npy', qi)
np.save('bu.npy', bu)
np.save('bi.npy', bi)
np.save('global_mean.npy', np.array([global_mean]))

# Save mappings as JSON (user_id -> inner_idx, isbn -> inner_idx)
with open('user_id_map.json', 'w') as f:
    json.dump(user_id_map, f)

with open('item_id_map.json', 'w') as f:
    json.dump(item_id_map, f)

print(f"Saved: pu {pu.shape}, qi {qi.shape}, bu {bu.shape}, bi {bi.shape}")
print(f"Global mean: {global_mean:.4f}")
print(f"Users: {trainset.n_users:,}, Items: {trainset.n_items:,}")
print("Done! All files extracted. scikit-surprise is no longer needed at runtime.")
