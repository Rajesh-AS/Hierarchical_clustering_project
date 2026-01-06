import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
import os

# -------------------------
# Base directory
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Correct data path
DATA_PATH = os.path.join(BASE_DIR, "data", "country_data.csv")

# -------------------------
# Load dataset
# -------------------------
df = pd.read_csv(DATA_PATH)

print("✅ Dataset loaded successfully")

# -------------------------
# Select numeric columns
# -------------------------
X = df.select_dtypes(include=["int64", "float64"])

# -------------------------
# Scaling
# -------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------
# Hierarchical Clustering
# -------------------------
model = AgglomerativeClustering(n_clusters=3, linkage="ward")
df["Cluster"] = model.fit_predict(X_scaled)

# -------------------------
# Save output
# -------------------------
output_path = os.path.join(BASE_DIR, "data", "country_clustered.csv")
df.to_csv(output_path, index=False)

print("✅ Clustering completed")
print(f"📁 Output saved at: {output_path}")
