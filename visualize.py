import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/country_clustered.csv")

plt.figure(figsize=(8,5))
plt.scatter(df.iloc[:,1], df.iloc[:,2], c=df["Cluster"], cmap="viridis")
plt.title("Country Clusters")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.colorbar(label="Cluster")
plt.show()
