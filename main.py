import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
num_customers = 500
data = {
    'CustomerID': range(1, num_customers + 1),
    'PurchaseFrequency': np.random.poisson(lam=5, size=num_customers), # Purchases per month
    'AverageOrderValue': np.random.normal(loc=50, scale=20, size=num_customers), # Average spend per order
    'ProductCategoryA': np.random.randint(0, 10, size=num_customers), # Number of items from category A
    'ProductCategoryB': np.random.randint(0, 10, size=num_customers), # Number of items from category B
    'ProductCategoryC': np.random.randint(0, 10, size=num_customers)  # Number of items from category C
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning & Preprocessing ---
# (In this synthetic dataset, no cleaning is strictly needed but real data would require this step)
# --- 3. Analysis: Customer Segmentation using K-Means Clustering ---
# Select features for clustering
X = df[['PurchaseFrequency', 'AverageOrderValue', 'ProductCategoryA', 'ProductCategoryB', 'ProductCategoryC']]
# Determine optimal number of clusters (e.g., using the Elbow method -  simplified here)
# In a real-world scenario, more robust methods for determining k should be used.
kmeans = KMeans(n_clusters=3, random_state=42) # Choosing 3 clusters as an example.
kmeans.fit(X)
df['Cluster'] = kmeans.labels_
# --- 4. Visualization ---
# Visualize clusters (example using first two features)
plt.figure(figsize=(8, 6))
sns.scatterplot(x='PurchaseFrequency', y='AverageOrderValue', hue='Cluster', data=df, palette='viridis')
plt.title('Customer Segmentation based on Purchase Frequency and Average Order Value')
plt.xlabel('Purchase Frequency')
plt.ylabel('Average Order Value')
plt.savefig('customer_segments.png')
print("Plot saved to customer_segments.png")
# Analyze cluster characteristics
print("\nCluster Characteristics:")
print(df.groupby('Cluster')[['PurchaseFrequency', 'AverageOrderValue', 'ProductCategoryA', 'ProductCategoryB', 'ProductCategoryC']].mean())
#Further analysis can be done based on the cluster characteristics to understand each segment.  For example, you could create a bar chart showing the average values of ProductCategoryA,B,C for each cluster to understand product affinity.