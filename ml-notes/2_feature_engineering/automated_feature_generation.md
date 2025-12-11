# Deep Feature Synthesis (DFS) — Competition Essentials

## 1️⃣ What is Deep Feature Synthesis?
- DFS is an **automated feature engineering method** that generates **new features from raw tables**.  
- Combines:
  - Aggregations (sum, mean, max, min, count, etc.)  
  - Transformations (differences, ratios, time-based features)  
- Often implemented using **featuretools** in Python.

---

## 2️⃣ Use Case
- Tabular datasets with **relational or multi-table data**.  
- When you want to **automatically generate meaningful features** instead of manually engineering them.  
- Works well for:
  - Customer transactions  
  - Time-series events  
  - Multi-entity datasets

---

## 3️⃣ Strengths
- **Automates feature engineering** → saves time.  
- Can generate **hundreds to thousands of potentially useful features**.  
- Works well with **tree-based models** (LightGBM, XGBoost, CatBoost) or linear models with regularization.  
- Easily integrates into pipelines.

---

## 4️⃣ Weaknesses
- Can generate **too many features**, leading to memory and overfitting issues.  
- Not all features are predictive → requires **feature selection** afterward.  
- Slightly slower than hand-engineered pipelines.  
- Less effective for **very small datasets**.

---

## 5️⃣ Metrics / Impact
- Can improve **R², RMSE, MAE** if generated features capture hidden patterns.  
- Works best when:
  - Raw features are **sparse or relational**  
  - Target is influenced by **combinations or aggregates** of existing features

---

## 6️⃣ Competition Strategy
- Use when:
  - ✔ You have **relational or multi-table data**  
  - ✔ You want **fast automated feature generation**  
  - ✔ Tree-based or ensemble models will consume many features efficiently

- Avoid when:
  - ❌ Dataset is tiny or fully numeric  
  - ❌ You cannot manage **high-dimensional features**  
  - ❌ You need full **control over feature design**  

#### Example operations (primitives)

1. Aggregation primitives

sum, mean, max, min, std

2. Transform primitives

day, month, weekday, is_weekend

log, sqrt, z-score

3. Deep features

Combine multiple primitives: e.g., mean of max of transactions per customer.


---

### TL;DR
- **DFS = automated generation of features from raw/relational data.**  
- Extremely useful in competitions to **rapidly enrich your dataset**.  
- Best with **tree-based ensembles or stacking pipelines**.





**Notes / Caveats**

- DFS can explode the number of features, so consider feature selection afterward.
- Works especially well with tree-based models (XGBoost, LightGBM, CatBoost).
- Not always useful for linear regression if features are highly correlated.












# Crossed Features — Competition Essentials

## 1️⃣ What are Crossed Features?
- **Crossed features** are created by **combining two or more categorical features** to form a **new categorical feature** representing their joint effect.  
- Example:
  - `feature1 = color (red, blue)`  
  - `feature2 = size (S, M, L)`  
  - Crossed feature → `color_size = red_S, red_M, blue_L, ...`  

- Captures **interaction effects** not visible in individual features.

---

## 2️⃣ Use Case
- High-cardinality categorical features where **interactions matter**.  
- Often useful in:
  - Tabular datasets  
  - Recommendation systems  
  - Click-through rate prediction  
  - Any dataset where feature interactions drive the target  

- Can be used with **linear models, tree-based models, or embedding-based models**.

---

## 3️⃣ Strengths
- Captures **nonlinear interactions** between categorical features.  
- Often improves **linear and logistic model performance**.  
- Simple to implement using **pandas, sklearn, or featuretools**.  
- Can be combined with **target encoding** for high-cardinality crossed features.

---

## 4️⃣ Weaknesses
- **High cardinality explosion** → can lead to:
  - Memory issues  
  - Sparse features  
  - Overfitting  
- Must **regularize or encode** carefully.  
- Minimal impact for tree-based models if trees can already capture interactions.

---

## 5️⃣ Metrics / Impact
- Improves metrics like **R², RMSE, MAE, log-loss, AUC** when interactions are predictive.  
- Works best when interaction effects are **strong and linear/nonlinear**.

---

## 6️⃣ Competition Strategy
- Use as:
  - ✔ Feature engineering for **linear/logistic models**  
  - ✔ Combined with **target encoding** for high-cardinality interactions  
  - ✔ Optional for tree-based models (sometimes minor benefit)  

- Avoid when:
  - ❌ Too many categorical values → high dimensionality  
  - ❌ Trees or ensembles already capture interactions efficiently  

---

### TL;DR
- **Crossed features = new features capturing interactions between categorical features.**  
- Extremely useful in competitions for **linear or logistic models**, optional for tree-based models.  
- Must handle high cardinality carefully to avoid overfitting.

##### Crossed Features in Tabular Data

### 1️⃣ What are crossed features?

* **Definition:** A crossed feature is a new feature created by combining **two or more categorical features** (or numeric features binned into categories).
* **Purpose:** Captures **interactions** that linear models can’t see otherwise.
* **Example:**

```
Neighborhood = "CollgCr"
HouseStyle = "2Story"
CrossedFeature = "CollgCr_2Story"
```

* Reveals patterns like: "houses in CollgCr with 2-story tend to be more expensive."

---

### 2️⃣ When to use crossed features

* After handling categorical features (fill missing, map ordinals, encode high-cardinality).
* Can be used before one-hot encoding or with target encoding.
* Works best for **linear or shallow models** that can’t automatically capture interactions (e.g., Lasso, Ridge, Linear Regression).

---

### 3️⃣ How to create crossed features

#### Option A: Simple string combination (for low-cardinality features)

```python
# Cross Neighborhood and HouseStyle
X_train['Neighborhood_HouseStyle'] = X_train['Neighborhood'] + "_" + X_train['HouseStyle']
X_test['Neighborhood_HouseStyle'] = X_test['Neighborhood'] + "_" + X_test['HouseStyle']
```

* Then one-hot encode or target encode this new feature.

#### Option B: Using pandas `cat.codes` for numeric interaction

```python
# Convert categorical to codes
X_train['Neighborhood_code'] = X_train['Neighborhood'].astype('category').cat.codes
X_train['HouseStyle_code'] = X_train['HouseStyle'].astype('category').cat.codes

# Multiply codes (numeric interaction)
X_train['Neighborhood_HouseStyle_cross'] = X_train['Neighborhood_code'] * X_train['HouseStyle_code']

# Same for test set
X_test['Neighborhood_code'] = X_test['Neighborhood'].astype('category').cat.codes
X_test['HouseStyle_code'] = X_test['HouseStyle'].astype('category').cat.codes
X_test['Neighborhood_HouseStyle_cross'] = X_test['Neighborhood_code'] * X_test['HouseStyle_code']
```

* Useful as a numeric representation for linear models.

---

### 4️⃣ Cross only meaningful features

* Avoid crossing all features — combinatorial explosion increases feature space dramatically.
* Good candidates in Ames Housing:

  * `Neighborhood` × `HouseStyle`
  * `ExterQual` × `KitchenQual`
  * `GarageType` × `GarageFinish`
  * `OverallQual` × `OverallCond` (if numeric)

---

### 5️⃣ After creating crossed features

1. Treat them like other categorical features:

   * One-hot encode if low-cardinality
   * Target encode if high-cardinality
2. Combine with numeric features for your model.
3. Optionally scale numeric interactions for linear models.

💡 **Tip:** Tree-based models (Random Forest, XGBoost, LGBM) can automatically capture interactions, so crossed features are mostly useful for **linear models**.



---

## Pairwise Multiplicative / Additive Transforms

### 1️⃣ What are pairwise transforms?

* **Definition:** New features created by combining **two numeric features** via simple arithmetic operations:

  * **Additive:** `feature1 + feature2`
  * **Multiplicative:** `feature1 * feature2`
* **Purpose:** Capture **interactions between numeric features** that linear models cannot detect alone.

---

### 2️⃣ When to use

* **After numeric preprocessing:** scaling, Gaussianization, outlier handling, etc.
* **Before modeling:** especially useful for **linear models** like Lasso, Ridge, or ElasticNet.
* Optional for tree-based models (Random Forest, XGBoost), as they can learn interactions automatically.

---

### 3️⃣ How to create pairwise features

#### Option A: Additive Transform

```python
numeric_features = ['GrLivArea', 'TotalBsmtSF', 'GarageArea']

for i in range(len(numeric_features)):
    for j in range(i+1, len(numeric_features)):
        f1 = numeric_features[i]
        f2 = numeric_features[j]
        X_train[f'{f1}_plus_{f2}'] = X_train[f1] + X_train[f2]
        X_test[f'{f1}_plus_{f2}'] = X_test[f1] + X_test[f2]
```

#### Option B: Multiplicative Transform

```python
for i in range(len(numeric_features)):
    for j in range(i+1, len(numeric_features)):
        f1 = numeric_features[i]
        f2 = numeric_features[j]
        X_train[f'{f1}_times_{f2}'] = X_train[f1] * X_train[f2]
        X_test[f'{f1}_times_{f2}'] = X_test[f1] * X_test[f2]
```

* Only select meaningful numeric features to avoid combinatorial explosion.

---

### 4️⃣ After creating pairwise features

1. Handle **missing values** (if any).
2. Optionally **scale** the new features for linear models.
3. Combine with categorical features for your final model.

💡 **Tip:**

* Pairwise multiplicative features often have **high variance** → robust scaling or log-transform can help.
* Only generate **selected pairs** for large datasets to avoid too many features.


## Mutual Information–Based Feature Selection

### 1️⃣ What is Mutual Information (MI)?

* **Definition:** MI measures the **dependency between two variables**.
* **Interpretation:**

  * MI = 0 → variables are independent
  * Higher MI → stronger dependency
* Unlike correlation, MI can capture **non-linear relationships** between features and target.

---

### 2️⃣ When to use MI for feature selection

* Works for **numeric and categorical features**.
* Useful for **filtering irrelevant features** before modeling.
* Can be used **before or after preprocessing**, but typically after handling missing values.

---

### 3️⃣ How to compute MI in Python

```python
from sklearn.feature_selection import mutual_info_regression
import pandas as pd

# X_train: feature dataframe, y_train: target
mi_scores = mutual_info_regression(X_train, y_train)
mi_scores = pd.Series(mi_scores, index=X_train.columns)
mi_scores = mi_scores.sort_values(ascending=False)

print(mi_scores.head(20))
```

* Use the **top-k features** based on MI scores for modeling.

---

### 4️⃣ Notes and tips

* MI is **univariate**: considers one feature at a time.
* For categorical targets, use `mutual_info_classif` instead of `mutual_info_regression`.
* MI does not capture **redundancy** between features, so combining with other methods (like recursive feature elimination) can help.
* Can be used as a **filter step** before regularization-based models (Lasso, Ridge) or tree-based models.

💡 **Tip:** MI scores are always non-negative. Use them to rank and drop irrelevant features to reduce dimensionality and noise.






---


## Fourier Features (for Periodic Behavior)

### 1️⃣ What are Fourier Features?

* **Definition:** Fourier features are a way to encode **periodic or cyclical behavior** in numeric data.
* **Purpose:** Capture **repeating patterns** in features such as time-of-day, day-of-week, or seasonal effects.
* **Method:** Transform a numeric variable `x` into sine and cosine components:

  [
  ext{sin}(2 \pi x / P), \quad \text{cos}(2 \pi x / P)
  ]

  where `P` is the period (e.g., 24 for hours, 7 for days).

---

### 2️⃣ When to use

* Time-series datasets with **cyclical patterns**.
* Encoding **dates, hours, months, or angles**.
* Useful for **linear or tree-based models** that cannot inherently handle cyclical data.

---

### 3️⃣ How to create Fourier Features in Python

```python
import numpy as np
import pandas as pd

# Example: day of the week (0=Monday, 6=Sunday)
day_of_week = X_train['DayOfWeek']
period = 7  # one week

X_train['DayOfWeek_sin'] = np.sin(2 * np.pi * day_of_week / period)
X_train['DayOfWeek_cos'] = np.cos(2 * np.pi * day_of_week / period)

X_test['DayOfWeek_sin'] = np.sin(2 * np.pi * X_test['DayOfWeek'] / period)
X_test['DayOfWeek_cos'] = np.cos(2 * np.pi * X_test['DayOfWeek'] / period)
```

* Repeat for other cyclical features like **month, hour, season**.

---

### 4️⃣ Tips

* Always **use the same period** for training and test sets.
* Can be combined with **other numeric features**.
* **Avoid using the original cyclical integer feature** after Fourier transformation to prevent multicollinearity.
* Works well for both **regression and classification tasks**.


---

## Learned Embeddings for Categorical Variables

### 1️⃣ What are Learned Embeddings?

* **Definition:** Low-dimensional continuous vector representations for **categorical variables** learned during model training.
* **Purpose:** Capture **similarity relationships** between categories.
* Commonly used in **deep learning models**.

---

### 2️⃣ When to use

* High-cardinality categorical features.
* Deep learning models (MLP, RNN, Transformer).
* Tasks where **categorical relationships** are complex and not captured by one-hot encoding.

---

### 3️⃣ How it works

1. Map each category to an integer index.
2. Initialize a **learnable embedding vector** for each category.
3. During model training, embeddings are updated via backpropagation.
4. Model learns **similarity in latent space** (categories with similar effects have similar embeddings).

---

### 4️⃣ Python Example (PyTorch)

```python
import torch
import torch.nn as nn

# Suppose we have a categorical feature with 100 categories
num_categories = 100
embedding_dim = 8  # size of embedding vector

embedding = nn.Embedding(num_categories, embedding_dim)

# Example batch of indices
batch_indices = torch.tensor([1, 5, 20, 15])
embedded = embedding(batch_indices)
print(embedded.shape)  # torch.Size([4, 8])
```

* Integrate embeddings into the rest of your neural network.

---

### 5️⃣ Tips

* Choose **embedding dimension** based on number of categories (rule of thumb: min(50, number_categories // 2)).
* Can combine multiple embeddings for different categorical features.
* Embeddings can also be **extracted and used for other models** as features.
* Useful for **structured data deep learning**, recommender systems, NLP categorical inputs.


---


## Autoencoder Latent Features (for Tabular Data)

### 1️⃣ What are Autoencoder Latent Features?

* **Definition:** Compressed representation (bottleneck layer) of input data learned by an autoencoder.
* **Purpose:** Capture **most informative patterns** in data while reducing dimensionality.
* Can be used as **features for downstream models**.

---

### 2️⃣ When to use

* Tabular data with many features (high-dimensional).
* To **extract non-linear relationships** not captured by PCA or linear transforms.
* As a **dimensionality reduction** step before traditional ML models.

---

### 3️⃣ How it works

1. Autoencoder consists of:

   * Encoder: compress input to **latent space**
   * Decoder: reconstruct input from latent space
2. Train autoencoder to **minimize reconstruction loss**
3. Use the encoder output as **latent features**

---

### 4️⃣ Python Example (PyTorch)

```python
import torch
import torch.nn as nn

# Example: 50 input features, latent dimension 10
input_dim = 50
latent_dim = 10

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z

# Initialize model, optimizer, loss
model = Autoencoder()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# x_train_tensor: torch tensor of shape [num_samples, input_dim]
for epoch in range(100):
    optimizer.zero_grad()
    x_recon, z = model(x_train_tensor)
    loss = criterion(x_recon, x_train_tensor)
    loss.backward()
    optimizer.step()

# Extract latent features
with torch.no_grad():
    latent_features = model.encoder(x_train_tensor)
```

* `latent_features` can be concatenated with original features or used alone.

---

### 5️⃣ Tips

* Use **ReLU or LeakyReLU** activations for non-linearity.
* Latent dimension should be **smaller than input** but large enough to capture signal.
* Can combine latent features from multiple autoencoders.
* Works well with **tabular data**, especially after **scaling numeric features**.


---


## Using Tree-Based Models to Extract “Leaf Embeddings”

### 1️⃣ What are Leaf Embeddings?

* **Definition:** Representation of a sample based on the **leaves it falls into** across a tree ensemble (Random Forest, Gradient Boosting).
* **Purpose:** Capture **complex, non-linear interactions** automatically learned by trees.
* Essentially, a sample is represented by a **sparse binary vector** indicating which leaves it belongs to.

---

### 2️⃣ When to use

* Tabular data with **complex non-linear relationships**.
* As a **feature engineering step** before training a linear or neural network model.
* Can be used in **stacking ensembles** or combined with other features.

---

### 3️⃣ How it works

1. Train a **tree-based model** (e.g., RandomForestRegressor).
2. For each sample, determine which **leaf node** it ends up in for each tree.
3. Encode the leaf indices as **categorical features** or **one-hot vectors**.
4. Use these embeddings as **new features** for downstream models.

---

### 4️⃣ Python Example (Scikit-learn)

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

# Train a random forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Get leaf indices
leaf_indices_train = rf.apply(X_train)  # shape [n_samples, n_trees]
leaf_indices_test = rf.apply(X_test)

# One-hot encode leaf indices
encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
X_train_leaf = encoder.fit_transform(leaf_indices_train)
X_test_leaf = encoder.transform(leaf_indices_test)

# X_train_leaf / X_test_leaf can now be used as features
```

* Can also **concatenate** with original features or other embeddings.

---

### 5️⃣ Tips

* Works with **RandomForest, XGBoost, LightGBM, CatBoost**.
* **Sparse matrices** are often used for efficiency.
* Reduces the need for manual feature engineering.
* Can be used in **stacking or blending ensembles** for improved performance.



---

## Using K-Means Cluster ID as a Feature

### 1️⃣ What is it?

* **Definition:** Treat the cluster assignment from K-Means as a **categorical feature**.
* **Purpose:** Capture **groupings or patterns** in the data that are not immediately obvious.
* Can be used in **any supervised learning model**.

---

### 2️⃣ When to use

* Tabular data with **hidden structure or subpopulations**.
* To provide models **high-level grouping information**.
* Especially useful for **large datasets** where patterns may be complex.

---

### 3️⃣ How it works

1. Apply **K-Means clustering** on numeric features (after scaling).
2. Each sample gets a **cluster ID** (integer from 0 to K-1).
3. Use the cluster ID as:

   * **Categorical feature** (one-hot encoded) or
   * **Ordinal feature** directly (for tree-based models).

---

### 4️⃣ Python Example (Scikit-learn)

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder

# K-Means clustering
kmeans = KMeans(n_clusters=5, random_state=42)
cluster_ids_train = kmeans.fit_predict(X_train_scaled)
cluster_ids_test = kmeans.predict(X_test_scaled)

# One-hot encode cluster IDs
encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
X_train_cluster = encoder.fit_transform(cluster_ids_train.reshape(-1, 1))
X_test_cluster = encoder.transform(cluster_ids_test.reshape(-1, 1))

# Concatenate with original features
import numpy as np
X_train_final = np.hstack([X_train_scaled, X_train_cluster])
X_test_final = np.hstack([X_test_scaled, X_test_cluster])
```

---

### 5️⃣ Tips

* Choose **number of clusters (K)** carefully: too small may not capture patterns; too large may overfit.
* Works well in combination with **PCA or feature scaling**.
* Can be combined with other feature engineering techniques.
* For tree-based models, you may not need one-hot encoding; cluster ID as integer may suffice.


---


## Graph-Based Features (if Relationships Exist)

### 1️⃣ What are Graph-Based Features?

* **Definition:** Features derived from the **structure or properties of a graph/network**.
* Nodes represent entities (e.g., houses, users, products).
* Edges represent relationships (e.g., similarity, transactions, connectivity).
* Captures **relational information** that is not available in tabular data.

---

### 2️⃣ When to use

* When your data has **relationships between entities** (social networks, e-commerce interactions, spatial relationships).
* To enhance predictive models with **network information**.
* Useful in **recommendation systems, fraud detection, or linked datasets**.

---

### 3️⃣ Types of Graph Features

1. **Node-level features:**

   * Degree, in-degree, out-degree
   * Centrality measures (betweenness, closeness, eigenvector)
   * Clustering coefficient
2. **Edge-level features:**

   * Weight of connection, type of connection
3. **Graph embeddings:**

   * Learned low-dimensional representation of nodes (e.g., Node2Vec, GraphSAGE)

---

### 4️⃣ Python Example (NetworkX)

```python
import networkx as nx
import pandas as pd

# Example: create graph
G = nx.Graph()
G.add_edges_from([(1,2), (2,3), (3,4), (4,1), (2,4)])

# Node-level features
degree = dict(G.degree())
betweenness = nx.betweenness_centrality(G)

# Convert to DataFrame
node_features = pd.DataFrame({
    'node': list(degree.keys()),
    'degree': list(degree.values()),
    'betweenness': list(betweenness.values())
})

print(node_features)
```

* `node_features` can be **merged with original tabular data** if node IDs align.

---

### 5️⃣ Tips

* Graph features are **powerful for relational data** but require proper alignment with tabular data.
* Consider **graph embeddings** for complex graphs.
* Can be combined with **other engineered features** for richer predictive models.
* Tools: `NetworkX`, `igraph`, `PyTorch Geometric`, `DGL`.
