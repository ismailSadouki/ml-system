# Low Variance / Low Cardinality Features

## 🧩 Concept
They can safely be removed or handled differently to simplify the model and reduce noise.

---

## ⚙️ When to Use
- Before model training, especially for high-dimensional data.
- When categorical features have only one category or numeric features have nearly constant values.
- Common after one-hot encoding (many 0-only columns).

---

## 🧠 Methods

### 1. Manual Inspection
Check unique counts or value frequencies:
```python
X.nunique()
```

### 2. Use Variance Threshold (scikit-learn)
```python

from sklearn.feature_selection import VarianceThreshold
import pandas as pd

# Create VarianceThreshold object
threshold = 0.1  # set your threshold
var_thresh = VarianceThreshold(threshold=threshold)

# Fit on training data
var_thresh.fit(X_train)

# Boolean mask of features to keep
mask = var_thresh.get_support()

# Features to keep and to delete
kept_features = X_train.columns[mask]
deleted_features = X_train.columns[~mask]

print("Kept features:", kept_features.tolist())
print("Deleted features:", deleted_features.tolist())

# Transform data and keep as DataFrame
X_train = pd.DataFrame(var_thresh.transform(X_train), columns=kept_features, index=X_train.index)
X_test  = pd.DataFrame(var_thresh.transform(X_test),  columns=kept_features, index=X_test.index)




```

### 3. Define a Custom Rule
```python 
for col in X.columns:
    ratio = X[col].value_counts(normalize=True).max()
    if ratio > 0.95: # Detects features where one value dominates (>95% of the time).
        print(col, "→ low variance")
```

#### 💡 Tips

For categorical columns: check the number of unique categories (nunique()) — e.g., if nunique == 1, drop it.

For numeric columns: check variance or use VarianceThreshold.

Always fit this step on training data only.

Be careful with binary features (0/1) — sometimes even low variance can be useful!