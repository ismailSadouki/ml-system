# Scaling Methods

---

## ⚙️ When to Use
Scaling ensures that all features contribute equally to model training.




**Note**:
- Do not scale categorical variables (e.g., encoded with one-hot) → they are already 0/1.


** Should I Normalize or Standardize?**
If the distribution of the quantity is normal, then it should be standardized, otherwise, the data should be normalized.

**Magnitude of values**

Very large values (e.g., 10s, 100s, 1000s) → scaling usually helps.

Very small values (e.g., 0.01, 0.0001) → also benefits from scaling.

If already in a small range (0–1) and variance is ~1 → may not need scaling.


**When in doubt**

Normalize the input sequence.

Try all three options: raw, normalized, standardized → compare model performance.


**Should I Standardize then Normalize?**
Yes — in some cases, it makes sense to first standardize and then normalize.

**Why You Might Do This**

- Standardization first

Centers the data at zero mean and unit variance.

Useful when features have very different scales or distributions.

- Normalization after

Scales features to a fixed range (e.g., [0,1]).

- Useful for algorithms that are sensitive to distances or magnitude, like:

KNN

K-Means

SVM with RBF kernel

Any method using Euclidean or Manhattan distances

This is particularly helpful when your dataset has a mixture of standardized and normalized features, and you want all features in the same range for distance calculations.

---

## 🧠 Common Methods

### 1. StandardScaler
Centers data to mean 0 and std 1.
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
````

### 2. MinMaxScaler

Scales data to range [0, 1].

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
```

### 3. RobustScaler

Standardization can become **skewed by outliers** if a variable has extreme values.  
To fix this, we can standardize using:
- **Median** instead of mean
- **Interquartile Range (IQR)** instead of standard deviation

It helps prevent:
- Large values dominating linear models (LR, NN, SVM…)
- Distance distortion in models like KNN

```python
from sklearn.preprocessing import RobustScaler

scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)
```


The default IQR is based on the middle 50% of values (25–75 percentiles).

You can adjust the outlier threshold:

More aggressive → more detected outliers

```python
RobustScaler(quantile_range=(10, 90))
#More strict → fewer outliers detected
RobustScaler(quantile_range=(35, 65))
```

| If features contain…             | Use            |
| -------------------------------- | -------------- |
| Heavy outliers                   | RobustScaler   |
| Gaussian-like data               | StandardScaler |
| Small fixed bounded range needed | MinMaxScaler   |








# Group-wise Standardization — Competition Essentials

## 1️⃣ What is Group-wise Standardization?
- A **feature preprocessing technique** where numerical features are **standardized (z-scored) within groups** rather than globally.  

- Preserves **relative differences within groups** while normalizing scale.

---

## 2️⃣ Use Case
- Categorical feature defines **natural groups** (e.g., regions, departments, categories).  
- Feature distributions **differ across groups**, and global standardization may distort relationships.  
- Works well for **linear, Bayesian, or neural models**.

---

## 3️⃣ Strengths
- Corrects **group-specific distribution shifts**.  
- Improves performance of **scale-sensitive models** (LinearRegression, Ridge, BayesianRidge, ARD, MLP).  
- Simple and fast to implement in **pipelines**.  

---

## 4️⃣ Weaknesses
- Not necessary for **tree-based models** (LightGBM, CatBoost).  
- Requires careful **group definition**; wrong grouping may harm performance.  
- Slightly more complex than global scaling in pipelines.

---

## 5️⃣ Metrics / Impact
- Indirectly improves metrics: **R², MSE, RMSE, MAE** for scale-sensitive models.  
- Reduces **bias from group-level distribution shifts**.

---

## 6️⃣ Competition Strategy
- Use as:
  - ✔ Preprocessing for **linear, Bayesian, or neural models**  
  - ✔ When features have **group-specific distributions**  
  - ✔ To reduce bias in grouped data  

- Avoid:
  - ❌ Tree-based models (minimal effect)  
  - ❌ Large datasets with too many small groups (unstable estimates)

---

### TL;DR
- **Group-wise Standardization = standard scaling within categorical groups.**  
- Useful for **scale-sensitive models** with group-specific distributions.  
- Rarely affects tree models; mainly improves **linear/Bayesian/MLP pipelines**.

```python
# Example: standardize LotArea within Neighborhood
X_train_yj['LotArea_std_by_Neighborhood'] = (
    X_train_yj.groupby('Neighborhood')['LotArea']
    .transform(lambda x: (x - x.mean()) / x.std())
)

X_test_yj['LotArea_std_by_Neighborhood'] = (
    X_test_yj.groupby('Neighborhood')['LotArea']
    .transform(lambda x: (x - x.mean()) / x.std())
)

```

CV-safe practice:

If doing cross-validation, compute group-wise stats only on training folds to prevent leakage.

```python
from sklearn.model_selection import KFold

def groupwise_standardize_cv(train_df, test_df, feature, group, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    train_scaled = pd.Series(index=train_df.index, dtype=float)
    
    for train_idx, val_idx in kf.split(train_df):
        X_tr, X_val = train_df.iloc[train_idx], train_df.iloc[val_idx]
        means = X_tr.groupby(group)[feature].mean()
        stds = X_tr.groupby(group)[feature].std()
        train_scaled.iloc[val_idx] = X_val[group].map(means)  # mean
        train_scaled.iloc[val_idx] = (X_val[feature] - X_val[group].map(means)) / X_val[group].map(stds)
    
    # For test set
    means_full = train_df.groupby(group)[feature].mean()
    stds_full = train_df.groupby(group)[feature].std()
    test_scaled = (test_df[feature] - test_df[group].map(means_full)) / test_df[group].map(stds_full)
    
    return train_scaled, test_scaled
```



# Rank-Based Scaling — Competition Essentials

## 1️⃣ What is Rank-Based Scaling?
- A **nonlinear transformation** that replaces numerical values with their **rank** within the feature.  
- Often followed by a normalization step:
  \[
  X' = \frac{\text{rank}(X)}{N}
  \]
- Variants:
  - **Simple rank scaling**
  - **Percentile scaling**
  - **Quantile (rank) transformation → nearly uniform distribution**
  - **RankGauss / GaussRank → converts ranks to a normal distribution**

---

## 2️⃣ Use Case
- Data with **heavy tails**, **extreme outliers**, or **monotonic but nonlinear relationships**.  
- Features with **huge skew** or inconsistent distributions.  
- When you want to preserve **order**, not actual values.

---

## 3️⃣ Strengths
- Removes effects of **outliers** completely.  
- Produces stable, well-behaved numerical features.  
- Works extremely well for:
  - ✔ Linear models  
  - ✔ Neural networks  
  - ✔ Kernel models  
- Can drastically improve performance when raw data is messy or skewed.  
- Makes all features **comparable on the same scale**.

---

## 4️⃣ Weaknesses
- Destroys absolute magnitude information (only preserves order).  
- Not always helpful for **tree-based models** (trees already handle monotonicity & scale).  
- Slightly slower on very large datasets.

---

## 5️⃣ Metrics / Impact
- Helps improve metrics such as **R², RMSE, MAE** by stabilizing the distribution.  
- Especially useful in:
  - Kaggle competitions  
  - Tabular data with outliers  
  - Finance / insurance datasets (heavy-tailed features)

---

## 6️⃣ Competition Strategy
Use when:
- ✔ Features are highly skewed  
- ✔ Outliers dominate numeric distributions  
- ✔ You're using linear/MLP/kernel models  

Avoid when:
- ❌ Using tree-based models (useful but usually low impact)  
- ❌ Original value magnitudes are important

---

### TL;DR
- **Rank-Based Scaling = convert values to ranks or percentiles to remove outliers & skew.**  
- Very strong for **linear models, MLPs, Bayesian methods, kernels**.  
- Less impactful for **tree models**, but still safe.


**It's very useful when:**

- The feature is very skewed

- The feature has extreme outliers

- The absolute values don't matter, only the ordering matters

- You want something similar to “non-parametric normalization”
- Your transformations (log, Yeo-Johnson) are still not great 
    Sometimes even log/YJ doesn't fix the distribution — rank transformation handles this perfectly.
- You want a “robust” transformation
    You want a “robust” transformation Outliers, Extreme values, Variance differences

**Note**: use it Instead of StandardScaler / RobustScaler / Yeo-Johnson
👉 Apply rank-based scaling after removing or capping extreme outliers.


Which Features to use on
```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

X_train_scaled = X_train_out.copy()
X_test_scaled = X_test_out.copy()

# numeric features (exclude ID if present)
numeric_cols = X_train_scaled.select_dtypes(include=['int64', 'float64']).columns.tolist()
numeric_cols = [col for col in numeric_cols if col.lower() != 'id']

# 1) Detect binary numeric features
binary_numeric = [
    col for col in numeric_cols
    if X_train_scaled[col].nunique() == 2
]

# 2) Detect continuous numeric (not binary)
continuous_numeric = [
    col for col in numeric_cols
    if col not in binary_numeric
]

# 3) Compute skewness for continuous features
skewness = X_train_scaled[continuous_numeric].skew()

# 4) Select features needing Rank-Gauss
# Thresholds used by Kaggle grandmasters: abs(skew) > 0.5
rankgauss_features = skewness[skewness.abs() > 0.5].index.tolist()

print("Binary numeric:", binary_numeric)
print("Continuous numeric:", continuous_numeric)
print("Skewed continuous → RankGauss needed:", rankgauss_features)
```
apply it
```python
rank_gauss = QuantileTransformer(
    n_quantiles=500,
    output_distribution='normal',
    random_state=42
)



X_train_scaled[rankgauss_features] = rank_gauss.fit_transform(X_train_scaled[rankgauss_features])
X_test_scaled[rankgauss_features]  = rank_gauss.transform(X_test_scaled[rankgauss_features])

```

---

✅ **Tips**

* Apply scaling after splitting the data.
* Store scaler (e.g., with `joblib`) for inference.

````

#### 🧠 `ml-toolkit/data_transform/scaling.py`

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

def scale_data(X, method="standard"):
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    elif method == "robust":
        scaler = RobustScaler()
    else:
        raise ValueError("Unsupported scaling method")

    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler
````




❗ You must reverse the scaling before evaluating metrics (MAE, RMSE, etc.)

# Automatic Target Scaling (BEST PRACTICE)

Use TransformedTargetRegressor → automates scaling & inversion.

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import MinMaxScaler

wrapped_model = TransformedTargetRegressor(
    regressor=model,
    transformer=MinMaxScaler()
)

wrapped_model.fit(train_X, train_y)
yhat = wrapped_model.predict(test_X)
```
✔ Supports cross-validation
✔ No manual inverse-transform step
✔ Cleaner workflow


### HuberRegressor (Robust Linear Regression)
The HuberRegressor is a linear regression model that is robust to outliers.

**Why it's useful**
- OLS amplifies outliers → large squared errors
- Huber loss:
  - Small errors → squared loss
  - Large errors → absolute loss (downweighted)

🔹 When to Use
| Situation                   |         Use HuberRegressor?        |
| --------------------------- | :--------------------------------: |
| Linear relationship         |                  ✅                 |
| A few outliers              |           ✅ Best use case          |
| Want model interpretability |                  ✅                 |
| High nonlinearity           | ❌ better use trees / kernel models |

```python
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error

# define model
model = HuberRegressor()

# wrap for target scaling
model = TransformedTargetRegressor(
    regressor=model,
    transformer=MinMaxScaler()
)

model.fit(train_X, train_y)
yhat = model.predict(test_X)

print('MAE:', mean_absolute_error(test_y, yhat))
```
