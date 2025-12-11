# Encoding

---

## ⚙️ When to Use
- For categorical variables before feeding into ML models.

---

## 🧠 Common Methods

### 1. One-Hot Encoding
```python
from sklearn.preprocessing import OneHotEncoder
enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_encoded = enc.fit_transform(X)
```

### 2. Dummy Variable Encoding
Like One-Hot, but uses C − 1 features for C categories:
→ Prevents singular matrix issues in linear models
✔️ Full Rank Parameterization
✔️ Recommended when using intercept in regression

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(drop='first', sparse_output=False)
X_encoded = encoder.fit_transform(X)

```

### 2. Ordinal Encoding

```python
from sklearn.preprocessing import OrdinalEncoder
enc = OrdinalEncoder()
X_encoded = enc.fit_transform(X)
```



# Encoding Categorical Data

---

## Nominal and Ordinal Variables

Sometimes, **numeric variables → categories** using bins.  
Example: variable from 1–10 → 5 ordered labels:

- 1–2 → low
- 3–4 → medium-low
- 5–6 → medium
- 7–8 → medium-high
- 9–10 → high

This is called **Discretization**  
(Converts continuous → ordinal categories)

---

## Categorical Encoding Methods

---

### Ordinal Encoding

Each unique category is mapped to an **integer**:

| Color | Encoded |
|-------|---------|
| Red | 0 |
| Green | 1 |
| Blue | 2 |

✔️ Best for: **Ordinal** categories (small < medium < large)  
⚠️ Risk: Imposes order where none exists for **nominal** data

👉 Scikit-learn:
```python
from sklearn.preprocessing import OrdinalEncoder

encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(X)
```



## Leave-One-Out Encoding (LOO Encoding)

Leave-One-Out Encoding is a **target encoding** technique for categorical features, commonly used in supervised learning.  
It replaces each category with the **mean of the target variable**, but **excluding the current row** when calculating it — preventing target leakage.

---

### 🔍 Why Use LOO Encoding?

- Works well when the category has **many unique values**
- Avoids bias from categories with **few samples**
- Better than One-Hot when data is **high-dimensional and sparse**
- Helps **reduce overfitting** compared to normal target encoding

---

### 🧠 How It Works

For each row *i* with category *xᵢ*:

\[
Encoded(xᵢ) = \frac{\sum_{j \neq i}(y_j \cdot \mathbb{1}(x_j = x_i))}{\sum_{j \neq i}\mathbb{1}(x_j = x_i)}
\]

Where:
- \(y_j\) = target for other rows with same category
- Excludes the current row → **leave-one-out**

---

### ⚠️ Regularization

A smoothing term is often added to reduce noise for rare categories:

\[
Encoded = \frac{n \cdot \text{category\_mean} + k \cdot \text{global\_mean}}{n + k}
\]

Where:
- **n** = count of category occurrences
- **k** = regularization strength

---

### 🧪 Scikit-Learn Compatible Code

Using *category_encoders* library:

```python
from category_encoders.leave_one_out import LeaveOneOutEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

encoder = LeaveOneOutEncoder()
X_train_enc = encoder.fit_transform(X_train, y_train)
X_test_enc = encoder.transform(X_test)

model = LogisticRegression()
model.fit(X_train_enc, y_train)
```


### Hash-Based Encoding  
Hash-based encoding (also called **feature hashing** or the **hashing trick**) is a scalable method used to convert high-cardinality categorical features into a numerical format. Instead of creating a separate new column for each category, feature hashing maps categories into a fixed number of dimensions using a hash function.

**Advantages:**
- **Memory-efficient**: Prevents the number of encoded features from exploding when dealing with thousands of categories.
- **Fast and supports unseen categories**: New categories are automatically hashed into one of the existing dimensions.

**Limitations:**
- **Hash collisions**: Different categories may map to the same feature index, mixing information and introducing noise.

This method is widely used in text analytics, large-scale recommendation systems, and real-time ML pipelines due to its efficiency and ability to handle streaming and extremely sparse data.



# What if my dataset contains a mix of types:
```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

preprocess = ColumnTransformer(
    transformers=[
        ('cat_nom', OneHotEncoder(drop='first'), nominal_cols),
        ('cat_ord', OrdinalEncoder(), ordinal_cols)
    ],
    remainder='passthrough'
)

model = Pipeline(steps=[
    ('prep', preprocess),
    ('clf', LogisticRegression())
])
```



# Categorical Feature Engineering - Lumping

**Lumping** is the process of combining infrequent categories of a categorical variable into a single category, often called "Other" or "Misc". This is useful when some categories appear very rarely in the dataset, which can cause instability in models, especially those that rely on one-hot encoding.

## Why use lumping?

- Reduce sparsity in categorical features.
- Prevent overfitting due to rare categories.
- Simplify models and improve interpretability.
- Stabilize encoding techniques like one-hot or target encoding.

## How to implement lumping

1. Identify categories with low frequency.
2. Replace them with a new category, e.g., "Other".
3. Apply further encoding (e.g., one-hot, leave-one-out, or hash-based).

### Example in Python

```python
import pandas as pd

# Sample categorical data
df = pd.DataFrame({'Category': ['A', 'B', 'C', 'D', 'A', 'B', 'E']})

# Determine frequency threshold
threshold = 2

# Lump infrequent categories into 'Other'
counts = df['Category'].value_counts()
df['Category_lumped'] = df['Category'].apply(lambda x: x if counts[x] >= threshold else 'Other')

print(df)
```











# Target Encoding — Competition Essentials

## 1️⃣ What is Target Encoding?
- A **categorical feature encoding** technique.  
- Replaces each category with the **average value of the target** for that category.  
- Also called **mean encoding**.

---

## 2️⃣ Use Case
- Categorical features with **high cardinality**.  
- Useful when **one-hot encoding is inefficient** or creates too many features.  
- Works well for **tree-based models** and linear models if regularized.

---

## 3️⃣ Strengths
- Handles **high-cardinality categorical variables** efficiently.  
- Captures **relationship between category and target** directly.  
- Can improve **model performance** for both linear and tree-based models.  
- Simple and fast to implement with **cross-validation**.

---

## 4️⃣ Weaknesses
- **Prone to target leakage** if applied incorrectly.  
  - Must use **out-of-fold encoding** during training.  
- Sensitive to **small category sizes** → can overfit.  
- Requires **smoothing or regularization** to stabilize rare categories.

---

## 5️⃣ Metrics / Impact
- Improves model metrics (**R², MSE, RMSE, MAE**) if categorical features are predictive.  
- Effectiveness depends on **target correlation with the category**.

---

## 6️⃣ Competition Strategy
- Use as:
  - ✔ Encoding high-cardinality categorical features  
  - ✔ Boosting tree performance (LightGBM, CatBoost, XGBoost)  
  - ✔ Linear models if regularized properly  

- Avoid:
  - ❌ Simple mean encoding without **CV-based regularization**  
  - ❌ Very small datasets with many rare categories

---

### TL;DR
- **Target Encoding = replace categories with target average.**  
- Great for **high-cardinality features** and boosting model performance.  
- Must **prevent leakage** with proper cross-validation or smoothing.


```python
import pandas as pd
from sklearn.model_selection import KFold
import numpy as np

def target_encode_cv(train_df, test_df, feature, target, n_splits=5):
    """CV-safe target encoding"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Create empty arrays to store encoded values
    train_encoded = pd.Series(index=train_df.index, dtype=float)
    test_encoded = pd.Series(index=test_df.index, dtype=float)
    
    for train_idx, val_idx in kf.split(train_df):
        X_tr, X_val = train_df.iloc[train_idx], train_df.iloc[val_idx]
        mean_map = X_tr.groupby(feature)[target].mean()
        
        # Encode validation fold
        train_encoded.iloc[val_idx] = X_val[feature].map(mean_map)
    
    # Fill missing values (categories not seen in train folds) with global mean
    global_mean = train_df[target].mean()
    train_encoded.fillna(global_mean, inplace=True)
    
    # Encode test set
    mean_map_full = train_df.groupby(feature)[target].mean()
    test_encoded = test_df[feature].map(mean_map_full).fillna(global_mean)
    
    return train_encoded, test_encoded


# Assuming X_train_cat contains all categorical features
nominal_features = [col for col in categorical_features if col not in ordinal_features]
unique_counts = X_train_cat[nominal_features].nunique()


high_card_threshold = 10  # you can adjust this
high_card_features = unique_counts[unique_counts > high_card_threshold].index.tolist()
print("High-cardinality features:", high_card_features)

low_card_features = unique_counts[unique_counts <= high_card_threshold].index.tolist()
print("Low-cardinality features (one-hot):", low_card_features)



# Assuming your target variable is 'SalePrice'
target_col = 'SalePrice'
train_full = X_train.copy()
train_full[target_col] = y_train 

for feature in high_card_features:
    train_encoded, test_encoded = target_encode_cv(
        train_df=train_full,
        test_df=X_test_cat,
        feature=feature,
        target=target_col,
        n_splits=5
    )
    
    # Add encoded features to your datasets
    X_train_cat[f'{feature}_te'] = train_encoded
    X_test_cat[f'{feature}_te'] = test_encoded

X_train_cat.drop(columns=high_card_features, inplace=True)
X_test_cat.drop(columns=high_card_features, inplace=True)

```
**When Target Encoding Makes Sense**
1. Features with many unique categories (e.g., >10 or 15)
2. One-hot encoding would create too many columns → sparsity and curse of dimensionality.
3. If the mean of the target differs significantly between categories, target encoding can capture this information.
4. Target encoding is for categorical features with no natural order.
5. Ordinal features should use ordinal encoding instead.
6. Rare categories with very few samples can create noisy encodings. You can apply smoothing to reduce this effect.

**step 1: Step 1: Check cardinality**
```python
unique_counts = X_train_cat[nominal_features].nunique()
high_card_threshold = 10
high_card_features = unique_counts[unique_counts > high_card_threshold].index.tolist()
print("High-cardinality features:", high_card_features)
```
**Step 2: Check predictive power**
For each high-cardinality feature, you can check how the mean target varies per category:
```python
for feature in high_card_features:
    print(f"\nFeature: {feature}")
    print(train_full.groupby(feature)['SalePrice'].mean().sort_values(ascending=False))
```
If there’s large variation in means across categories → target encoding can help.

If the means are almost the same → target encoding won’t add much.
**Step 3: Low-cardinality or weak features**
- Features with few unique values → just one-hot encode.
- Features with little variation in target across categories → one-hot or leave as-is.


## What is Bayesian Target Encoding?
- Standard target encoding replaces a category with the mean target for that category.
- Problem: Rare categories (few samples) get very noisy estimates.
- Bayesian target encoding smooths the estimate toward the global mean, giving more weight to the global mean for rare categories.



**Use Case**
- High-cardinality categorical features.  
- Categories with **few samples** (rare categories).  
- Prevents **overfitting/target leakage** in small categories.  
- Works well for **tree-based models** (LightGBM, CatBoost, XGBoost) and regularized linear models.

**Strengths**
- Reduces **overfitting** compared to simple target encoding.  
- Stabilizes encoding for **rare categories**.  
- Maintains **predictive power** of target encoding.  
- Easy to implement in **cross-validation pipelines**.
- - Effectiveness depends on **hyperparameter k** (smoothing strength).

**Competition Strategy**
  - ✔ Encoding high-cardinality categories **robustly**  
  - ✔ Avoid overfitting in **rare categories**  
  - ✔ Compatible with **stacking pipelines**  
- Avoid:
  - ❌ Using without **out-of-fold / CV implementation**  
  - ❌ Extremely small datasets where smoothing may dominate

```python
import pandas as pd
from sklearn.model_selection import KFold
import numpy as np

def bayesian_target_encode_cv(train_df, test_df, feature, target, alpha=10, n_splits=5):
    """
    CV-safe Bayesian Target Encoding
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    train_encoded = pd.Series(index=train_df.index, dtype=float)
    test_encoded = pd.Series(index=test_df.index, dtype=float)
    
    global_mean = train_df[target].mean()
    
    for train_idx, val_idx in kf.split(train_df):
        X_tr, X_val = train_df.iloc[train_idx], train_df.iloc[val_idx]
        
        # Compute category stats
        stats = X_tr.groupby(feature)[target].agg(['mean', 'count'])
        # Bayesian smoothing
        stats['smoothed'] = (stats['mean'] * stats['count'] + global_mean * alpha) / (stats['count'] + alpha)
        
        # Encode validation fold
        train_encoded.iloc[val_idx] = X_val[feature].map(stats['smoothed'])
    
    # Fill any missing with global mean
    train_encoded.fillna(global_mean, inplace=True)
    
    # Encode test set using full train stats
    stats_full = train_df.groupby(feature)[target].agg(['mean','count'])
    stats_full['smoothed'] = (stats_full['mean'] * stats_full['count'] + global_mean * alpha) / (stats_full['count'] + alpha)
    test_encoded = test_df[feature].map(stats_full['smoothed']).fillna(global_mean)
    
    return train_encoded, test_encoded

target_col = 'SalePrice'

for feature in high_card_features:
    train_encoded, test_encoded = bayesian_target_encode_cv(
        train_df=train_full,   # includes target
        test_df=X_test_out,
        feature=feature,
        target=target_col,
        alpha=10,  # smoothing strength
        n_splits=5
    )
    
    X_train_out[f'{feature}_te'] = train_encoded
    X_test_out[f'{feature}_te'] = test_encoded

# Drop original high-cardinality columns
X_train_out.drop(columns=high_card_features, inplace=True)
X_test_out.drop(columns=high_card_features, inplace=True)

```
**Notes**
- alpha controls the smoothing: higher = more conservative, shrinks rare categories more.
- Always combine with CV-safe (out-of-fold) strategy to prevent leakage.
- Works very well in high-cardinality features with rare categories, often better than standard target encoding.



## M-Estimate Target Encoding

## 1️⃣ What is M-Estimate Target Encoding?
- A **variant of target encoding** that uses **smoothing to prevent overfitting**, based on the M-estimate formula:  
  \[
  EncodedValue = \frac{n_i \cdot \text{category_mean} + m \cdot \text{global_mean}}{n_i + m}
  \]  
  - \(n_i\) = number of samples in the category  
  - \(m\) = smoothing parameter (controls weight of global mean)  

- Similar to Bayesian Target Encoding, but derived from **classical statistics M-estimates**.

---

## 2️⃣ Use Case
- High-cardinality categorical features.  
- Categories with **few samples** (rare categories).  
- Prevents **overfitting in small categories**.  
- Works well for **tree-based models** and regularized linear models.

---

## 3️⃣ Strengths
- Reduces **overfitting** compared to simple mean encoding.  
- Smooths rare categories toward the **global mean**.  
- Easy to implement with **cross-validation**.  
- Maintains predictive power of categories while **stabilizing rare values**.

---

## 4️⃣ Weaknesses
- Needs careful **choice of smoothing parameter \(m\)**.  
- Must be implemented **out-of-fold** to avoid target leakage.  
- Effectiveness is limited if categories are extremely small or noisy.

---

## 5️⃣ Metrics / Impact
- Improves **R², MSE, RMSE, MAE** when categorical features are predictive.  
- Particularly useful in **imbalanced or high-cardinality categorical features**.

---

## 6️⃣ Competition Strategy
- Use as:
  - ✔ Encoding high-cardinality categories **robustly**  
  - ✔ Prevent overfitting in **rare categories**  
  - ✔ Compatible with **stacked or ensemble pipelines**  

- Avoid:
  - ❌ Simple implementation without **out-of-fold CV**  
  - ❌ Extremely small datasets where smoothing dominates  

---

### TL;DR
- **M-Estimate Target Encoding = smoothed target mean using M-estimate formula.**  
- Stabilizes rare categories and prevents overfitting.  
- Essential for high-cardinality features in competitions with **robust performance**.


```python
import pandas as pd
from sklearn.model_selection import KFold
import numpy as np

def m_estimate_target_encode_cv(train_df, test_df, feature, target, m=10, n_splits=5):
    """
    CV-safe M-estimate Target Encoding
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    train_encoded = pd.Series(index=train_df.index, dtype=float)
    test_encoded = pd.Series(index=test_df.index, dtype=float)
    
    global_mean = train_df[target].mean()
    
    for train_idx, val_idx in kf.split(train_df):
        X_tr, X_val = train_df.iloc[train_idx], train_df.iloc[val_idx]
        
        # Compute category stats
        stats = X_tr.groupby(feature)[target].agg(['mean','count'])
        # M-estimate smoothing
        stats['smoothed'] = (stats['count'] * stats['mean'] + m * global_mean) / (stats['count'] + m)
        
        # Encode validation fold
        train_encoded.iloc[val_idx] = X_val[feature].map(stats['smoothed'])
    
    # Fill missing values with global mean
    train_encoded.fillna(global_mean, inplace=True)
    
    # Encode test set using full train stats
    stats_full = train_df.groupby(feature)[target].agg(['mean','count'])
    stats_full['smoothed'] = (stats_full['count'] * stats_full['mean'] + m * global_mean) / (stats_full['count'] + m)
    test_encoded = test_df[feature].map(stats_full['smoothed']).fillna(global_mean)
    
    return train_encoded, test_encoded


target_col = 'SalePrice'

for feature in high_card_features:
    train_encoded, test_encoded = m_estimate_target_encode_cv(
        train_df=train_full,   # includes target
        test_df=X_test_out,
        feature=feature,
        target=target_col,
        m=10,  # smoothing parameter
        n_splits=5
    )
    
    X_train_out[f'{feature}_te'] = train_encoded
    X_test_out[f'{feature}_te'] = test_encoded

# Drop original high-cardinality features
X_train_out.drop(columns=high_card_features, inplace=True)
X_test_out.drop(columns=high_card_features, inplace=True)

```

M-estimate works well in high-cardinality features with rare categories, often slightly more interpretable than Bayesian smoothing.



## James-Stein Target Encoding — Competition Essentials

## 1️⃣ What is James-Stein Encoding?
- A **regularized variant of target encoding** for categorical features.  
- Uses **James-Stein shrinkage** to pull category means toward the **global mean** based on category size:  
  \[
  EncodedValue = \bar{y} + \frac{(n_i - 2) \cdot (\text{category_mean} - \bar{y})}{n_i + \text{shrinkage}}
  \]  
  - \(n_i\) = number of samples in the category  
  - \(\bar{y}\) = global target mean  
- Shrinks small categories more aggressively than large categories to **reduce overfitting**.

---

## 2️⃣ Use Case
- High-cardinality categorical features.  
- Categories with **few samples**.  
- Particularly useful in **small to medium datasets** to stabilize encoding.  
- Works with both **tree-based models** and **linear/Bayesian models**.

---

## 3️⃣ Strengths
- Reduces **overfitting for rare categories** more effectively than simple mean encoding.  
- Preserves predictive power for **large categories**.  
- Smooths category means toward the **global mean** intelligently.  
- Compatible with **cross-validation pipelines**.

---

## 4️⃣ Weaknesses
- Slightly more complex than Bayesian or M-Estimate encoding.  
- Requires **careful CV or out-of-fold implementation** to avoid leakage.  
- Hyperparameters (shrinkage factor) need tuning.  

---

## 5️⃣ Metrics / Impact
- Improves regression metrics (**R², MSE, RMSE, MAE**) for high-cardinality categorical features.  
- Stabilizes rare categories and prevents noisy predictions.

---

## 6️⃣ Competition Strategy
- Use as:
  - ✔ Robust target encoding for **high-cardinality categories**  
  - ✔ Prevent overfitting in **small categories**  
  - ✔ As part of **ensemble or stacking pipelines**  

- Avoid:
  - ❌ Using without **out-of-fold CV**  
  - ❌ Tiny datasets where shrinkage dominates

---

### TL;DR
- **James-Stein Target Encoding = shrinkage-based target mean encoding.**  
- Excellent for **high-cardinality features** in competitions.  
- Reduces overfitting while retaining predictive power.

```python
import pandas as pd
from sklearn.model_selection import KFold
import numpy as np

def james_stein_target_encode_cv(train_df, test_df, feature, target, shrinkage=10, n_splits=5):
    """
    CV-safe James-Stein Target Encoding
    shrinkage: higher values → more shrinkage toward global mean
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    train_encoded = pd.Series(index=train_df.index, dtype=float)
    test_encoded = pd.Series(index=test_df.index, dtype=float)
    
    global_mean = train_df[target].mean()
    
    for train_idx, val_idx in kf.split(train_df):
        X_tr, X_val = train_df.iloc[train_idx], train_df.iloc[val_idx]
        
        stats = X_tr.groupby(feature)[target].agg(['mean','count'])
        stats['js'] = (stats['count'] * stats['mean'] + shrinkage * global_mean) / (stats['count'] + shrinkage)
        
        # Encode validation fold
        train_encoded.iloc[val_idx] = X_val[feature].map(stats['js'])
    
    train_encoded.fillna(global_mean, inplace=True)
    
    # Encode test set using full train stats
    stats_full = train_df.groupby(feature)[target].agg(['mean','count'])
    stats_full['js'] = (stats_full['count'] * stats_full['mean'] + shrinkage * global_mean) / (stats_full['count'] + shrinkage)
    test_encoded = test_df[feature].map(stats_full['js']).fillna(global_mean)
    
    return train_encoded, test_encoded
```
Usage
```python
target_col = 'SalePrice'

for feature in high_card_features:
    train_encoded, test_encoded = james_stein_target_encode_cv(
        train_df=train_full,  # includes target
        test_df=X_test_out,
        feature=feature,
        target=target_col,
        shrinkage=10,
        n_splits=5
    )
    
    X_train_out[f'{feature}_te'] = train_encoded
    X_test_out[f'{feature}_te'] = test_encoded

# Drop original high-cardinality columns
X_train_out.drop(columns=high_card_features, inplace=True)
X_test_out.drop(columns=high_card_features, inplace=True)
```
Notes

shrinkage controls how much we pull rare categories toward the global mean.

Very similar in effect to M-estimate or Bayesian smoothing, but James-Stein comes from statistical theory minimizing MSE.

Always use CV-safe implementation to avoid target leakage.

Works especially well when category counts vary a lot (common in Ames dataset).



# Smoothing Likelihood Encoding — Competition Essentials

## 1️⃣ What is Smoothing Likelihood Encoding?
- A **categorical encoding technique** based on **likelihood ratios** of the target given the category.  
- Adds **smoothing** to prevent overfitting for rare categories:  
  \[
  EncodedValue = \frac{n_i \cdot \text{category_likelihood} + k \cdot \text{prior}}{n_i + k}
  \]  
  - \(n_i\) = number of samples in the category  
  - \(k\) = smoothing parameter  
  - \(\text{prior}\) = global likelihood or mean  

- Combines **target probability information** with **regularization**.

---

## 2️⃣ Use Case
- High-cardinality categorical features.  
- Rare categories or **imbalanced targets**.  
- Works for **binary, count, or categorical targets**.  
- Effective in **tree-based models** or **stacking pipelines**.

---

## 3️⃣ Strengths
- Reduces overfitting for **rare categories**.  
- Retains **predictive power** of category-target relationship.  
- Can be applied to **classification or regression** tasks.  
- Smooths estimates toward **global prior**, making it robust.

---

## 4️⃣ Weaknesses
- Requires **careful out-of-fold implementation** to prevent leakage.  
- Slightly more complex than simple target encoding.  
- Hyperparameter \(k\) (smoothing factor) needs tuning.  

---

## 5️⃣ Metrics / Impact
- Improves **R², MSE, RMSE, MAE** for regression tasks with categorical features.  
- Helps reduce noise from **rare categories**.

---

## 6️⃣ Competition Strategy
- Use as:
  - ✔ Robust target encoding for **high-cardinality or rare categories**  
  - ✔ Improving tree-based models (LightGBM, CatBoost, XGBoost)  
  - ✔ Part of **stacking or ensemble pipelines**  

- Avoid:
  - ❌ Using without **CV/out-of-fold encoding**  
  - ❌ Tiny datasets where smoothing dominates

---

### TL;DR
- **Smoothing Likelihood Encoding = smoothed likelihood-based target encoding.**  
- Excellent for **rare categories and high-cardinality features**.  
- Essential for **robust competition pipelines** while preventing overfitting.


```python
import pandas as pd
from sklearn.model_selection import KFold

def smoothing_likelihood_target_encode_cv(train_df, test_df, feature, target, alpha=10, n_splits=5):
    """
    CV-safe smoothing likelihood target encoding (regression version)
    alpha: smoothing parameter
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    train_encoded = pd.Series(index=train_df.index, dtype=float)
    test_encoded = pd.Series(index=test_df.index, dtype=float)
    
    global_mean = train_df[target].mean()
    
    for train_idx, val_idx in kf.split(train_df):
        X_tr, X_val = train_df.iloc[train_idx], train_df.iloc[val_idx]
        
        stats = X_tr.groupby(feature)[target].agg(['mean','count'])
        stats['smoothed'] = (stats['mean'] * stats['count'] + alpha * global_mean) / (stats['count'] + alpha)
        
        train_encoded.iloc[val_idx] = X_val[feature].map(stats['smoothed'])
    
    train_encoded.fillna(global_mean, inplace=True)
    
    stats_full = train_df.groupby(feature)[target].agg(['mean','count'])
    stats_full['smoothed'] = (stats_full['mean'] * stats_full['count'] + alpha * global_mean) / (stats_full['count'] + alpha)
    test_encoded = test_df[feature].map(stats_full['smoothed']).fillna(global_mean)
    
    return train_encoded, test_encoded

```

usage

```python
target_col = 'SalePrice'

for feature in high_card_features:
    train_encoded, test_encoded = smoothing_likelihood_target_encode_cv(
        train_df=train_full,
        test_df=X_test_out,
        feature=feature,
        target=target_col,
        alpha=10,
        n_splits=5
    )
    
    X_train_out[f'{feature}_te'] = train_encoded
    X_test_out[f'{feature}_te'] = test_encoded

# Drop original high-cardinality columns
X_train_out.drop(columns=high_card_features, inplace=True)
X_test_out.drop(columns=high_card_features, inplace=True)
```