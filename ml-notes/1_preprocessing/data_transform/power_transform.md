
# Power Transform
---
<mark>Requires more research</mark>

---

## ⚙️ When to Use
- To reduce skewness.
- For features with exponential or right-skewed distributions.



**Visualise ur data**

- Multiple Histograms

```python
import matplotlib.pyplot as plt
import seaborn as sns
import math

numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
n_cols = 4  # number of plots per row
n_rows = math.ceil(len(numeric_cols) / n_cols)

plt.figure(figsize=(20, n_rows * 4))

for i, col in enumerate(numeric_cols, 1):
    plt.subplot(n_rows, n_cols, i)
    sns.histplot(X_train[col], kde=True, bins=30)
    plt.title(col)
    plt.tight_layout()

plt.show()
```

-  Boxplots/hist/outliers

```python
import matplotlib.pyplot as plt
import seaborn as sns
import math

numeric_cols = X_train.select_dtypes(include=['int64','float64']).columns
n_features = len(numeric_cols)

# Layout: 4 features per row, each feature takes 2 columns (boxplot + histogram)
features_per_row = 4
n_cols = features_per_row * 2  # 2 subplots per feature
n_rows = math.ceil(n_features / features_per_row)

plt.figure(figsize=(n_cols*2.5, n_rows*3))  # Adjust figure size

for i, col in enumerate(numeric_cols):
    # Compute subplot position
    pos_box = i*2 + 1  # Boxplot
    pos_hist = i*2 + 2 # Histogram
    
    # Boxplot
    plt.subplot(n_rows, n_cols, pos_box)
    sns.boxplot(x=X_train[col], color='skyblue', width=0.5)
    plt.title(f'{col} Box', fontsize=8)
    plt.xticks(fontsize=6)
    
    # Histogram
    plt.subplot(n_rows, n_cols, pos_hist)
    sns.histplot(X_train[col], bins=25, kde=True, color='orange')
    plt.title(f'{col} Hist', fontsize=8)
    plt.xticks(fontsize=6)

plt.tight_layout(pad=1.0)
plt.show()

```

-

---

## 🧠 Common Methods

### Box-Cox (positive data only)
Identify which features can receive Box-Cox
```python
import numpy as np

# numeric features
numeric_cols = X_train.select_dtypes(include=['int64','float64']).columns

boxcox_candidates = []

for col in numeric_cols:
    if (X_train[col] > 0).all():     # all strictly positive
        boxcox_candidates.append(col)

boxcox_candidates


```
choose which features need Box-Cox
```python
# Calculate skewness for candidate columns
skewed_cols = X_train[boxcox_candidates].skew().sort_values(ascending=False)

# Print absolute skewness
print("Absolute skewness:")
print(np.abs(skewed_cols))

# Select columns with high skewness (>0.75)
to_transform = [col for col in skewed_cols.index 
                if abs(skewed_cols[col]) > 0.75 and col in boxcox_candidates]

print("Columns to transform (|skew| > 0.75):")
print(to_transform)

# Plot histograms
num_cols = len(to_transform)
cols_per_row = 3
rows = (num_cols + cols_per_row - 1) // cols_per_row  # ceil division

plt.figure(figsize=(cols_per_row*5, rows*4))

for i, col in enumerate(to_transform, 1):
    plt.subplot(rows, cols_per_row, i)
    plt.hist(X_train[col], bins=30, color='skyblue', edgecolor='black')
    plt.title(f"{col} (skew={X_train[col].skew():.2f})")
    plt.xlabel(col)
    plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


```
Apply PowerTransformer with Box-Cox
```python
from sklearn.preprocessing import PowerTransformer

pt = PowerTransformer(method='box-cox')



X_train[to_transform] = pt.fit_transform(X_train[to_transform])
X_test[to_transform] = pt.transform(X_test[to_transform])
```
Visualise
```python
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Choose your columns to visualize
cols = to_transform   # <- replace with your list if needed

# Plot settings
plt.style.use("seaborn-v0_8")
n_cols = 2
n_rows = len(cols)

fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))

for i, col in enumerate(cols):
    # Histogram (left)
    sns.histplot(
        X_train[col],
        ax=axes[i, 0],
        kde=True,
        bins=40
    )
    axes[i, 0].set_title(f"Histogram: {col}", fontsize=14)
    axes[i, 0].set_xlabel(col)
    
    # Boxplot (right)
    sns.boxplot(
        x=X_train[col],
        ax=axes[i, 1],
        orient="h"
    )
    axes[i, 1].set_title(f"Boxplot: {col}", fontsize=14)
    axes[i, 1].set_xlabel(col)

plt.tight_layout()
plt.show()
```

## Yeo-Johnson (works with negatives)
show with cols need attention
```python

# 1️⃣ Numeric features
numeric_cols = X_train.select_dtypes(include=['int64','float64']).columns

# 2️⃣ Calculate skewness for all numeric columns
skewed_cols = X_train[numeric_cols].skew().sort_values(ascending=False)
print(np.abs(skewed_cols))

# 3️⃣ Select columns with high skewness (>0.75)
to_transform = [col for col in skewed_cols.index if abs(skewed_cols[col]) > 0.75]
print("Columns to transform (|skew| > 0.75):")
print(to_transform)

# 4️⃣ Visualize original histograms
num_cols = len(to_transform)
cols_per_row = 3
rows = (num_cols + cols_per_row - 1) // cols_per_row

plt.figure(figsize=(cols_per_row*5, rows*4))
for i, col in enumerate(to_transform, 1):
    plt.subplot(rows, cols_per_row, i)
    plt.hist(X_train[col], bins=30, color='skyblue', edgecolor='black')
    plt.title(f"{col} (skew={X_train[col].skew():.2f})")
    plt.xlabel(col)
    plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

```


```python
# 5️⃣ Apply Yeo-Johnson transformation
pt = PowerTransformer(method='yeo-johnson', standardize=False)
X_train[to_transform] = pt.fit_transform(X_train[to_transform])

# 6️⃣ Visualize transformed histograms
plt.figure(figsize=(cols_per_row*5, rows*4))
for i, col in enumerate(to_transform, 1):
    plt.subplot(rows, cols_per_row, i)
    plt.hist(X_train[col], bins=30, color='lightgreen', edgecolor='black')
    plt.title(f"{col} (skew={X_train[col].skew():.2f})")
    plt.xlabel(col)
    plt.ylabel("Frequency")
plt.tight_layout()
plt.show()
```



Full pipline applying Yeo-Johnson only on the features that still had a reduction in outliers, with full comparison
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PowerTransformer

# Copy of training data
X_train_tr = X_train.copy()

# 1️⃣ Detect numeric skewed features
numeric_cols = X_train_tr.select_dtypes(include=['int64','float64']).columns
skewed_cols = X_train_tr[numeric_cols].skew().sort_values(ascending=False)
to_transform = [col for col in skewed_cols.index if abs(skewed_cols[col]) > 0.75]
print("Columns to transform:", to_transform)

# 2️⃣ Prepare a list to store outlier info
outlier_info_list = []

# 3️⃣ Apply Yeo-Johnson and compute outliers
pt = PowerTransformer(method='yeo-johnson', standardize=False)

for col in to_transform:
    # Original IQR and outliers
    Q1 = X_train_tr[col].quantile(0.25)
    Q3 = X_train_tr[col].quantile(0.75)
    IQR = Q3 - Q1
    mask_before = (X_train_tr[col] < Q1 - 1.5*IQR) | (X_train_tr[col] > Q3 + 1.5*IQR)
    n_before = mask_before.sum()
    
    # Save original values for plotting
    orig_values = X_train_tr[col].copy()
    
    # Transform
    X_train_tr[[col]] = pt.fit_transform(X_train_tr[[col]])
    
    # New IQR and outliers after transformation
    Q1_new = X_train_tr[col].quantile(0.25)
    Q3_new = X_train_tr[col].quantile(0.75)
    IQR_new = Q3_new - Q1_new
    mask_after = (X_train_tr[col] < Q1_new - 1.5*IQR_new) | (X_train_tr[col] > Q3_new + 1.5*IQR_new)
    n_after = mask_after.sum()
    
    # Save info
    outlier_info_list.append({
        'Feature': col,
        'Skew_Before': skewed_cols[col],
        'Outliers_Before': n_before,
        'Outliers_After': n_after,
        'Outlier_Reduction': n_before - n_after,
        'Original_Values': orig_values,
        'Original_Outlier_Mask': mask_before,
        'Transformed_Outlier_Mask': mask_after
    })

# 4️⃣ Convert to DataFrame
outlier_summary_df = pd.DataFrame(outlier_info_list)
outlier_summary_df = outlier_summary_df.sort_values(by='Outlier_Reduction', ascending=False)
display(outlier_summary_df[['Feature','Skew_Before','Outliers_Before','Outliers_After','Outlier_Reduction']])

# 5️⃣ Re-transform features that reduced outliers
features_to_retransform = outlier_summary_df.loc[outlier_summary_df['Outlier_Reduction'] > 0, 'Feature'].tolist()
print("Features to re-transform:", features_to_retransform)



# 6️⃣ Plot side-by-side histograms
cols_per_row = 2  # Original vs Transformed
num_features = len(to_transform)
rows = num_features

plt.figure(figsize=(12, rows*4))

for i, row in enumerate(outlier_info_list, 1):
    col = row['Feature']
    orig = row['Original_Values']
    mask_before = row['Original_Outlier_Mask']
    
    # Original
    plt.subplot(rows, 2, 2*i-1)
    plt.hist(orig, bins=30, color='skyblue', edgecolor='black')
    plt.scatter(orig[mask_before], np.zeros_like(orig[mask_before]), color='red', marker='x', label='Outliers')
    plt.title(f"{col} - Original (skew={row['Skew_Before']:.2f})")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    
    # Transformed (after possible re-transform)
    plt.subplot(rows, 2, 2*i)
    plt.hist(X_train_tr[col], bins=30, color='lightgreen', edgecolor='black')
    plt.scatter(X_train_tr[col][mask_before], np.zeros_like(X_train_tr[col][mask_before]), color='red', marker='x', label='Original Outliers')
    plt.title(f"{col} - Yeo-Johnson (skew={X_train_tr[col].skew():.2f})")
    plt.xlabel(col)
    plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# Transforem features in original data that decreased in outliers after yeo-johnson trans
if features_to_retransform:
    X_train[features_to_retransform] = pt.fit_transform(X_train[features_to_retransform])

```

**Tip**: 

- Sometimes a lift in performance can be achieved by first standardizing the raw dataset prior to performing a Yeo-Johnson transform.



#### When to Use Power Transforms?

| Condition                             | Preferred Transform |
| ------------------------------------- | ------------------- |
| Data strictly positive                | Box-Cox             |
| Data includes ≤ 0 values              | Yeo-Johnson         |
| Data heavily skewed                   | Both worth testing  |
| Before linear / distance-based models | Recommended         |


# Ordered Yeo-Johnson (Per-Group Transforms) — Competition Essentials

## 1️⃣ What is Ordered Yeo-Johnson?
- A **data preprocessing technique** for **skewed or non-normal features**.  
- Extends the **Yeo-Johnson transformation** to handle **negative and zero values**.  
- Applied **per-group** to preserve **group-specific distributions**.

---

## 2️⃣ Use Case
- When a feature’s **distribution varies across groups** (e.g., categorical subgroups).  
- Useful for **normalizing data** before linear models, Bayesian regressions, or pipelines.  
- Helps reduce skew and stabilize variance in **small to medium datasets**.

---

## 3️⃣ Strengths
- Corrects **skewed distributions** and handles negative/zero values.  
- Works **per-group**, preserving group-specific structure.  
- Improves **linear model performance** (Ridge, BayesianRidge, ARD, etc.).  
- Compatible with **scikit-learn pipelines**.

---

## 4️⃣ Weaknesses
- Only affects **linear or parametric models**; tree-based models don’t benefit much.  
- Must carefully define **groups**; wrong grouping can distort data.  
- Does not inherently handle **nonlinear feature interactions**.

---

## 5️⃣ Metrics / Impact
- Indirectly improves **R², MSE, MAE** by stabilizing feature distributions.  
- Mainly impacts **linear or parametric model performance**.

---

## 6️⃣ Competition Strategy
- Use as **feature preprocessing** in pipelines for:
  - ✔ Bayesian regressions (BayesianRidge, ARD)  
  - ✔ Linear regression variants (Ridge, Lasso)  
- Optional for tree-based models (LightGBM, CatBoost) → minimal effect.  
- Helps **reduce outliers’ influence** and **accelerate convergence** in optimization-based models.

---

### TL;DR
- **Ordered Yeo-Johnson = per-group skew correction and normalization.**  
- Great for **linear/Bayesian models** and **grouped data preprocessing**.  
- Less relevant for **tree-based or nonlinear models** in competitions.


How it works

Choose a numeric feature to transform, e.g., LotArea.

Choose a grouping categorical feature, e.g., Neighborhood.

Apply Yeo-Johnson separately for each group.
```python
from sklearn.preprocessing import PowerTransformer

# Example: transform 'LotArea' per 'Neighborhood'
X_train_num_yj = X_train_num.copy()
X_test_num_yj = X_test_num.copy()

group_col = 'Neighborhood'  # categorical grouping
feature_to_transform = 'LotArea'

for group in X_train_cat[group_col].unique():
    # Select group in train
    group_idx_train = X_train_cat[X_train_cat[group_col] == group].index
    group_data_train = X_train_num.loc[group_idx_train, feature_to_transform].values.reshape(-1, 1)
    
    # Fit Yeo-Johnson on this group
    pt = PowerTransformer(method='yeo-johnson', standardize=True)
    group_transformed_train = pt.fit_transform(group_data_train)
    X_train_num_yj.loc[group_idx_train, feature_to_transform] = group_transformed_train.flatten()
    
    # Apply same transform to corresponding test group
    group_idx_test = X_test_cat[X_test_cat[group_col] == group].index
    if len(group_idx_test) > 0:
        group_data_test = X_test_num.loc[group_idx_test, feature_to_transform].values.reshape(-1, 1)
        group_transformed_test = pt.transform(group_data_test)
        X_test_num_yj.loc[group_idx_test, feature_to_transform] = group_transformed_test.flatten()
```



# ⭐ Quantile Transforms

Numerical input variables may have a **highly skewed or non-standard distribution**.  
This can be caused by:

- Outliers
- Multi-modal distributions
- Exponential growth patterns
- Very sparse value ranges

Many ML algorithms perform better when numerical features follow a **Gaussian** (normal) or **Uniform** distribution.

➡️ A **Quantile Transform** automatically remaps the data distribution to another one  
(e.g., *uniform* or *Gaussian-like*), making learning easier for many models.

Some models **assume** normally distributed input variables:

- Linear Regression
- Logistic Regression

Others (nonlinear models) may not assume this, but still **perform better** after the transformation.

---

## Normal Quantile Transform

A quantile function (PPF) is the inverse of a cumulative distribution function (CDF).  
Using this transformation, values are reshaped so that their distribution becomes **normal**.

Example using scikit-learn:

```python
from sklearn.preprocessing import QuantileTransformer

# Normal quantile transform
trans = QuantileTransformer(n_quantiles=100, output_distribution='normal')
data_transformed = trans.fit_transform(data)
```
⚠️ n_quantiles must be less than the number of observations.


## Uniform Quantile Transform
Transforms the distribution to uniform (every value has equal probability).

Useful when:

- Data is highly exponential

- Data has frequent outliers

- Values range widely and sparsely

    💡 Sometimes a uniform transform gives higher accuracy than a normal transform!

```python
from numpy import mean, std
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, RepeatedStratifiedKFold

def get_models():
    models = dict()
    for i in range(1, 100):
        trans = QuantileTransformer(n_quantiles=i, output_distribution='uniform')
        model = KNeighborsClassifier()
        models[str(i)] = Pipeline(steps=[('t', trans), ('m', model)])
    return models

# evaluate model with CV
def evaluate_model(model, X, y):
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
    scores = cross_val_score(model, X, y, scoring='accuracy', cv=cv, n_jobs=-1)
    return scores

models = get_models()
results = []

for name, model in models.items():
    scores = evaluate_model(model, X, y)
    results.append(mean(scores))
    print(f'>{name}: {mean(scores):.3f} ({std(scores):.3f})')

# plot results
import matplotlib.pyplot as plt
plt.plot(results)
plt.title("Effect of Quantiles on Accuracy")
plt.show()
```

**Tips:**
Always experiment with the number of quantiles and the target distribution
— it can dramatically improve performance.


#### ⚔️ Quantile Transform vs Power Transform



| Feature                     | **Quantile Transform**                                    | **Power Transform** (Box-Cox / Yeo-Johnson)            |
| --------------------------- | --------------------------------------------------------- | ------------------------------------------------------ |
| Goal                        | Force values to follow a **specific target distribution** | **Reduce skewness** + make data **more Gaussian-like** |
| How it works                | Uses **quantiles** and **inverse CDF** mapping            | Applies a **mathematical function** (power λ)          |
| Output distribution         | **Exactly** Gaussian or Uniform                           | **Approximately** Gaussian                             |
| Outlier handling            | **Squashes** outliers heavily                             | **Rebalances** outliers but keeps spacing smoother     |
| Can break relationships?    | Yes — may **destroy distances** between close values      | No — **keeps relative order & smooth spacing**         |
| Works with negative values? | Yes                                                       | Box-Cox ❌ (positive only) / Yeo-Johnson ✔              |
| Good for                    | Very skewed, multi-modal, irregular data                  | Slightly skewed but still continuous data              |
| Risk                        | Can distort important numerical relationships             | Might not fully fix extremely bad distributions        |


**Simple Summary**

- Power Transform:
  Smooth fix — reduce skew, variance stabilization, relationships preserved.

- Quantile Transform:
  Aggressive fix — forces into a totally new distribution, outliers crushed.