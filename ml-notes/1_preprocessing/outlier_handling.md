# Outlier Identification and Removal

---

## ⚙️ When to Use

- Before scaling (since outliers affect MinMax/StandardScaler)
- For models sensitive to scale or distance (e.g., Linear Regression, KNN, SVM)
- Less critical for tree-based models (Random Forest, XGBoost)
- 

## Tips
1. Always visualize before removing (boxplot, scatterplot).
2. Treat missing/outlier detection separately.
3. Consider capping outliers instead of removing them:
4. Avoid removing too many points; check percentage removed.
---

## 🧠 Common Methods

Standard Deviation Method
If we know that the distribution of values in the sample is Gaussian or Gaussian-like, we can use the standard deviation of the sample as a cut-off for identifying outliers.
 1 Standard Deviation from the Mean: 68 percent.
 2 Standard Deviations from the Mean: 95 percent.
 3 Standard Deviations from the Mean: 99.7 percent.
Three standard deviations from the
mean is a common cut-off in practice for identifying outliers in a Gaussian or Gaussian-like distribution.
For smaller samples of data, perhaps a value of 2 standard deviations (95 percent) can be used, and for larger samples, perhaps a value of 4 standard deviations (99.9 percent) can be used.
```python
# calculate summary statistics
data_mean, data_std = mean(data), std(data)
# define outliers
cut_off = data_std * 3
lower, upper = data_mean - cut_off, data_mean + cut_off
outliers = [x for x in data if x < lower or x > upper]
```


### 0. Visualize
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
### 1. **Z-Score Method**
Assumes approximately normal distribution.

show
```python
from scipy import stats

z_scores = np.abs(stats.zscore(X_train[numeric_cols]))
z_outliers = (z_scores > 3).sum(axis=0)
z_outlier_df = pd.DataFrame({'Feature': numeric_cols, 'Num_Z_Outliers': z_outliers})
print("\nZ-score Outlier Summary:")
print(z_outlier_df[z_outlier_df['Num_Z_Outliers']>0].sort_values(by='Num_Z_Outliers', ascending=False))
```
clean
```python
import numpy as np
from scipy import stats

z = np.abs(stats.zscore(X))
X_clean = X[(z < 3).all(axis=1)]
```

### 2. IQR (Interquartile Range) Method
Works for skewed distributions too. This is a good statistic  for summarizing a non-Gaussian distribution sample 

IQR method to flag outliers
```python
numeric_cols = X_train.select_dtypes(include=['int64','float64']).columns


outlier_summary = pd.DataFrame(columns=['Feature', 'Num_Outliers', 'Top_Outliers'])

for col in numeric_cols:
    Q1 = df_train[col].quantile(0.25)
    Q3 = df_train[col].quantile(0.75)
    IQR = Q3 - Q1
    outlier_mask = (df_train[col] < Q1 - 1.5*IQR) | (df_train[col] > Q3 + 1.5*IQR)
    num_outliers = outlier_mask.sum()
    top_outliers = df_train[col][outlier_mask].sort_values(ascending=False).head(5).values
    if num_outliers > 0:
        outlier_summary = pd.concat([outlier_summary, 
                                     pd.DataFrame({'Feature':[col],
                                                   'Num_Outliers':[num_outliers],
                                                   'Top_Outliers':[top_outliers]})])

# Show a structured table of outliers
print("IQR Outlier Summary:")
print(outlier_summary.sort_values(by="Num_Outliers", ascending=False))

```

IQR To clean 
```python
Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1
X_clean = X[~((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).any(axis=1)]
```




### 3. Isolation Forest (Model-Based)
Useful for multivariate or nonlinear data.
```python
from sklearn.ensemble import IsolationForest

iso = IsolationForest(contamination=0.05, random_state=42)
yhat = iso.fit_predict(X)
mask = yhat != -1
X_clean = X[mask]
```
### 4. Local Outlier Factor (LOF)
Captures local density deviations.

It’s based on local density — not just raw distance.

Here’s the intuition:

1.For each point, find its k nearest neighbors.

2. Compare the density around that point to the densities around its neighbors.

3. If the point is in a region much less dense than its neighbors, it’s likely an outlier.

  - Points in dense regions → normal.

  - Points in sparse regions → possible outliers.
So, LOF measures how isolated each point is compared to its neighborhood.
###### Note
- Use it when You have a small or medium number of features (LOF doesn’t work well with thousands of features).
- Your data has very high dimensionality (distance becomes meaningless → poor detection).
- Your data has categorical variables only (LOF works best on numerical, continuous data).
```python
from sklearn.neighbors import LocalOutlierFactor

lof = LocalOutlierFactor(n_neighbors=20)
mask = lof.fit_predict(X) != -1 # (-1 = outlier)
X_clean = X[mask]
# You can also access the outlier score:
lof.negative_outlier_factor_

```



# Winsorization — Competition Essentials

## 1️⃣ What is Winsorization?
- A **robust outlier-handling technique** that **caps extreme values** instead of removing them.
- Replaces the lowest and highest values with specific percentiles:
  \[
  X' = 
  \begin{cases}
  P_{low}, & X < P_{low} \\
  X, & P_{low} \le X \le P_{high} \\
  P_{high}, & X > P_{high}
  \end{cases}
  \]
- Common cutoff percentiles:
  - 1% / 99%
  - 5% / 95%
  - Adaptive (IQR-based)

---

## 2️⃣ Use Case
- Features with **extreme outliers** that distort model learning.  
- Situations where **you want to keep all samples** (no row removal).  
- Works especially well when:
  - Distribution is skewed  
  - Few extreme points break linear relationships  
  - Scaling methods fail due to heavy tails

---

## 3️⃣ Strengths
- Very easy and fast to implement.  
- Reduces outlier influence while **keeping data intact**.  
- Makes models more stable:
  - ✔ Linear models  
  - ✔ Logistic/GLMs  
  - ✔ MLPs  
  - ✔ Kernel methods  

- Often improves cross-validation consistency.

---

## 4️⃣ Weaknesses
- Requires **choosing thresholds** (hyperparameter).  
- Slightly distorts real data distribution → not always ideal for:
  - Tree-based models (they already handle outliers well).  
- May remove real signal if extreme values carry information.

---

## 5️⃣ Metrics / Impact
- Can significantly improve:
  - **R²**
  - **RMSE**
  - **MAE**
  - **Cross-validation stability**

- Especially helpful in financial, insurance, or pricing datasets.

---

## 6️⃣ Competition Strategy
Use when:
- ✔ Features contain extreme outliers  
- ✔ Linear or neural models perform poorly  
- ✔ Scaling fails due to heavy tails  

Avoid when:
- ❌ Using tree models (LightGBM, CatBoost, XGBoost) — small or no benefit  
- ❌ Outliers contain meaningful signal  

---

### TL;DR
- **Winsorization = cap extreme values to reduce the effect of outliers.**  
- Excellent for **linear and neural models** on skewed or noisy data.  
- Low impact for **tree models**.


```python
import numpy as np
import pandas as pd

numeric_cols = X_train_num.select_dtypes(include=['int64', 'float64']).columns.tolist()
numeric_cols = [c for c in numeric_cols if c.lower() != 'id']

# binary numeric features
binary_numeric = [col for col in numeric_cols if X_train_num[col].nunique() == 2]

# continuous numeric (the ones to Winsorize)
cont_numeric = [col for col in numeric_cols if col not in binary_numeric]

print("Binary numeric:", binary_numeric)
print("Continuous numeric:", cont_numeric)


def winsorize_train_test(X_train, X_test, cols, lower=0.01, upper=0.99):
    X_train_w = X_train_num.copy()
    X_test_w = X_test_num.copy()

    caps = {}

    for col in cols:
        low = X_train[col].quantile(lower)
        high = X_train[col].quantile(upper)
        
        # store for test
        caps[col] = (low, high)
        
        # apply to train
        X_train_w[col] = X_train[col].clip(low, high)

    # apply same caps to test (no leakage)
    for col in cols:
        low, high = caps[col]
        X_test_w[col] = X_test[col].clip(low, high)

    return X_train_w, X_test_w, caps


X_train_out, X_test_out, caps = winsorize_train_test(
    X_train_out,
    X_test_out,
    cont_numeric,
    lower=0.01,    # or 0.005
    upper=0.99     # or 0.995
)

```


| Strategy               | When to use                                                                                                           |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------- |
| **Keep them**          | Tree-based models (Random Forest, XGBoost, Gradient Boosting) are robust to outliers.                                 |
| **Clip/cap them**      | Linear models, SVR, or distance-based models (KNN) are sensitive to extreme values. Cap at e.g., 1st/99th percentile. |
| **Remove them**        | Only if they are clear data errors or unrealistic values.                                                             |
| **Transform features** | Log or Box-Cox transform to reduce skewness (commonly used for `SalePrice`, `LotArea`, etc.).                         |



Transforming

```python
from scipy.stats import boxcox
import numpy as np

# Copy the original data
X_train = X_train.copy()
X_test = X_test.copy()

# Apply log1p only on selected skewed columns
skewed_cols = ['GrLivArea', '1stFlrSF', 'GarageArea', 'WoodDeckSF']  # example
for col in skewed_cols:
    X_train[col] = np.log1p(X_train[col])
    X_test[col] = np.log1p(X_test[col])

# Now use X_train_transformed and X_test_transformed for modeling
```
**Log / Log1p (np.log1p)**
- Good for right-skewed features (most house price features).
- Keeps 0 values safe (log1p(0) = 0).
- Works well with linear models, SVR, and distance-based models.
- 
**Box-Cox Transform**

- Works on strictly positive data.
- Can automatically choose a λ parameter to normalize distribution.
- Can automatically choose a λ parameter to normalize distribution.

**Yeo-Johnson Transform**

- Similar to Box-Cox but works with zeros and negative values.
- Available in sklearn.preprocessing.PowerTransformer.


capping

```python

numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns

for col in numeric_cols:
    Q1 = X_train[col].quantile(0.25)
    Q3 = X_train[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    # Cap values
    X_train[col] = X_train[col].clip(lower, upper)
    X_test[col] = X_test[col].clip(lower, upper)
```