# Missing Values

## 🧩 Section: Statistical Imputation



### When to Use
- Random missingness (MCAR / MAR)  
- Numeric features: mean or median  
- Categorical features: mode  
- When you want to preserve dataset size without complex modeling


| Method | Use Case | Python Example |
|--------|----------|----------------|
| Mean | Normally distributed numeric | `df["age"].fillna(df["age"].mean())` |
| Median | Skewed numeric | `df["income"].fillna(df["income"].median())` |
| Mode | Categorical | `df["gender"].fillna(df["gender"].mode()[0])` |

 We can design an experiment to test each statistical strategy and discover what works best for this dataset, comparing the mean,median, mode (most frequent), and constant (0) strategies. The mean accuracy of each approach can then be compared.

### Notes
- Can reduce variance but might underestimate uncertainty.
- Avoid when data is not missing at random (NMAR) — use model-based imputation instead.
- It is a good practice to evaluate machine learning models on a dataset using k-fold crossvalidation. To correctly apply statistical missing data imputation and avoid data leakage.
### Tips
- Consider creating an indicator column if missing values may be informative:  
  ```python
  df["age_missing"] = df["age"].isnull().astype(int)



## Methods

check missing
```python
missing_counts = df_train.isnull().sum()
# Show only columns with missing values
missing_counts = missing_counts[missing_counts > 0]
print(missing_counts)
```
see percentages of missing values:
```python
missing_percent = (df_train.isnull().sum() / len(df_train)) * 100
missing_percent = missing_percent[missing_percent > 0]
print(missing_percent)

```
### 1. SimpleImputer
```python
from sklearn.impute import SimpleImputer

# For numeric features
numeric_cols = ['col1', 'col2', 'col3']
num_imputer = SimpleImputer(strategy="mean") # u can do mode/median/constant
df_train[numeric_cols] = num_imputer.fit_transform(df_train[numeric_cols])
df_test[numeric_cols]  = imputer.transform(df_test[numeric_cols])

# For categorical features
cat_imputer = SimpleImputer(strategy="most_frequent")
X_cat = cat_imputer.fit_transform(X_cat)
```
#### Pipline
U can use pipline to choose which best strategy
```python
pipeline = Pipeline(steps=[('i', SimpleImputer(strategy='constant')), 
                           ('m', RandomForestClassifier())])

```



### 2. **KNN Imputation**
K-Nearest Neighbors (KNN) Imputation replaces missing values using the values from the **closest rows** (neighbors) in the dataset.  
It is useful for both numeric and categorical features and can capture local patterns better than simple mean/median/mode imputation.

KNNimpute appears to provide a more robust and sensitive method for missing value estimation and KNNimpute surpasses the commonly used row average method (as well as filling missing values with zeros).

---

##### ⚙️ When to Use
- When missingness is random (MCAR or MAR)  
- When feature relationships exist and you want to use information from similar rows  
- Especially useful for numeric data  

---

##### Tips
1. Always **scale features** before KNN imputation, because KNN uses distance metrics.  
2. Choose `k` carefully (commonly 3–10) — too small → noisy, too large → over-smoothing.  
4. Works best when the dataset has **not too many missing values**.  

---

##### Python Example
```python
from sklearn.impute import KNNImputer
import pandas as pd

# Example DataFrame
df = pd.DataFrame({
    'A': [1, 2, np.nan, 4],
    'B': [5, np.nan, 7, 8],
    'C': [9, 10, 11, np.nan]
})

# Create KNN imputer
imputer = KNNImputer(n_neighbors=3, weights='uniform', metric='nan_euclidean')

# Fit and transform
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
```
 - the distance measure can be weighed proportional to the di...???
 - The key hyperparameter for the KNN algorithm is k;It is good practice to test a suite of different values for k.

```python
for s in strategies:
	# create the modeling pipeline
	pipeline = Pipeline(steps=[('i', KNNImputer(n_neighbors=int(s))), ('m',
	RandomForestClassifier())])
	# evaluate the model
	cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
	scores = cross_val_score(pipeline, X, y, scoring='accuracy', cv=cv, n_jobs=-1)
	# store results
	results.append(scores)
	print('>%s %.3f (%.3f)' % (s, mean(scores), std(scores)))
```


**Note**
when there is a mixture of quantitative and qualitative features
then Gower’s distance (Gower, 1971) can be used.

### 3. Iterative Imputation / MICE (Multiple Imputation by Chained Equations)

Iterative imputation refers to a process where each feature is modeled as a function of the other features, e.g. a regression problem where missing values are predicted. Each feature is imputed sequentially, one after the other, allowing prior imputed values to be used as part of a model in predicting subsequent features.
It is iterative because this process is repeated multiple times, allowing ever improved estimates of missing values to be calculated as missing values across all features are estimated. This approach may be generally referred to as fully conditional specification (FCS) or multivariate imputation by chained equations (MICE).

It’s a more advanced and flexible imputation method compared to statistical or KNN imputation.


```
This methodology is attractive if the multivariate distribution is a reasonable description of the data. FCS specifies the multivariate imputation model on a variable-by-variable basis by a set of conditional densities, one for each incomplete variable. Starting from an initial imputation, FCS draws imputations by iterating over the conditional densities. A low number of iterations (say 10-20) is often
sufficient.
— mice: Multivariate Imputation by Chained Equations in R, 2009.
```
---

##### ⚙️ When to Use
- When missing values are **not random** or have complex relationships with other features  
- When you want a **more accurate imputation** for numeric features  
- When simple or KNN imputation may introduce bias  

---

##### Tips
1. Works best on **numeric features**; categorical features may need encoding first.  
2. Can be computationally expensive for large datasets.  
3. Always **fit on training data only** to avoid data leakage.  
4. Use `max_iter=10`–`20` for convergence; more iterations improve accuracy but increase runtime.  

---

##### Python Example
the method used to estimate the missing values. By default, a BayesianRidge model is employed that uses a function of all other input features. Features are filled in ascending order, from those with the fewest missing values to those with the most.
```python
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import pandas as pd

# Example DataFrame
df = pd.DataFrame({
    'A': [1, 2, np.nan, 4],
    'B': [5, np.nan, 7, 8],
    'C': [9, 10, 11, np.nan]
})

#  report the  number of rows with missing values for the column
# summarize the number of rows with missing values for each column
for i in range(dataframe.shape[1]):
	# count number of rows with missing values
	n_miss = dataframe[[i]].isnull().sum()
	perc = n_miss / dataframe.shape[0] * 100
	print('> %d, Missing: %d (%.1f%%)' % (i, n_miss, perc))


# Create Iterative Imputer
imputer = IterativeImputer(max_iter=10, estimator=BayesianRidge(), n_nearest_features=None,imputation_order='ascending',  random_state=0)

# Fit and transform
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
```
- we can experiment with different imputation order strategies, such as descending, right-to-left (Arabic), left-to-right (Roman), and random.

- At the end of the run, u could use a box and whisker plot for each set of results, allowing the distribution of results to be compared.
- It is possible that a large number of iterations may begin to bias or skew the estimate and that few iterations may be preferred. It is possible that a large number of iterations may begin to bias or skew the estimate and that few iterations may be preferred. It is possible that a large number of iterations may begin to bias or skew the estimate and that few iterations may be preferred. It may be interesting to evaluate different numbers of iterations.


Tree-based imputation is recommended when:
- The dataset has **moderate to large** sample size
- Missingness depends on other variables (MAR/MNAR)
- Prediction performance is more important than interpretability

**Other imputation methods**
- Random forest imputation
- Bagged trees

### Further Reading 

-  Missing Value Estimation Methods For DNA Microarrays, 2001.
https://academic.oup.com/bioinformatics/article/17/6/520/272365

- mice: Multivariate Imputation by Chained Equations in R, 2009.
https://www.jstatsoft.org/article/view/v045i03
-  A Method of Estimation of Missing Values in Multivariate Data Suitable for use with an Electronic Computer, 1960. https://www.jstor.org/stable/2984099?seq=1