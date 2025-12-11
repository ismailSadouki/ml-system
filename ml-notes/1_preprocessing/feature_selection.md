# 🧩 Feature Selection


## 🧠 Categories of Feature Selection

Feature selection methods fall into **three main categories**:

1. **Filter Methods** — based on statistical tests.
2. **Wrapper Methods** — based on model performance.
3. **Embedded Methods** — feature selection occurs during model training.

---

## 1️⃣ Filter Methods

Filter methods rely on statistical relationships between features and the target variable, independent of any ML model.

---

### Collinearity
Features that are strongly correlated with each other can inflate model variance, make coefficient estimates unstable, and reduce interpretability in linear models.

**When it matters:**
- Linear / Logistic Regression
- Regularized linear models (Ridge/Lasso help)
- Less critical for tree-based models (Random Forest, XGBoost)

**🔹 Detection Methods**
```python
import seaborn as sns
import matplotlib.pyplot as plt

# Compute correlation matrix
corr_matrix = df.corr()

# Visualize
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
plt.show()

# Look for correlations > 0.8 or < -0.8
```

**Variance Inflation Factor (VIF)**

To diagnose multicollinearity in the context of linear regression, the variance
inﬂation factor can be used (Myers 1994). This statistic is computed for each
predictor and a function of the correlation between the selected predictor and
all of the other predictors.

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pandas as pd

X = df.drop('target', axis=1)

vif = pd.DataFrame()
vif["feature"] = X.columns
vif["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
print(vif)

# VIF > 5 or 10 indicates high collinearity
```
**🔹 How to Handle Highly Correlated Features**
- Remove one of the correlated features (simple and effective)

- Combine features via feature engineering or PCA

- Use regularization (Ridge/Lasso) to reduce coefficient variance

- Ignore for tree-based models — splits automatically handle correlation


### 📊 Correlation Thresholding
Remove highly correlated (redundant) features.

```python


corr_matrix = X_train.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [column for column in upper.columns if any(upper[column] > 0.85)]
X_train_reduced = X_train.drop(columns=to_drop)

print("Shape:", X_train_reduced.shape)
print("Dropped features:", to_drop)
sns.heatmap(X_train.corr(), cmap='coolwarm')
sns.heatmap(X_train_reduced.corr(), cmap='coolwarm')
```

**Tips**

* Use for numerical data.
* Run before training any model.
* High correlation threshold (0.8–0.9) works best.

---

### 📈 Pearson’s Correlation Coefficient — Linear Relationship - Univariate

- When both the feature and the target are continuous (numeric).
- Detects linear relationships (straight-line associations).


```python

train_full = X_train.copy()

# Add the target column
train_full['SalePrice'] = y_train

# Now compute correlations
corr_with_target = train_full.corr(method='pearson')['SalePrice'].sort_values(ascending=False)

print(corr_with_target)


# Rank features by correlation
top_features = corr_with_target.abs().sort_values(ascending=False).head(10)
top_features
```

**Tips**

- Sensitive to outliers.
- Only captures linear patterns.
- a feature could have a strong nonlinear relationship with the target, and Pearson correlation would still be low.


**Watch**:
- Positive correlation → feature increases with SalePrice.

- Negative correlation → feature decreases as SalePrice increases.
- Features with high absolute correlation are often useful for regression. =>  identify promising features.
- Two features may be highly correlated with SalePrice and each other. If so, you may drop one to reduce redundancy.
---

### Spearman’s Rank Correlation Coefficient — Nonlinear / Monotonic Relationship

- When the relationship is nonlinear but monotonic (e.g., as X increases, Y always increases or always decreases).
- Works with ordinal or non-normally distributed data.
**How It Works**
- Converts values to ranks first, then applies the Pearson formula on the ranks.


```python
from scipy.stats import spearmanr

spearman_corr = {}

for col in numeric_cols:
    corr, _ = spearmanr(X_train[col], y_train)
    spearman_corr[col] = corr

spearman_corr = pd.Series(spearman_corr).sort_values(ascending=False)
print(spearman_corr.head(10))  # Top 10 features by Spearman correlation

# Between Features themself

spearman_corr = X_train[numeric_cols].corr(method='spearman')

def get_high_corr_features(corr_matrix, threshold=0.85):
    # Keep only upper triangle
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    # Find features with correlation above threshold
    to_drop = [col for col in upper.columns if any(upper[col].abs() > threshold)]
    return to_drop

# 3️⃣ Identify features to drop
high_corr_features = get_high_corr_features(spearman_corr, threshold=0.85)
print("Highly correlated features (Spearman > 0.85):", high_corr_features)

plt.figure(figsize=(12,10))
sns.heatmap(spearman_corr, annot=False, cmap='coolwarm', center=0)
plt.title("Spearman Correlation Between Features")
plt.show()

```

**Tips**

- Detects monotonic nonlinear relationships.

- Less sensitive to outliers.
- Still misses non-monotonic relationships (like curves that go up then down).

---

### 📈 Chi-Square Test (Categorical) - Univariate

Checks whether there is a statistical dependence between a categorical feature and a categorical target.- Both variables are categorical
- Used often in classification problems.


```python
from sklearn.feature_selection import SelectKBest, chi2

fs = SelectKBest(score_func=chi2, k=all).fit_transform(X_train, y_train) # select "all" features

# print the scores for each variable (largest is better)
# what are scores for the features
for i in range(len(fs.scores_)):
  print('Feature %d: %f' % (i, fs.scores_[i])) 
# plot the scores
pyplot.bar([i for i in range(len(fs.scores_))], fs.scores_)
pyplot.show()
```

**Tips**

- Requires non-negative values.
- Only tests independence, not strength or direction of relationship.
- Doesn’t detect feature interactions.

---

### 📉 ANOVA F-Test (Numerical) - Univariate
Tests whether the mean values of a continuous feature differ significantly across target classes.

- Used for numerical features vs. categorical targets.

```python

from sklearn.feature_selection import f_regression
import seaborn as sns
import matplotlib.pyplot as plt

# 1️⃣ Select numeric columns only
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns

# 2️⃣ Compute F-statistics and p-values
F_values, p_values = f_regression(X_train[numeric_cols], y_train)

# 3️⃣ Create DataFrame for inspection
anova_df = pd.DataFrame({
    'Feature': numeric_cols,
    'F_value': F_values,
    'p_value': p_values
})

# 4️⃣ Sort by F_value (importance)
anova_df.sort_values(by='F_value', ascending=False, inplace=True)

# 5️⃣ Show top 15 most significant features
print("Top 15 Features by ANOVA F-test:\n")
display(anova_df.head(15))

# 6️⃣ Visualization
plt.figure(figsize=(9, 6))
sns.barplot(
    data=anova_df.head(15),
    x='F_value',
    y='Feature',
    palette='viridis'
)
plt.title('Top 15 Features by ANOVA F-Test (f_regression)', fontsize=14)
plt.xlabel('F-statistic (Higher = More Important)')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()


```

**Tips**

* Assumes normal distribution and equal variance.
* Sensitive to outliers.
* Only tests linear relationships.
* F-test might drop useful nonlinear features if used alone.

**How to interpret:**
- A higher F-score → stronger linear relationship between the feature and target.
- Drop features with high p-values (e.g., > 0.05) since they likely don’t contribute much.
- Keep features with large F-values — they’re informative for regression.
---

### 📉 F-Test for Regression (f_regression)

The `f_regression()` function in scikit-learn computes the correlation between each input feature and the target variable for regression problems.  


```python
from sklearn.feature_selection import f_regression
import seaborn as sns
import matplotlib.pyplot as plt

# 1️⃣ Select numeric columns only
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns

# 2️⃣ Compute F-statistics and p-values
F_values, p_values = f_regression(X_train[numeric_cols], y_train)

# 3️⃣ Create DataFrame for inspection
anova_df = pd.DataFrame({
    'Feature': numeric_cols,
    'F_value': F_values,
    'p_value': p_values
})

# 4️⃣ Sort by F_value (importance)
anova_df.sort_values(by='F_value', ascending=False, inplace=True)

# 5️⃣ Show top 15 most significant features
print("Top 15 Features by ANOVA F-test:\n")
display(anova_df.head(15))

# 6️⃣ Visualization
plt.figure(figsize=(9, 6))
sns.barplot(
    data=anova_df.head(15),
    x='F_value',
    y='Feature',
    palette='viridis'
)
plt.title('Top 15 Features by ANOVA F-Test (f_regression)', fontsize=14)
plt.xlabel('F-statistic (Higher = More Important)')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()

```


**Tips**
- Use for regression tasks only.

- Higher F-scores indicate stronger relationships with the target.

- Helps quickly identify the most predictive numerical features.



#### 📊 F-Test Comparison: `f_classif` vs `f_regression`

Both `f_classif` and `f_regression` come from `sklearn.feature_selection` and use an F-statistic to evaluate how strongly each feature is related to the target variable — but they serve **different types of problems**.

| Function | Use Case | Target Type | Description |
|-----------|-----------|--------------|--------------|
| `f_classif` | Classification | Categorical | Performs ANOVA F-test to find features whose means differ significantly across classes. |
| `f_regression` | Regression | Continuous | Measures linear correlation between features and the target variable using the F-statistic. |


---

### Kendall’s Rank Correlation Coefficient — Nonlinear / Monotonic Relationship
- Numerical input vs ordinal categorical target (target must have an order).
- Measures monotonic association between feature and target.
```python
df.corr(method='kendall')['target']
```

**Tips**
- Detects monotonic nonlinear relationships.
- Robust to outliers.
- Requires ordinal target — not suitable for nominal categories.


---

### 📊 Mutual Information - Univariate

Measures how much knowing the value of one variable reduces uncertainty about the target.
- Can capture non-linear relationships.
- Continuous or categorical data.
- Flexible for different types of data.
```python
from sklearn.feature_selection import mutual_info_regression
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1️⃣ Select numeric columns only
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns

# 2️⃣ Compute Mutual Information between each feature and target
mi_scores = mutual_info_regression(X_train[numeric_cols], y_train, random_state=42)

# 3️⃣ Create DataFrame for inspection
mi_df = pd.DataFrame({
    'Feature': numeric_cols,
    'MI_Score': mi_scores
})

# 4️⃣ Sort features by MI importance
mi_df.sort_values(by='MI_Score', ascending=False, inplace=True)

# 5️⃣ Show top 15 most informative features
print("Top 15 Features by Mutual Information:\n")
display(mi_df.head(15))

# 6️⃣ Visualization
plt.figure(figsize=(9, 6))
sns.barplot(
    data=mi_df.head(15),
    x='MI_Score',
    y='Feature',
    palette='plasma'
)
plt.title('Top 15 Features by Mutual Information (Nonlinear Relationships)', fontsize=14)
plt.xlabel('Mutual Information Score (Higher = More Informative)')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()

```

**Tips**

* Captures any kind of dependency (linear or nonlinear).
* Works with both continuous and discrete features.
* Robust to non-linear relationships.
* Still univariate (ignores interactions).
* You can combine ANOVA and MI results to get features that are both linearly and nonlinearly informative.

**How to Interpret**:
- Higher MI_Score = more information shared between the feature and target variable.
- MI values are relative, not absolute — only their ranking matters.

---





## Feature Selection With Any Data Type



### ⚙️ Approaches

1. **Separate Selection by Type**
   - Select **numerical features** and **categorical features** independently using appropriate metrics.  
   - Can be implemented with `ColumnTransformer` to preprocess different types separately before selection.

2. **Wrapper Methods for Mixed Types**
   - Perform a **search through combinations of input features** based on their effect on model quality.  
   - Simple methods create a **tree of feature combinations** and navigate it using a payoff metric.  
   - Examples:
     - **Step-Wise Models**: Systematically add/remove features until no improvement.  
     - **Recursive Feature Elimination (RFE)**: Remove least important features recursively.

3. **Stochastic Global Search**
   - Use probabilistic algorithms to explore feature subsets.
   - Examples:
     - **Genetic Algorithms**  
     - **Simulated Annealing**
   - Very effective but **computationally expensive**, especially for large datasets and complex models.

4. **Tree-Searching Methods**
   - Navigate all possible feature combinations systematically.  
   - Examples:
     - Depth-First Search  
     - Breadth-First Search

---

### ⚖️ Tips
- Start with **simpler methods** (filter or step-wise) for speed.  
- Use **wrapper or stochastic search methods** when accuracy is critical and computation is feasible.  
- Always **evaluate with cross-validation** to avoid overfitting.  

---












---




## 2️⃣ Wrapper Methods

Wrapper methods use a **predictive model** to evaluate feature subsets by training multiple times.

---

### 🔁 Recursive Feature Elimination (RFE)

Selects features recursively by removing the least important ones.

```python
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
rfe = RFE(model, n_features_to_select=10)
fit = rfe.fit(X, y)

selected_features = X.columns[fit.support_]
```

**Tips**

* More accurate than filter methods, but computationally expensive.
* Works well with small to medium datasets.

---

### 🧩 Sequential Feature Selection (SFS)

Adds or removes features one by one based on model performance.

```python
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(random_state=42)
sfs = SequentialFeatureSelector(model, n_features_to_select=10, direction='forward')
sfs.fit(X, y)

selected_features = X.columns[sfs.get_support()]
```

**Tips**

* Forward adds features; backward removes them.
* Useful when interpretability matters.

---

## 3️⃣ Embedded Methods

Embedded methods perform feature selection **during model training**.
They combine the advantages of filter and wrapper methods.

---

### 🌲 Tree-Based Importance

Models like Random Forest or XGBoost provide built-in feature importances.

```python
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
top_features = importances.head(10)
```

**Tips**

* Works for both classification and regression.
* Importance scores are model-specific.

---

### 📉 Lasso (L1 Regularization)

Automatically shrinks coefficients of irrelevant features to zero.

```python
from sklearn.linear_model import LassoCV

model = LassoCV(cv=5, random_state=42)
model.fit(X, y)

selected_features = X.columns[model.coef_ != 0]
```

**Tips**

* Works best when many features are irrelevant.
* Standardize features before applying.

---

### 🧠 ElasticNet

Combines L1 (Lasso) and L2 (Ridge) penalties.

```python
from sklearn.linear_model import ElasticNetCV

model = ElasticNetCV(cv=5, random_state=42)
model.fit(X, y)

selected_features = X.columns[model.coef_ != 0]
```

**Tips**

* Balances sparsity (L1) and stability (L2).
* Good for correlated features.

---

## ⚖️ Comparison Table

| Method Type | Example                  | Pros                   | Cons                      |
| ----------- | ------------------------ | ---------------------- | ------------------------- |
| Filter      | Correlation, Chi², ANOVA | Fast, simple           | Ignores model interaction |
| Wrapper     | RFE, SFS                 | Accurate               | Computationally expensive |
| Embedded    | Lasso, RandomForest      | Efficient, model-based | Depends on model type     |

---

## 🚀 Best Practices

1. Always apply feature selection **after imputation and scaling**.
2. For small datasets → use **filter** methods.
3. For interpretability → use **RFE or Lasso**.
4. For speed on large datasets → use **tree-based methods**.
5. Evaluate with **cross-validation** after selection.

---




## ⚙️ Recursive Feature Elimination (RFE) - (**wrapper method**)

 
It works by **recursively removing the least important features** and building the model on the remaining ones.  
It uses the model’s weights (coefficients or feature importances) to rank features.

---

### 🧩 Steps
1. Train a model (e.g., Logistic Regression or Random Forest) on all features.  
2. Rank features based on importance.  
3. Remove the least important feature(s).  
4. Refit the model on the remaining features.  
5. Repeat until the desired number of features is reached.


### 🧮 Example Code

```python
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

# Define model
model = LogisticRegression(max_iter=1000)

# Create RFE selector
rfe = RFE(estimator=model, n_features_to_select=5)
rfe.fit(X_train, y_train)

# Get selected features
selected_features = X_train.columns[rfe.support_]
print("Selected Features:", selected_features)

# Get ranking of all features
for i in range(len(rfe.ranking_)):
    print(f"Feature {i}: Rank {rfe.ranking_[i]}")


# Visualization
import matplotlib.pyplot as plt

plt.bar(range(len(rfe.ranking_)), rfe.ranking_)
plt.xlabel('Feature Index')
plt.ylabel('RFE Ranking (1 = Selected)')
plt.title('Feature Ranking via Recursive Feature Elimination')
plt.show()

```
**Tips**
- Works with any model that provides a coef_ or feature_importances_ attribute.

- More computationally expensive than filter methods (since it repeatedly trains models).

- Often combined with cross-validation (RFECV) for optimal feature count selection.

**important configuration options when using RFE:**
- the choice in the number of features to select and the choice of the algorithm used to help choose features. Both of these hyperparameters can be explored, although the performance of the method is not strongly dependent on these hyperparameters being configured well.
- the class must be fit on a training dataset to select the features by calling the fit() function. After the class is
- When using cross-validation, it is good practice to perform data transforms like RFE as part of a Pipeline <mark>to avoid data leakage</mark>.

An important hyperparameter for the RFE algorithm is the number of features to select.
```python
# get a list of models to evaluate
def get_models():
	models = dict()
	for i in range(2, 10):
	rfe = RFE(estimator=DecisionTreeClassifier(), n_features_to_select=i)
	model = DecisionTreeClassifier()
	models[str(i)] = Pipeline(steps=[('s',rfe),('m',model)])
	return models
# evaluate a given model using cross-validation
def evaluate_model(model, X, y):
	cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
	scores = cross_val_score(model, X, y, scoring='accuracy', cv=cv, n_jobs=-1)
	return scores
# define dataset
X, y = get_dataset()
# get the models to evaluate
models = get_models()

# evaluate the models and store results
results, names = list(), list()
for name, model in models.items():
	scores = evaluate_model(model, X, y)
	results.append(scores)
	names.append(name)
	print('>%s %.3f (%.3f)' % (name, mean(scores), std(scores)))
# plot model performance for comparison
pyplot.boxplot(results, labels=names, showmeans=True)
pyplot.show()
```
**Automatically Select the Number of Features**
This can be achieved by performing cross-validation evaluation of different numbers of features as we did in the previous section and automatically selecting the number of features that resulted in the best mean score. **The RFECV class implements this**.
the minimum number of features to be considered can be specified
via the min features to select argument (defaults to 1) and we can also specify the type of cross-validation and scoring to use via the cv (defaults to 5) and scoring arguments (uses accuracy for classification).
```python
# automatically choose the number of features
rfe = RFECV(estimator=DecisionTreeClassifier())
# example
rfe = RFECV(estimator=DecisionTreeClassifier())
model = DecisionTreeClassifier()
pipeline = Pipeline(steps=[('s',rfe),('m',model)])
# evaluate model
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
n_scores = cross_val_score(pipeline, X, y, scoring='accuracy', cv=cv, n_jobs=-1)
# report performance
print('Accuracy: %.3f (%.3f)' % (mean(n_scores), std(n_scores)))
# Which Features Were Selected
rfe = RFE(estimator=DecisionTreeClassifier(), n_features_to_select=5)
# fit RFE
rfe.fit(X, y)
# summarize all features
for i in range(X.shape[1]):
	print('Column: %d, Selected=%s, Rank: %d' % (i, rfe.support_[i], rfe.ranking_[i]))

# ranking attribute reports the relative ranking of features in the same order.
```

** Explore Base Algorithm **
There are many algorithms that can be used in the core RFE, as long as they provide some indication of variable importance. Most decision tree algorithms are likely to report the same general trends in feature importance, but this is not guaranteed. It might be helpful to explore the use of different algorithms wrapped by RFE. The example below demonstrates how you might explore this configuration option.
```python
# explore the algorithm wrapped by RFE
from numpy import mean
from numpy import std
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Perceptron
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from matplotlib import pyplot
# get the dataset
def get_dataset():
	X, y = make_classification(n_samples=1000, n_features=10, n_informative=5, n_redundant=5,
	random_state=1)
	return X, y

# get a list of models to evaluate
def get_models():
	models = dict()
	# lr
	rfe = RFE(estimator=LogisticRegression(), n_features_to_select=5)
	model = DecisionTreeClassifier()
	models['lr'] = Pipeline(steps=[('s',rfe),('m',model)])
	# perceptron
	rfe = RFE(estimator=Perceptron(), n_features_to_select=5)
	model = DecisionTreeClassifier()
	models['per'] = Pipeline(steps=[('s',rfe),('m',model)])
	# cart
	rfe = RFE(estimator=DecisionTreeClassifier(), n_features_to_select=5)
	model = DecisionTreeClassifier()
	models['cart'] = Pipeline(steps=[('s',rfe),('m',model)])
	# rf
	rfe = RFE(estimator=RandomForestClassifier(), n_features_to_select=5)
	model = DecisionTreeClassifier()
	models['rf'] = Pipeline(steps=[('s',rfe),('m',model)])
	# gbm
	rfe = RFE(estimator=GradientBoostingClassifier(), n_features_to_select=5)
	model = DecisionTreeClassifier()
	models['gbm'] = Pipeline(steps=[('s',rfe),('m',model)])
	return models

# evaluate a given model using cross-validation
def evaluate_model(model, X, y):
	cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
	scores = cross_val_score(model, X, y, scoring='accuracy', cv=cv, n_jobs=-1)
	return scores
# define dataset
X, y = get_dataset()
# get the models to evaluate
models = get_models()
# evaluate the models and store results
results, names = list(), list()
for name, model in models.items():
	scores = evaluate_model(model, X, y)
	results.append(scores)
	names.append(name)
	print('>%s %.3f (%.3f)' % (name, mean(scores), std(scores)))
# plot model performance for comparison
pyplot.boxplot(results, labels=names, showmeans=True)
pyplot.show()
```














---




### The use of Feature Importance
# 🌟 Feature Importance


---

## ⚖️ 16.4 Coefficients as Feature Importance

### 📘 Concept
Linear machine learning algorithms fit a model where the prediction is a **weighted sum of the input values**.  
The coefficients learned by the model represent how strongly each input feature influences the output — and can therefore serve as **feature importance scores**.

---

### 🧮 Linear Regression Example

```python
from sklearn.linear_model import LinearRegression
from matplotlib import pyplot as plt

# fit the model
model = LinearRegression()
model.fit(X, y)

# get feature importance
importance = model.coef_

# summarize feature importance
for i, v in enumerate(importance):
    print('Feature: %0d, Score: %.5f' % (i, v))

# plot feature importance
plt.bar([x for x in range(len(importance))], importance)
plt.title("Linear Regression Feature Importance")
plt.show()
```

##### 🧮 Logistic Regression Example
```python
from sklearn.linear_model import LogisticRegression
from matplotlib import pyplot as plt

# fit the model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# get feature importance
importance = model.coef_[0]

# summarize feature importance
for i, v in enumerate(importance):
    print('Feature: %0d, Score: %.5f' % (i, v))

# plot feature importance
plt.bar([x for x in range(len(importance))], importance)
plt.title("Logistic Regression Feature Importance")
plt.show()
```
**Interpretation:**

- Positive coefficients → features that predict class 1

- Negative coefficients → features that predict class 0

#### Decision Tree Feature Importance

Decision tree algorithms (like CART) provide built-in importance scores based on how much each feature reduces impurity (e.g., Gini, entropy, or variance) when it’s used to make splits.

```python
from sklearn.tree import DecisionTreeRegressor
from matplotlib import pyplot as plt

# fit the model
model = DecisionTreeRegressor()
model.fit(X, y)

# get importance
importance = model.feature_importances_

# summarize feature importance
for i, v in enumerate(importance):
    print('Feature: %0d, Score: %.5f' % (i, v))

# plot feature importance
plt.bar([x for x in range(len(importance))], importance)
plt.title("Decision Tree Feature Importance")
plt.show()
```
#### Permutation Feature Importance
Permutation feature importance is a model-agnostic technique.
After training a model, the values of one feature are shuffled (scrambled), and the model’s performance is re-evaluated.
If performance drops significantly, that feature is important.

This process is repeated for every feature — often multiple times — to compute mean importance scores.
```python
# Example with KNeighborsRegressor
from sklearn.datasets import make_regression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.inspection import permutation_importance
from matplotlib import pyplot as plt

# define dataset
X, y = make_regression(n_samples=1000, n_features=10, n_informative=5, random_state=1)

# define and fit the model
model = KNeighborsRegressor()
model.fit(X, y)

# perform permutation importance
results = permutation_importance(model, X, y, scoring='neg_mean_squared_error')

# get importance
importance = results.importances_mean

# summarize feature importance
for i, v in enumerate(importance):
    print('Feature: %0d, Score: %.5f' % (i, v))

# plot feature importance
plt.bar([x for x in range(len(importance))], importance)
plt.title("Permutation Feature Importance (KNN)")
plt.show()
```

#### Feature Selection with Importance
Once feature importance scores are obtained (from coefficients, trees, or permutation methods),
we can use them to select a subset of the most important features.

Common strategies include:

Selecting the top k most important features.

Using a threshold (e.g., keep features with importance > 0.01).

Combining with cross-validation to evaluate model performance with fewer features.

Example (using SelectFromModel)
```python
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier

# fit model
model = RandomForestClassifier()
model.fit(X, y)

# select features using importance threshold
selector = SelectFromModel(model, threshold=0.01, prefit=True)
X_selected = selector.transform(X)

print("Original Features:", X.shape[1])
print("Selected Features:", X_selected.shape[1])

```


---




## Tune the Number of Selected Features

We can tune the number of features using **cross-validation** and a **pipeline** that applies feature selection correctly on each fold.

---

### ⚙️ Steps

1. **Define the Cross-Validation Strategy**
```python
from sklearn.model_selection import RepeatedStratifiedKFold

cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
````

2. **Create a Pipeline**

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(solver='liblinear')
fs = SelectKBest(score_func=f_classif)

pipeline = Pipeline(steps=[('anova', fs), ('lr', model)])
```

3. **Define the Grid of Feature Numbers**

```python
grid = dict()
grid['anova__k'] = [i+1 for i in range(X.shape[1])]
```

4. **Run Grid Search**

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(pipeline, grid, scoring='accuracy', n_jobs=-1, cv=cv)
results = search.fit(X, y)
```

---

### 🧠 Notes

* Using a **pipeline ensures** that feature selection is applied **only on training folds** to prevent data leakage.
* The `anova__k` syntax accesses the `SelectKBest` object inside the pipeline.
* After search, `search.best_params_` gives the **optimal number of features**, and `search.best_score_` gives the corresponding accuracy.

---




# Modeling With Selected Features

```python
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

methods = {
    "ANOVA": f_classif,
    "Mutual Info": mutual_info_classif
}

for name, score_func in methods.items():
    for k in [5, 10, 15]:
        selector = SelectKBest(score_func=score_func, k=k)
        X_selected = selector.fit_transform(X, y)
        model = RandomForestClassifier()
        scores = cross_val_score(model, X_selected, y, cv=5, scoring='accuracy')
        print(f"{name}, top {k} features: mean accuracy = {scores.mean():.3f}")


```




## BorutaShap Feature Discovery

### 1️⃣ What is BorutaShap?

* **Definition:** BorutaShap is a **feature selection method** that combines the Boruta algorithm with SHAP values.
* **Purpose:**

  * Identify **relevant features** for a predictive model.
  * Works for both **classification and regression**.
  * Handles **non-linear relationships** and feature interactions.

---

### 2️⃣ When to use BorutaShap

* After initial preprocessing (imputation, encoding, scaling if needed).
* When you want a **robust feature selection** step before modeling.
* Especially useful for **high-dimensional datasets**.

---

### 3️⃣ How it works

1. Train a **tree-based model** (e.g., Random Forest, XGBoost) on your dataset.
2. Compute **SHAP values** for each feature.
3. Use Boruta logic to compare feature importance with randomized shadow features.
4. Select features that are **consistently more important than shadow features**.

---

### 4️⃣ Python usage example

```python
from borutashap import BorutaShap
from sklearn.ensemble import RandomForestRegressor

# Initialize model
rf = RandomForestRegressor(n_estimators=100, random_state=42)

# Initialize BorutaShap
Feature_Selector = BorutaShap(model=rf, importance_measure='shap', classification=False)

# Fit on training data
Feature_Selector.fit(X=X_train, y=y_train, n_trials=100, sample=False, train_or_test='train')

# Get selected features
selected_features = Feature_Selector.Subset()
print(selected_features)
```

---

### 5️⃣ Tips

* BorutaShap can be **computationally expensive** for very large datasets.
* Works best with **tree-based models**.
* Can be combined with **other selection methods** (e.g., Mutual Information) for more robust results.
* After selection, use the **selected features** for your final model training.









# More 
- the 2014 paper titled Mutual Information between Discrete and Continuous Data Set.