



#### Box–Cox transformation
to the continuous predictors in order to remove skewness.

#### Remove Multi-collinearity

## 🔹 Detecting Non-Linearity in Regression

One visual clue to understand if the relationship between predictors and the response is **not linear** is to examine the **basic diagnostic plots**, such as the **predicted-versus-residual plot**.  

- **Curvature** in the predicted-versus-residual plot is a primary indicator that the underlying relationship is not linear.  

- Quadratic, cubic, or **interactions between predictors** can be accommodated in regression by adding:

  - Quadratic terms  
  - Cubic terms  
  - Interaction terms of the original predictors  

- ⚠️ **Caution**: The larger the number of original predictors, the less practical it is to include all these terms.  

  - This approach can result in a **data matrix with more predictors than observations**, which may prevent inversion of the matrix and cause computational issues.  

Adding polynomial or interaction terms can help model non-linear relationships, but it should be done carefully, considering the dataset size and model complexity.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Example dataset
np.random.seed(0)
X = np.random.rand(100, 1) * 10
y = 2 + 0.5 * X + 0.05 * X**2 + np.random.randn(100)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Fit a simple linear regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_train)

# Plot predicted vs residuals
residuals = y_train - y_pred
plt.scatter(y_pred, residuals)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Predicted')
plt.ylabel('Residuals')
plt.title('Predicted vs Residuals')
plt.show()

# Detect non-linearity and add polynomial features
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Fit regression with polynomial features
lr_poly = LinearRegression()
lr_poly.fit(X_train_poly, y_train)
y_pred_poly = lr_poly.predict(X_train_poly)

# Plot new predicted vs residuals
residuals_poly = y_train - y_pred_poly
plt.scatter(y_pred_poly, residuals_poly)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Predicted (Poly)')
plt.ylabel('Residuals')
plt.title('Predicted vs Residuals (Polynomial Regression)')
plt.show()
```



--- 

## Robust Regression

A notable problem with multiple linear regression is that it is prone to **chasing observations that are away from the overall trend** of the majority of the data. Linear regression estimates parameters by minimizing the **sum of squared errors (SSE)**. Observations that are far from the trend of the majority of the data will have **exponentially large residuals**, causing linear regression to adjust parameters to accommodate these unusual points.

Observations that cause **significant changes in parameter estimates** are called **influential points**. The field of **robust regression** has been developed to address this problem.

### 🔹 Approaches in Robust Regression

1. **Alternative error metrics**  
   - Instead of SSE, use metrics that are **less sensitive to outliers**, such as the **sum of absolute errors (L1 loss)**.

2. **Huber Loss Function**  
   - The Huber function combines squared errors for “small” residuals and absolute differences for residuals above a threshold.  
   - This effectively **reduces the influence of outliers** while preserving sensitivity for the bulk of the data.  

### 1. Huber Regression

The **HuberRegressor** from scikit-learn uses the **Huber loss function**, which:

- Uses squared error for small residuals (like standard linear regression).
- Switches to absolute error for large residuals (reduces influence of outliers).

```python
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import numpy as np

# Standardize features (HuberRegressor benefits from scaling)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Log-transform target for RMSE (same as before)
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Initialize Huber Regression
huber = HuberRegressor(epsilon=1.35, alpha=0.0001)  # tune epsilon & alpha
huber.fit(X_train_scaled, y_train_log)

# Predictions
y_pred_huber = huber.predict(X_test_scaled)

# RMSE calculation (on log-transformed target)
rmse_huber = np.sqrt(mean_squared_error(y_test_log, y_pred_huber))
print(f"Huber RMSE: {rmse_huber:.4f}")

```
Use case: Mostly linear data with a few outliers. Good balance between OLS and absolute-error regression.

**Tunning**
```python
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Pipeline: scaling + model
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("huber", HuberRegressor(max_iter=2000))
])

# Hyperparameter grid
param_grid = {
    "huber__epsilon": [1.2, 1.35, 1.5, 1.8],
    "huber__alpha": [1e-4, 1e-3, 1e-2, 0.0001]
}

# RMSE scorer (GridSearch uses *higher is better*, so we negate it)
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Grid Search CV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1
)

grid.fit(X_train, y_train_log)

print("Best params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Final test evaluation
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)

```

### 2. RANSAC Regression
RANSAC (Random Sample Consensus) iteratively fits a model on random subsets of the data, identifying inliers and ignoring outliers.
```python
from sklearn.linear_model import RANSACRegressor, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Base estimator for RANSAC
base_huber = HuberRegressor(max_iter=2000)

# Pipeline
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("ransac", RANSACRegressor(estimator=base_huber, random_state=42))
])

# Hyperparameters to tune
param_grid = {
    "ransac__min_samples": [0.3, 0.5, 0.7, 0.9],
    "ransac__residual_threshold": [1.0, 1.5, 2.0, 2.5]
}

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Grid search CV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1
)

# Train
grid.fit(X_train, y_train_log)

print("Best Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Final Test Set
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)

```
Use case: Useful when the dataset contains many outliers and you want to automatically detect and ignore them.

### 3. Theil-Sen Estimator
The Theil-Sen estimator is a robust method for estimating linear regression coefficients. It is highly resistant to outliers and works well for small to medium-sized datasets.
```python
from sklearn.linear_model import TheilSenRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Pipeline
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("theilsen", TheilSenRegressor(random_state=42))
])

# Hyperparameter grid
param_grid = {
    "theilsen__fit_intercept": [True, False],
    "theilsen__max_subpopulation": [None, 1000, 1500, 2000]
}

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# GridSearchCV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1
)

grid.fit(X_train, y_train_log)

print("Best Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)

```
Use case: Datasets with moderate to high number of outliers. Computationally heavier than Huber.

Practical Tip: Always visualize residuals and influential points. Use robust regression when outliers are likely to distort the model.


---
---




---
---


# Partial Least Squares (PLS)

useful when:

- There are **many predictors**.
- Predictors are **highly correlated** (multicollinearity exists).
- There are **more predictors than observations**.
- Standard linear regression would be unstable or impossible.

PLS combines ideas from **principal component analysis (PCA)** and **linear regression**:

- It creates a set of **latent variables** (components) from the predictors.
- These components are chosen to **maximize the covariance** with the target variable.
- The model then regresses the target variable on these components, rather than the original predictors.

---

## 🔹 Key Features

- Reduces dimensionality while preserving predictive power.
- Handles multicollinearity effectively.
- Often used when **classic regression fails** due to highly correlated or high-dimensional data.

---
**Tips**
- Prior to performing PLS, the predictors should be centered and scaled
- By experience, the number of components retained via cross-validation using PCR is always equal to
or greater than the number of components retained by PLS.

## 1. Using PLS with Scikit-Learn

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, make_scorer
from sklearn.model_selection import GridSearchCV
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Pipeline
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("pls", PLSRegression())
])

# Grid for tuning (choose reasonable range)
n_features = X_train.shape[1]
param_grid = {
    "pls__n_components": [2, 5, 10, 20, 30, min(50, n_features)]
}

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1
)

grid.fit(X_train, y_train_log)

print("Best Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)



```


##### Variable Importance in the Projection (VIP)
VIP scores are often used to identify which predictors contribute most to the PLS model and to perform feature selection.

```python
def calculate_vip(pls, X, y):
    t = pls.x_scores_
    w = pls.x_weights_
    q = pls.y_loadings_

    p, h = w.shape  # p = n_features, h = n_components
    s = np.zeros((h,))

    # explained sum of squares per component
    for i in range(h):
        s[i] = (t[:, i] ** 2).T @ (y.values.ravel() ** 2)

    vip = np.zeros((p,))
    for j in range(p):
        weight_sum = 0
        for i in range(h):
            weight_sum += s[i] * (w[j, i] ** 2)
        vip[j] = np.sqrt(p * weight_sum / s.sum())
    return vip

# Calculate VIP scores
vip_scores = calculate_vip(pls, X_train, y_train)

# Create a DataFrame for easy inspection
vip_df = pd.DataFrame({
    'Feature': X_train.columns,
    'VIP': vip_scores
}).sort_values(by='VIP', ascending=False)

# Show top 15 important features
display(vip_df.head(15))



plt.figure(figsize=(10, 6))
sns.barplot(data=vip_df.head(15), x='VIP', y='Feature', palette='magma')
plt.title('Top 15 Features by PLS VIP Score')
plt.xlabel('VIP Score (Higher = More Important)')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()

```

| VIP Score | Importance                         |
| --------- | ---------------------------------- |
| > 1       | Important predictor (keep)         |
| ≈ 0.8–1   | Moderate importance                |
| < 0.8     | Less important (consider removing) |






# Default metric in scikit-learn KNN

In scikit-learn’s KNeighborsClassifier and KNeighborsRegressor:

```python
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Pipeline: scale + KNN
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsRegressor())
])

# Hyperparameter grid
param_grid = {
    "knn__n_neighbors": [3, 5, 7, 10, 15],
    "knn__weights": ["uniform", "distance"],
    "knn__p": [1, 2]  # 1=Manhattan, 2=Euclidean
}

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Grid search CV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1
)

# Fit
grid.fit(X_train, y_train_log)

print("Best Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Test set evaluation
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)

```
- Default distance metric: Euclidean (metric='minkowski', p=2)
- Other options:
  - Manhattan (p=1)
  - Minkowski (p any value)
  - Mahalanobis (metric='mahalanobis', VI=inv_cov_matrix)
  - Custom metrics

**How to use Mahalanobis distance**
You need to pass:

- metric='mahalanobis'

- metric_params={'VI': inv_cov_matrix} → inverse covariance matrix of features

Example:
```python
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Compute covariance matrix for Mahalanobis
cov_matrix = np.cov(X_train.T)
VI = np.linalg.pinv(cov_matrix)  # inverse of covariance matrix

# Pipeline: scale + KNN (scaler optional but keeps consistency)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsRegressor(metric='mahalanobis', metric_params={'VI': VI}))
])

# Hyperparameter grid for Mahalanobis KNN
param_grid = {
    "knn__n_neighbors": [3, 5, 7, 10],
    "knn__weights": ["uniform", "distance"]
}

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# GridSearchCV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1
)

# Fit
grid.fit(X_train, y_train_log)

print("Best Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Test evaluation
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)

```
- $VI=\sum^{-1}$ the inverse covariance matrix of your features
- Mahalanobis takes feature correlation and scale into account

**When to use Mahalanobis**
✅ Recommended if:

- Features are correlated

- Features have very different scales (though standardization + Euclidean can also help)

- You want anisotropic neighborhoods in KNN
❌ Not always necessary if:

- Features are roughly uncorrelated

- Dimensions are low

- You have very high dimensions → computing covariance can be unstable, curse of dimensionality still applies



works well.

    Mahalanobis can help if:

        You have strong correlations

        You want a more “data-adaptive” neighborhood

    For high-dimensional data (p > 50–100), even Mahalanobis doesn’t solve the curse — better to use:

        Additive models

        Trees / Random Forests

        Dimension reduction (PCA)




# Non-Linear Regression Models

## Neural Networks (NN)

Neural networks have a tendency to **over-fit** the relationship between the predictors and the response due to the **large number of regression coefficients**. To mitigate this, several techniques have been proposed:

### 🔹 Early Stopping
- The iterative algorithms used to solve the regression equations can be **prematurely halted** (Wang and Venkatesh, 1984).
- Early stopping halts the optimization procedure when an **estimate of the error rate starts to increase**, rather than waiting for a numerical tolerance indicating convergence.
- This prevents the network from fitting too closely to the training data, which can reduce generalization performance.

### 🔹 Challenges with Early Stopping
- **Estimating model error**: The apparent error rate may be overly optimistic.
- **Splitting training data**: Further partitioning to validate error can reduce the effective training set size.
- **Uncertainty in error estimates**: Small fluctuations in measured error may not indicate true overfitting.

### 🔹 Summary
Early stopping is a simple yet effective regularization technique for neural networks. It is especially useful when networks have **many parameters relative to the amount of training data**, helping prevent overfitting while maintaining predictive performance.



- Another approach to moderating over-ﬁtting is to use **weight decay**

### 🔹 Bayesian Neural Networks

There have also been several **Bayesian approaches to neural networks** (Neal, 1996):

- The Bayesian framework for neural networks **automatically incorporates regularization** and **automatic feature selection**.
- This approach is very powerful, as it provides a principled way to control overfitting and account for uncertainty in predictions.
- **Drawback**: The computational complexity is significantly higher compared to standard neural networks.

### 🔹 Self-Organizing Maps (SOM)

- A model related to neural networks is the **Self-Organizing Map (SOM)** (Kohonen, 1995).
- SOMs can be used as:
  - **Unsupervised exploratory techniques** to visualize or cluster high-dimensional data.
  - **Supervised methods** for prediction tasks (Melssen et al., 2006).
- SOMs are particularly useful for **dimensionality reduction**, visualization, and discovering hidden structures in complex datasets.



### 🔹 Model Instability in Neural Networks

- Neural networks often estimate a **large number of parameters**, which makes finding the **globally optimal solution difficult**.
- The fitted model typically finds **locally optimal parameter estimates**, meaning:
  - The algorithm converges.
  - The resulting parameters are **unlikely to be globally optimal**.
- Different locally optimal solutions can yield models that **perform nearly equivalently** but have **very different parameter values**.
- **Impact**: This model instability can hinder consistent predictions.

### 🔹 Model Averaging for Stability

- An effective solution is to **create multiple models with different initializations** and **average their predictions**:
  - Perrone & Cooper (1993)
  - Ripley (1995)
  - Tumer & Ghosh (1996)
- Benefits:
  - Produces **more stable predictions**.
  - Often leads to a **significant improvement** in neural network performance.


### 🔹 Handling High Correlation in Neural Networks

- Neural networks are often **negatively affected by highly correlated predictors** because gradients used in optimization can become unstable.
- Two main approaches to mitigate this issue:

1. **Pre-filtering Predictors**:
   - Remove predictors that are highly correlated with others.
   - Reduces redundancy in the input features.

2. **Feature Extraction**:
   - Use techniques like **Principal Component Analysis (PCA)** to transform correlated features into uncorrelated components.
   - Reduces the number of model terms to optimize, improving **computation time**.

- **Side benefit**: Both approaches lead to **simpler models** with faster training and more stable gradient updates.






## Multivariate Adaptive Regression Splines (MARS)

Multivariate Adaptive Regression Splines (MARS) is a flexible, non-parametric regression technique that can model **nonlinear relationships** and **interactions between variables**. MARS automatically selects important variables and creates piecewise linear regressions, known as **basis functions**, to approximate complex relationships.

### 🔹 Key Features

- **Handles Nonlinearity**: Splits the data at adaptive points (knots) to model nonlinear effects.
- **Captures Interactions**: Can automatically detect and include interactions between predictors.
- **Variable Selection**: Performs automatic feature selection, keeping only influential variables.
- **Interpretability**: Output is easier to interpret compared to standard neural networks or ensemble methods.

### 🔹 How MARS Works

1. **Forward Pass**:
   - Start with a constant model.
   - Iteratively add basis functions (hinge functions) that improve the fit.
   - Each function models a piecewise linear relationship with a knot at a selected value of a predictor.

2. **Backward Pass (Pruning)**:
   - Remove functions that do not significantly improve predictive performance.
   - Prevents overfitting and ensures a more parsimonious model.

### 🔹 MARS Scikit-Learn API

The `py-earth` library provides a MARS implementation in Python:

```python
from pyearth import Earth
# define the model
model = Earth(max_degree=2)  # max_degree controls interactions
# fit the model
model.fit(X_train, y_train)
# make predictions
yhat = model.predict(X_test)
# summarize model
print(model.summary())
```

🔹 When to Use MARS

- When relationships between predictors and target are nonlinear.

- When interactions between predictors may exist.

- When you want automatic feature selection and interpretability.

- For regression tasks where flexible models like neural networks or ensembles are too complex or hard to interpret.



### 🔹 Tuning Parameters for MARS

There are two key tuning parameters associated with the MARS model:

1. **Degree of Interactions (`max_degree`)**:  
   - Determines the maximum degree of interaction between predictors.  
   - For example, `max_degree=1` allows only additive effects (no interactions), while `max_degree=2` allows pairwise interactions.  

2. **Number of Retained Terms**:  
   - Controls the complexity of the model by specifying how many basis functions (terms) to keep after pruning.  
   - This can be:
     - Automatically determined using the default **pruning procedure** with Generalized Cross-Validation (GCV),
     - Explicitly set by the user, or
     - Determined using an **external resampling technique** like cross-validation to optimize predictive performance.

Proper tuning of these parameters helps balance **model flexibility** with **overfitting control**, ensuring better generalization on unseen data.

### 🔹 Advantages of MARS (Multivariate Adaptive Regression Splines)

1. **Automatic Feature Selection**:  
   - MARS inherently selects only the predictor variables that are useful in the final model.  
   - Predictors not involved in any basis function are ignored, effectively **thinning the predictor set** without needing a separate feature selection step.  
   - This is especially valuable in datasets with a **large number of predictors**.

2. **Interpretability**:  
   - Each **hinge feature** models a specific region of the predictor space with a piecewise linear function.  
   - **Additive models**: Contribution of each predictor can be understood independently.  
   - **Non-additive models** (interactions): Even with second-degree features, the hinge structure allows isolating regions with zero contribution, simplifying interpretation.  

3. **Minimal Preprocessing Required**:  
   - MARS can handle raw data without extensive preprocessing.  
   - Zero-variance predictors are automatically ignored.  
   - Correlated predictors do not drastically affect predictive performance, though interpretation may become slightly ambiguous when predictors are highly correlated.  

4. **Handles Nonlinearities Naturally**:  
   - By constructing piecewise linear basis functions, MARS can model **nonlinear relationships** between predictors and response variables efficiently.  

5. **Robustness to Redundant Predictors**:  
   - If two predictors are highly correlated, MARS may randomly choose which one to include in a feature.  
   - This does not harm predictive performance but can introduce redundancy in the model’s interpretation.  

6. **Flexibility and Scalability**:  
   - Supports both **additive and interaction terms**, allowing flexible modeling of complex relationships.  
   - Scales well to moderately high-dimensional data without extensive parameter tuning.  

**Key Takeaway**: MARS combines **automatic feature selection**, **interpretability**, and **nonlinear modeling** with minimal preprocessing, making it a practical and powerful approach for regression tasks in real-world datasets.


### 🔹 Variable Importance in MARS

One way to understand how predictors affect the MARS model is to **quantify their importance**:

1. **Track Feature Contribution**:  
   - MARS calculates the **reduction in the Root Mean Squared Error (RMSE)**—often using the **GCV (Generalized Cross-Validation) statistic**—when a new feature is added to the model.  
   - This reduction is attributed to the original predictor(s) that contributed to the new feature.

2. **Aggregate Contributions**:  
   - If a predictor contributes to multiple features, its impact can be aggregated across all features.  
   - This gives a **relative measure of predictor importance**, helping to identify which variables most strongly influence the model’s predictions.

**Key Takeaway**: Variable importance in MARS allows you to **interpret the effect of predictors quantitatively**, even in complex nonlinear or interaction models.
![](https://i.imgur.com/d74XVl0.png)





# Support Vector Machines



# Support Vector Regression (SVR)

## 🔹 Key Concepts

- **Epsilon-insensitive Tube**:  
  SVR fits a function within a tube of size `ε` around the target values. Predictions within this tube are considered correct, and only errors outside the tube contribute to the loss.

- **Support Vectors**:  
  Only the data points outside the epsilon tube (the **support vectors**) influence the regression function, making SVR robust to outliers.

- **Kernels**:  
  SVR can use kernel functions to model **nonlinear relationships**:
  - Linear
  - Polynomial
  - Radial Basis Function (RBF)
  - Sigmoid

- **Regularization Parameter (C)**:  
  Balances the **model complexity** and tolerance for deviations larger than epsilon. A higher `C` tries to fit the training data more closely, risking overfitting.

## 🔹 Advantages

- Can capture **linear and nonlinear relationships** using kernels.
- Robust to high-dimensional data.
- Only a subset of training points (support vectors) is used, making it efficient for prediction.

## 🔹 Disadvantages

- Sensitive to the choice of hyperparameters (`C`, `ε`, kernel parameters).
- Can be computationally expensive for very large datasets.
- Harder to interpret compared to linear regression.

## 🔹 Example Using Scikit-Learn

```python
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Pipeline: scale + SVR
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svr", SVR())
])

# Hyperparameter grid for tuning
param_grid = {
    "svr__C": [0.1, 1, 10, 100],
    "svr__epsilon": [0.05, 0.1, 0.2],
    "svr__gamma": ["scale", "auto"]
}

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Grid search with 5-fold CV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1
)

# Fit SVR model
grid.fit(X_train, y_train_log)

print("Best Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)

```
Tip: Scaling the input features is crucial for SVR, especially with RBF or polynomial kernels, because SVR is sensitive to the magnitude of input variables.


## 🔹 Choosing the Kernel Function

The choice of kernel function in SVR depends on the nature of the problem:

- **Radial Basis Function (RBF)**:  
  Very effective in most cases and capable of modeling nonlinear relationships.

- **Linear**:  
  Preferred when the underlying relationship between predictors and the target is close to linear.

- **Polynomial**:  
  Useful when the relationship is known to follow a polynomial form.

- **Sigmoid**:  
  Less common, sometimes used in specialized cases.

### 🔹 Kernel Parameters and Tuning

- Some kernels have extra parameters that must be tuned:
  - **Polynomial kernel**: the polynomial degree.
  - **RBF kernel**: the scale parameter `σ` (gamma in scikit-learn).

- Caputo et al. (2002) proposed a heuristic for estimating the RBF parameter:
  1. Compute the squared Euclidean distances between all pairs of training points: `||x - x'||²`.
  2. Calculate the **10th and 90th percentiles** of these distances.
  3. Use the **midpoint** between these percentiles as a reasonable estimate for `σ`.

- These parameters, along with the regularization cost `C` and the epsilon tube `ε`, form the main **tuning parameters** for SVR.

### 🔹 Practical Tip

Instead of performing an exhaustive grid search, this heuristic can provide a **good starting point** for σ in the RBF kernel, which can then be refined using cross-validation.



### 🔹 Cost Parameter in SVR

The **cost parameter (C)** is the main tool for controlling the complexity of an SVR model:

- **High cost (C large)**:  
  The model becomes very flexible and tries to minimize all errors, increasing the risk of overfitting.

- **Low cost (C small)**:  
  The model is more rigid, less sensitive to errors, which reduces overfitting but increases the risk of underfitting.

- **Relation to epsilon (ε)**:  
  While one could tune the model over the size of the epsilon-insensitive tube (ε), there is a strong relationship between ε and C.  
  In practice, **tuning C usually provides more flexibility**, so a common approach is to fix a reasonable value for ε and optimize the other kernel parameters along with C.

**Tunning**:

```python
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Scale + SVR pipeline
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svr", SVR())
])

# Heuristic for RBF gamma: midpoint between 10th and 90th percentile of squared distances
from sklearn.metrics.pairwise import euclidean_distances

dists = euclidean_distances(X_train, X_train)
dists_squared = dists ** 2
gamma_rbf_guess = 1 / np.median(dists_squared)  # rough estimate (can refine)

# Hyperparameter grid
param_grid = [
    {
        "svr__kernel": ["linear"],
        "svr__C": [0.1, 1, 10, 100],
        "svr__epsilon": [0.05, 0.1, 0.2]
    },
    {
        "svr__kernel": ["rbf"],
        "svr__C": [1, 10, 100],
        "svr__epsilon": [0.05, 0.1],
        "svr__gamma": [gamma_rbf_guess / 2, gamma_rbf_guess, gamma_rbf_guess * 2]
    },
    {
        "svr__kernel": ["poly"],
        "svr__C": [1, 10],
        "svr__epsilon": [0.05, 0.1],
        "svr__degree": [2, 3, 4],
        "svr__gamma": ["scale", "auto"]
    },
    {
        "svr__kernel": ["sigmoid"],
        "svr__C": [1, 10],
        "svr__epsilon": [0.05, 0.1],
        "svr__gamma": ["scale", "auto"]
    }
]

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Grid search
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1
)

# Fit SVR
grid.fit(X_train, y_train_log)

# Best parameters
print("Best SVR Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)

```



### 🔹 Relevance Vector Machine (RVM)

The **Relevance Vector Machine (Tipping, 2001)** is a Bayesian analog of the Support Vector Machine (SVM):

- Each parameter (α) in the model has an associated **prior distribution**.
- The selection of **relevance vectors** is determined using the **posterior distribution**.
- If the posterior for a given parameter is highly concentrated around zero, that sample is **not used** in the prediction equation.
- Typically, an RVM uses **fewer relevance vectors** than the number of support vectors in an equivalent SVM, making the model more **sparse** and interpretable.


# KNN
### 🔹 k-Nearest Neighbors (k-NN)

The **k-Nearest Neighbors (k-NN)** algorithm is a **non-parametric**, instance-based learning method used for both classification and regression:

- **Principle:** Predict the output for a new sample based on the outputs of its k nearest neighbors in the training dataset.
- **Distance Metric:** Common choices include Euclidean distance, Manhattan distance, or Minkowski distance. The choice of distance metric affects performance.
- **Tuning Parameters:**
  - **k (number of neighbors):** Small k can lead to high variance (overfitting), large k can lead to high bias (underfitting).
  - **Distance weighting:** Neighbors can be weighted equally or based on distance (closer neighbors have more influence).
- **Strengths:**
  - Simple to understand and implement.
  - No assumption about the functional form of the relationship between predictors and response.
- **Weaknesses:**
  - Can be computationally expensive for large datasets.
  - Sensitive to irrelevant features and feature scaling, so preprocessing (like normalization or standardization) is recommended.
- **Applications:** Classification tasks, regression tasks, recommendation systems, anomaly detection.

**Example in Python:**
```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# define pipeline with scaling and k-NN
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier(n_neighbors=5, weights='distance'))
])

# fit model
pipeline.fit(X_train, y_train)

# make predictions
y_pred = pipeline.predict(X_test)
```

Many other distance metrics exist beyond the standard Euclidean and Manhattan distances, such as:

- **Tanimoto distance:** Commonly used in computational chemistry when molecules are described using binary fingerprints.  
- **Hamming distance:** Measures the number of positions at which two sequences differ; useful for categorical or binary data.  
- **Cosine distance:** Measures the cosine of the angle between two vectors; often used in text mining and high-dimensional sparse data.

The choice of distance metric should match the type of predictors and the scientific context, as it can significantly affect k-NN performance.


The KNN method can have poor predictive performance when local predictor structure is not relevant to the response. Irrelevant or noisy predictors are one culprit, as they can cause similar samples to be driven away from each other in the predictor space.  

Key approaches to enhance KNN performance include:

1. **Pre-processing:** Remove irrelevant or noise-laden predictors to ensure the predictor space better reflects the response structure.  
2. **Distance weighting:** Weight the neighbors’ contributions to the prediction of a new sample based on their distance. Closer neighbors contribute more to the predicted response, while farther neighbors contribute less.  

These strategies help KNN focus on meaningful local patterns and improve its predictive accuracy.




#  🌳 Regression Trees


Regression Trees are supervised learning models that predict a **continuous numeric value**.  
The algorithm works by **recursively splitting** the data into smaller and more homogeneous regions
based on predictor values.

Each split is chosen to **minimize the prediction error** (commonly the mean squared error — MSE),
and each terminal node (leaf) contains a **constant prediction**, usually the average of the target
values in that node.

---

### ✨ Key Concepts

| Concept | Description |
|--------|-------------|
| **Recursive Partitioning** | The feature space is divided into rectangular regions by selecting the best features and thresholds. |
| **Greedy Splitting** | Splits are chosen locally to reduce error as much as possible at each step — no backtracking. |
| **Leaves / Terminal Nodes** | Final segments that output the prediction value. |
| **Interpretability** | Trees are easy to visualize and explain — rule-based decisions. |

---

### ⚠️ Limitations

Regression trees are **high-variance** models — small changes in the dataset can lead to **very different trees**.
They also tend to **overfit** the training data unless properly controlled.

---

### 🧰 Regularization Techniques

| Method | Benefit |
|--------|---------|
| **Pre-pruning (min samples split, max depth)** | Stops tree from growing too complex |
| **Post-pruning (cost-complexity pruning)** | Removes branches that do not improve generalization |
| **Resampling (CV)** | Helps select the best tree size |

---

### 🔍 Measuring Split Quality

The most common metric:

\[
\text{MSE} = \sum_{i=1}^{N}(y_i - \hat{y})^2
\]

The algorithm chooses splits that **minimize MSE** across child nodes.

---

### 🧪 Scikit-Learn Example

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# prepare dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# define the model with pruning
model = DecisionTreeRegressor(max_depth=5)
model.fit(X_train, y_train)

# evaluate
preds = model.predict(X_test)
print('MSE:', mean_squared_error(y_test, preds))
```
**🌟 When Regression Trees Work Best**

- When relationships between predictors and target are nonlinear

- Data contains interactions between features

- You need a highly interpretable model

- There are different local patterns in different regions of predictor space


### 🌲 Optimal Tree Selection — Cost-Complexity Pruning (cp)

Trees are grown large initially to avoid missing important structure.  
Then a sequence of subtrees is created using **cost-complexity pruning**,  
controlled by the complexity parameter:

\[
\text{Cost}(T) = \text{SSE}(T) + cp \times |T|
\]

Where:  
- **SSE(T)** → error of the tree  
- **|T|** → number of terminal nodes  
- **cp** → penalty for tree complexity

A range of cp values creates a set of pruned trees.

---

### 🔍 Choosing the Best Tree: Cross-Validation + 1-SE Rule

Because SSE varies across different samples, **cross-validation** is used to estimate the
true error for each cp value.

From Breiman et al. (1984):

- Find the tree with the **minimum CV error**
- Compute **standard error** of the CV estimate
- Select the **smallest tree** whose error is within **1 standard error** of that minimum

This is known as the:

> **One-Standard-Error Rule**  
> → Prefer the simplest tree with nearly optimal performance

This leads to:
✔ Better generalization  
✔ Less variance  
✔ More interpretability

---

### 🧪 Scikit-Learn cp-equivalent

In scikit-learn, **`ccp_alpha`** plays the same role as cp:

```python
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

params = {"ccp_alpha": [0.0, 0.001, 0.01, 0.1]}

model = GridSearchCV(
    DecisionTreeRegressor(random_state=1),
    params,
    scoring="neg_mean_squared_error",
    cv=5
)
model.fit(X, y)
print(model.best_params_)
```



## Partial Least Squares (PLS) Logistic Regression

Partial Least Squares (PLS) regression can be extended to classification problems, including **logistic regression**, to handle datasets with:

- Highly correlated predictors
- Many predictors relative to the number of observations
- Multicollinearity issues

PLS finds latent components that maximize covariance between predictors and the response, then uses these components as input to a logistic regression model. This approach can improve stability and predictive performance in high-dimensional settings.

### Key Points

- PLS components reduce the predictor space before fitting the logistic regression.
- Useful when standard logistic regression fails due to multicollinearity or too many predictors.
- Can be combined with **cross-validation** to select the optimal number of PLS components.

### Scikit-Learn Example

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# define PLS logistic regression pipeline
pls = PLSRegression(n_components=5)
logreg = LogisticRegression()
model = Pipeline(steps=[('pls', pls), ('logreg', logreg)])
```
# fit model
model.fit(X_train, y_train)

# make predictions
y_pred = model.predict(X_test)




# Model concerns
## Model Concerns for Linear Regression

Linear regression is popular for its interpretability, but several assumptions must be considered to ensure valid results:

1. **Linear Relationship**  
   Linear regression assumes a linear relationship between predictors and the response variable.  
   - Non-linear relationships can be addressed by applying transformations to the predictors or the response.  
   - Example: Log-transforming a skewed target variable (e.g., house sale price) can help achieve a near-linear relationship with predictors like year built.


2. **Constant Variance (Homoscedasticity)**  
   Linear regression assumes that the variance of the residuals is constant across all levels of the predictors.  
   - If this assumption is violated, p-values and confidence intervals may be invalid.  
   - Non-constant variance can often be addressed by transforming variables or including additional predictors.  
   - Example: A cone-shaped residual vs. predicted plot indicates heteroscedasticity, whereas a more uniform spread suggests near-constant variance.


### Transforming Response Variables for Parametric Models

Parametric models, such as **regularized regression (Ridge, Lasso, ElasticNet)**, are sensitive to skewed response values.  

- Transforming the response variable (e.g., using a log or square root transformation) can often improve predictive performance.
- This helps stabilize variance and improve model interpretability.
- Always consider inverting the transformation when making predictions for reporting or evaluation purposes.
- u can try also adding interection features







# BayesianRidge Essentials for Competitions

## Type
Linear regression with Bayesian regularization (like Ridge regression).

## Use case
- Good for linear relationships.  
- Performs well on small to medium datasets.  
- Handles collinear features robustly.

## Speed
Fast for small/medium data; slightly slower than plain LinearRegression.

## Strengths
- Prevents overfitting automatically.  
- Gives uncertainty/confidence estimates (optional).  
- Works cleanly in scikit-learn pipelines.

## Weaknesses
- Not ideal for nonlinear/complex datasets.  
- Won’t beat tree-based models or ensembles on complex features.

## Metrics
Use **R²** or **MSE** for evaluation (regression).

## Competition strategy
- Use as a **baseline** or **secondary model**.  
- Combine with more powerful models (RandomForest, XGBoost) for best performance.  
- Quick to test new features in your ML pipeline.
```python
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Pipeline: Scaling + Bayesian Ridge
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("bayes", BayesianRidge())
])

# Hyperparameter grid: alpha_1 and alpha_2 (priors) can be tuned
param_grid = {
    "bayes__alpha_1": [1e-6, 1e-5, 1e-4],
    "bayes__alpha_2": [1e-6, 1e-5, 1e-4],
    "bayes__lambda_1": [1e-6, 1e-5, 1e-4],
    "bayes__lambda_2": [1e-6, 1e-5, 1e-4]
}

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# GridSearchCV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1,
    refit=True
)

# Fit
grid.fit(X_train, y_train_log)

print("Best Hyperparameters:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)
```


# Gaussian Process Regression (GPR) Essentials for Competitions

## Type
Non-parametric, probabilistic regression model using kernels.

## Use case
- Captures **complex nonlinear relationships**.  
- Performs well on **small to medium datasets**.  
- Provides **uncertainty estimates** for predictions.  

## Speed
- **Slow** for large datasets (O(n³) complexity).  
- Best for datasets with **a few thousand samples or less**.

## Strengths
- Flexible and powerful for **nonlinear regression**.  
- Gives **prediction uncertainty** (confidence intervals).  
- Works well with **kernel tricks** for customized similarity measures.

## Weaknesses
- Poor scaling to large datasets.  
- Requires **careful kernel selection and tuning**.  
- Slower than tree-based models or linear models for large data.

## Metrics
Use **R²**, **MSE**, or **MAE** for regression evaluation.

## Competition strategy
- Use as a **baseline for nonlinear relationships** on small datasets.  
- Combine with faster models (RandomForest, XGBoost) for larger datasets.  
- Useful for **uncertainty-aware predictions**.  
- Kernel selection (RBF, Matern, DotProduct) can significantly affect performance.

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Pipeline: Scaling + Gaussian Process Regression
pipe = Pipeline([
    ("gpr", GaussianProcessRegressor(random_state=42, normalize_y=True))
])

# Kernel options for GPR
kernels = [
    C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1, noise_level_bounds=(1e-5, 1e1)),
    C(1.0, (1e-3, 1e3)) * RBF(length_scale=5.0) + WhiteKernel(noise_level=0.1),
]

# Hyperparameter grid
param_grid = {
    "gpr__kernel": kernels,
    "gpr__alpha": [1e-10, 1e-5, 1e-2]  # small nugget for numerical stability
}

# GridSearchCV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=3,        # GPR is slow; keep CV folds small
    n_jobs=-1,
    refit=True
)

# Fit
grid.fit(X_train_scaled, y_train_log)

print("Best Hyperparameters:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test_scaled)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)
```




# Gaussian Processes (GPs) with Automatic Relevance Determination (ARD)

**Purpose:**

* Gaussian Processes are **non-parametric Bayesian models** useful for regression and uncertainty estimation.
* **ARD (Automatic Relevance Determination)** allows the GP to automatically identify **important features** by assigning different length scales to each feature.
* Useful for **feature selection**, small-to-medium datasets, and competitions where uncertainty matters.

**Key Concepts:**

* Kernel function: Determines similarity between points (e.g., RBF, Matern).
* ARD: Each input dimension has its **own length scale**, enabling the model to shrink irrelevant features.
* Provides **prediction mean** and **variance**, helpful for risk-aware decisions.

**Basic Implementation (Python / scikit-learn):**

```python
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# -----------------------------
# Target (numeric-only)
# -----------------------------
y_train_val = y_train.squeeze()
y_test_val = y_test.squeeze()

# -----------------------------
# Kernel with ARD
# -----------------------------
# RBF kernel with a separate length-scale per feature
n_features = X_train_final.shape[1]
kernel = C(1.0, (1e-2, 1e3)) * RBF(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e3)) \
         + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-5, 1e5))

# -----------------------------
# K-Fold CV
# -----------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold_rmse = []
models = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_final)):
    print(f"\n===== Fold {fold+1} =====")
    X_tr, X_val = X_train_final.iloc[train_idx], X_train_final.iloc[val_idx]
    y_tr, y_val = y_train_val.iloc[train_idx], y_train_val.iloc[val_idx]

    # Gaussian Process Regressor
    gpr = GaussianProcessRegressor(kernel=kernel,
                                   n_restarts_optimizer=5,
                                   normalize_y=True,
                                   random_state=42)
    gpr.fit(X_tr, y_tr)
    models.append(gpr)

    preds_val = gpr.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds_val))
    fold_rmse.append(rmse)
    print(f"Fold RMSE: {rmse:.4f}")

print("\nAverage CV RMSE:", np.mean(fold_rmse))

# -----------------------------
# Predict test set using average of fold models
# -----------------------------
test_pred = np.mean([m.predict(X_test_final) for m in models], axis=0)

# Original-scale RMSE
test_rmse_orig = np.sqrt(mean_squared_error(y_test_val, test_pred))
print("Test RMSE (original scale):", test_rmse_orig)

# Log-scale RMSE
test_pred_log = np.log1p(test_pred)
y_test_log = np.log1p(y_test_val)
test_rmse_log = np.sqrt(mean_squared_error(y_test_log, test_pred_log))
print("Test RMSE (log scale):", test_rmse_log)
```

**Competition Tips:**

* **Scale features** before using GP.
* ARD automatically reduces the weight of irrelevant features.
* Works best on **smaller datasets** (1000s of rows); large datasets require **approximate GP methods**.
* Combine with **log transforms** or other preprocessing for skewed targets.
* Use **GP variance predictions** for **stacking/blending** in competitions.


Recommendation

- For small numeric datasets: Yes, GPs with ARD can give competitive CV RMSE.

- For medium to large datasets (>10k rows): Use GPs only if you sample the data or use sparse/approximated GP methods.

- For leaderboard optimization: Combine GPs as a fold-level ensemble with XGBoost / LightGBM for best performance.

- Use log-transform of target if skewed to further improve RMSE.



# Quantile Regression (QR) Essentials for Competitions

## 1️⃣ What is Quantile Regression?
- QR estimates **conditional quantiles** (e.g., median, 25th percentile) of the target variable, not just the mean.  
- Extends linear regression to **model different points of the distribution**.  
- Useful when **distribution of residuals is skewed or heteroscedastic**.  

## 2️⃣ Use case
- Predict **median or other quantiles** instead of mean.  
- Useful when **outliers or skewed distributions** exist.  
- Moderate-sized datasets.  

## 3️⃣ Strengths
- Robust to **outliers**.  
- Can model **different parts of the target distribution** (not just average).  
- Works well with **linear relationships**.  

## 4️⃣ Weaknesses
- Linear model → may not capture complex nonlinear patterns.  
- Slower than ordinary least squares if you compute multiple quantiles.  
- Not commonly a top-performing model in standard competitions where **accuracy of mean prediction is primary**.  

## 5️⃣ Metrics
- Regression → **pinball loss** (quantile loss), **MAE**, **R²**.  

## 6️⃣ Competition strategy
- Use for **robust regression when outliers/skewed targets are important**.  
- Can complement standard regression models (e.g., BayesianRidge, RandomForest).  
- Not typically used for **pure predictive accuracy**; more useful for **risk-sensitive predictions**.  

### TL;DR
- ✅ Robust regression for outliers or skewed targets.  
- ✅ Can predict different quantiles, not just mean.  
- ❌ Linear → limited for nonlinear data.  
- ⚡ Mainly for **robust / distribution-aware regression** in competitions.


```python
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log  = np.log1p(y_test)

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Pipeline: Scaling + Quantile Regression
pipe = Pipeline([
    ("qr", QuantileRegressor(quantile=0.5, solver='highs'))  # median regression
])

# Hyperparameter grid
param_grid = {
    "qr__alpha": [0.0, 0.01, 0.1, 1.0],  # regularization strength
    "qr__quantile": [0.25, 0.5, 0.75]    # predict 25%, median, 75%
}

# GridSearchCV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1,
    refit=True
)

# Fit
grid.fit(X_train_scaled, y_train_log)

print("Best Hyperparameters:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test_scaled)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)
```



# Tweedie Regression Essentials for Competitions

## 1️⃣ What is Tweedie Regression?
- Tweedie Regression is a **generalized linear model (GLM)** for **non-negative continuous data**.  
- It models targets that follow a **Tweedie distribution**, which includes:  
  - **Normal** (p=0)  
  - **Poisson** (p=1)  
  - **Gamma** (p=2)  
  - **Compound Poisson-Gamma** (1 < p < 2)  

- Useful for data with **mass at zero and continuous positive values**, common in insurance, claims, or skewed data.  

## 2️⃣ Use case
- Predict **positive continuous variables** with **many zeros**.  
- Small to medium datasets.  
- Situations with **heteroscedasticity** (variance depends on mean).  

## 3️⃣ Strengths
- Handles **zero-inflated and skewed targets**.  
- Flexible through the **power parameter (p)**.  
- Works with **GLM pipelines** in scikit-learn.  

## 4️⃣ Weaknesses
- Assumes **Tweedie distribution**; performance drops if data doesn’t match.  
- Linear model → limited for highly nonlinear patterns.  
- Needs **tuning of the power parameter (p)** for best results.  

## 5️⃣ Metrics
- Regression → **R²**, **MSE**, **Mean Tweedie Deviance**.  

## 6️⃣ Competition strategy
- Use for **skewed, positive data**, especially with many zeros.  
- Combine with **tree-based or ensemble models** for complex nonlinear relationships.  
- Good as a **baseline**

```python
from sklearn.linear_model import TweedieRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log  = np.log1p(y_test)

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Pipeline: Scaling + Tweedie Regression
pipe = Pipeline([
    ("scaler", StandardScaler()),        # optional scaling
    ("tweedie", TweedieRegressor(max_iter=1000))  # Tweedie Regressor
])

# Hyperparameter grid
param_grid = {
    "tweedie__power": [0, 1, 1.5, 2],  # 0=Normal, 1=Poisson, 1.5=compound, 2=Gamma
    "tweedie__alpha": [0.0, 0.01, 0.1, 1.0]  # L2 regularization
}

# GridSearchCV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1,
    refit=True
)

# Fit
grid.fit(X_train, y_train_log)

print("Best Hyperparameters:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)
```

# Kernel Ridge Regression (KRR) Essentials for Competitions

## 1️⃣ What is Kernel Ridge Regression?
- KRR combines **Ridge Regression** (linear regression with L2 regularization) with **kernel methods**.  
- Allows modeling **nonlinear relationships** by mapping input features into a higher-dimensional space using kernels (RBF, polynomial, etc.).  

---

## 2️⃣ Use case
- Regression tasks with **nonlinear patterns**.  
- Small to medium datasets (kernel methods scale poorly with large data).  
- When you want **regularized nonlinear regression**.  

---

## 3️⃣ Strengths
- Captures **nonlinear relationships** without explicitly designing features.  
- Regularization reduces **overfitting**.  
- Flexible due to choice of **kernel functions**.  

---

## 4️⃣ Weaknesses
- **Computationally expensive** for large datasets (O(n³) complexity).  
- Choice of kernel and hyperparameters is critical.  
- Performance often **below ensembles** (RandomForest, XGBoost) on complex tabular data.  

---

## 5️⃣ Metrics
- Regression → **R², MSE, MAE**  

---

## 6️⃣ Competition strategy
- Use as a **nonlinear baseline** for small datasets.  
- Combine with **feature engineering or ensembles** to improve performance.  
- Rarely the top performer for **leaderboard accuracy** on large or high-dimensional datasets.  

### TL;DR
- ✅ Nonlinear regression with regularization.  
- ✅ Flexible via kernels.  
- ❌ Slow for large datasets; sensitive to kernel choice.  
- ⚡ Mainly for **small datasets or nonlinear baseline modeling** in competitions.
```python
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log  = np.log1p(y_test)

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Pipeline: scaling + kernel ridge regression
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("krr", KernelRidge())
])

# Hyperparameter grid
param_grid = {
    "krr__alpha": [1e-2, 1e-1, 1, 10],            # regularization
    "krr__kernel": ["linear", "polynomial", "rbf"], 
    "krr__degree": [2, 3, 4],                     # only for polynomial kernel
    "krr__gamma": [0.01, 0.1, 1, 10]             # only for rbf/poly kernel
}

# GridSearchCV
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1,
    refit=True
)

# Fit
grid.fit(X_train, y_train_log)

print("Best Hyperparameters:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)
```
# Automatic Relevance Determination (ARD) Regression — Competition Essentials

## 1️⃣ What is ARD Regression?
- A **Bayesian linear regression** method that assigns an **individual relevance weight** to each feature.
- Similar to BayesianRidge, but ARD **drives irrelevant features’ weights toward zero**.
- Produces a **sparse linear model** (automatically selects important features).

---

## 2️⃣ Use Case
- Best for:
  - **High-dimensional data** where many features are irrelevant.
  - Situations where you want **automatic feature pruning**.
  - Linear or near-linear relationships.
- Works well in pipelines with scaling (e.g., `StandardScaler`).

---

## 3️⃣ Strengths
- Automatically performs **feature selection** through Bayesian shrinkage.
- More flexible than Ridge/BayesianRidge.
- Helps reduce overfitting on noisy data.
- Produces interpretable feature weights.

---

## 4️⃣ Weaknesses
- **Slower** than BayesianRidge.
- Still a **linear model** → won't match tree-based models on complex datasets.
- Struggles with **highly nonlinear patterns**.

---

## 5️⃣ Metrics
- Standard regression: **MSE, RMSE, MAE, R²**.

---

## 6️⃣ Competition Strategy
- Useful as:
  - ✔ A **sparse linear baseline**  
  - ✔ A fast model to test feature engineering changes  
  - ✔ A way to identify **most relevant features**

- But:
  - ❌ Rarely a leaderboard winner  
  - ❌ Not good for nonlinear tabular problems compared to LightGBM, CatBoost, etc.

---

### TL;DR
- **ARD Regression = Bayesian linear model with automatic feature selection.**  
- Great for *understanding feature relevance* and building *fast baselines*.  
- Not a top performer for pure accuracy in most competitions.

```python
from sklearn.linear_model import ARDRegression
from sklearn.metrics import mean_squared_error
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log  = np.log1p(y_test)

# ARD Regression model
ard = ARDRegression(
    #n_iter=300,            # more iterations for convergence
    tol=1e-4,
    alpha_1=1e-6,
    alpha_2=1e-6,
    lambda_1=1e-6,
    lambda_2=1e-6,
    threshold_lambda=1e4,  # encourages sparsity
)

# Fit
ard.fit(X_train_scaled, y_train_log)

# Predict
y_pred_train = ard.predict(X_train_scaled)
y_pred_test  = ard.predict(X_test_scaled)

# RMSE
train_rmse = np.sqrt(mean_squared_error(y_train_log, y_pred_train))
test_rmse  = np.sqrt(mean_squared_error(y_test_log, y_pred_test))

print("=== Automatic Relevance Determination (ARD) Regression ===")
print(f"Train RMSE: {train_rmse:.5f}")
print(f"Test RMSE : {test_rmse:.5f}")
```



# Least Angle Regression (LARS)
### Competition strategy
Worth adding only if your dataset is high-dimensional and mostly linear.

Acts as a baseline or quick feature selector.

For general performance on small/medium tabular datasets, RandomForest, XGBoost, or BayesianRidge usually perform better.

Combine with other models in ensembles for robustness.

### TL;DR
✅ Useful for many features / sparse data.

✅ Good for linear baseline and feature selection.

❌ Not likely to beat ensembles or nonlinear models in predictive accuracy.

⚡ Add it only if your dataset is high-dimensional or you specifically need sparse linear models.






# Neural Network Regression (MLPRegressor) — Competition Essentials

## 1️⃣ What is MLPRegressor?
- A **feed-forward neural network** implementation in scikit-learn.  
- Supports **one or more hidden layers** with various activation functions.  
- Uses **backpropagation** with optimizers like Adam or LBFGS.

---

## 2️⃣ Use Case
- Works well when:
  - The dataset has **nonlinear structure**.
  - You want something stronger than linear models but lighter than deep learning.
  - Data is **scaled** (MLPs require normalization).

- Best for **medium-sized tabular datasets**.

---

## 3️⃣ Strengths
- Can model **nonlinear relationships**.
- Flexible architecture (hidden layers, neurons, activations).
- Often outperforms simple linear models.
- Fast to train on small/medium data.

---

## 4️⃣ Weaknesses
- **Very sensitive to scaling** → always use `StandardScaler`.
- Hard to tune: learning rate, layers, neurons, activation.
- Can overfit without regularization (`alpha`, early stopping).
- Usually **weaker than tree-based ensembles** (XGBoost, LightGBM, CatBoost) on competitive tabular data.

---

## 5️⃣ Metrics
- Regression → **MSE, RMSE, MAE, R²**

---

## 6️⃣ Competition Strategy
- Use it as:
  - ✔ A **nonlinear baseline**  
  - ✔ Quick model to test feature engineering impact  
  - ✔ Part of a **stacking/ensemble** (works well as a meta-model)

- Not recommended as:
  - ❌ Main model for leaderboard competition (tree models usually win)
  - ❌ Large datasets (training becomes slow and unstable)

---

### TL;DR
- **MLPRegressor = simple neural network for tabular regression.**  
- Good nonlinear baseline, but rarely top competition accuracy.  
- Always scale data and tune carefully.

```python
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log  = np.log1p(y_test)

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Base MLP model
mlp = MLPRegressor(
    max_iter=5000,
    random_state=42
)

# Hyperparameter grid
param_grid = {
    "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
    "activation": ["relu", "tanh"],
    "alpha": [1e-5, 1e-4, 1e-3],
    "learning_rate_init": [0.001, 0.01],
}

# GridSearchCV
grid = GridSearchCV(
    mlp,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1
)

# Fit
grid.fit(X_train, y_train_log)

print("Best Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Test evaluation
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)
```

# Poisson Regression — Competition Essentials

## 1️⃣ What is Poisson Regression?
- A **Generalized Linear Model (GLM)** for predicting **count data**.
- Uses a **log link function** so predictions are always ≥ 0.
- Assumes the target variable follows a **Poisson distribution**.

---

## 2️⃣ Use Case
Use Poisson Regression when your target is:

- A **count** (0, 1, 2, 3, …)  
- Events per time/space (e.g., number of calls, clicks, accidents)  
- **Non-negative integers**  
- Roughly linear on log-scale  

---

## 3️⃣ Strengths
- Predicts **non-negative integer-like values naturally**.  
- Robust and interpretable.  
- Works well on **sparse** or **moderately sized** datasets.  
- Handles skewed count data better than linear regression.

---

## 4️⃣ Weaknesses
- Assumes **mean ≈ variance** (Poisson property).  
  - Often violated → use **Negative Binomial** or **Tweedie** instead.
- Linear on the **log scale**, so cannot model complex nonlinear relationships.
- Rarely wins accuracy-focused ML competitions.

---

## 5️⃣ Metrics
- For counts: **Poisson Deviance**, **MAE**, **RMSE**  
- Standard regression metrics if needed.

---

## 6️⃣ Competition Strategy
- Use Poisson Regression when:
  - ✔ The target is a **count**.  
  - ✔ You want a simple, interpretable model.  
  - ✔ You need a good baseline for count prediction.

- Avoid when:
  - ❌ The target is continuous.  
  - ❌ The dataset has nonlinear patterns.  
  - ❌ Competing against tree models (usually outperform Poisson easily).

---

### TL;DR
- **Poisson Regression = GLM for count targets.**  
- Good for clean count data, but not a leaderboard model.  
- Best as a baseline or sanity-check model.

```python
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# ========== Target ==========
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# ========== Pipeline ==========
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("poisson", PoissonRegressor(max_iter=5000))
])

# ========== Hyperparameters ==========
param_grid = {
    "poisson__alpha": np.logspace(-4, 1, 10),     # regularization
    "poisson__fit_intercept": [True, False]
}

# ========== RMSE scorer ==========
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# ========== GridSearch ==========
grid = GridSearchCV(
    pipe,
    param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1
)

# ⚠️ FIT ON RAW y, NOT LOG
grid.fit(X_train, y_train)

print("Best Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# ========== Evaluate ==========
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, np.log1p(y_pred_test)))

print("Test RMSE:", test_rmse)

```

## Spline regression



```python
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target if needed
y_train_log = np.log1p(y_train)
y_test_log  = np.log1p(y_test)

# RMSE scorer
rmse_scorer = make_scorer(lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
                           greater_is_better=False)

# Pipeline: Spline transformation + Linear Regression
pipe = Pipeline([
    ("spline", SplineTransformer()),
    ("lr", LinearRegression())
])

# Hyperparameter grid
param_grid = {
    "spline__degree": [3],           # cubic spline
    "spline__n_knots": [5, 10, 15], # number of knots
    "spline__include_bias": [False] # don't include constant term
}

# Grid search
grid = GridSearchCV(pipe, param_grid, scoring=rmse_scorer, cv=5, n_jobs=-1)
grid.fit(X_train, y_train_log)

print("Best Spline Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)
```


## SGDRegressor
```python
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, make_scorer
import numpy as np

# Log-transform target
y_train_log = np.log1p(y_train)
y_test_log  = np.log1p(y_test)

# RMSE scorer
rmse_scorer = make_scorer(
    lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)),
    greater_is_better=False
)

# Pipeline: Scaling + SGD Regressor
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("sgd", SGDRegressor(max_iter=5000, tol=1e-3, random_state=42))
])

# Hyperparameter grid
param_grid = {
    "sgd__alpha": [1e-4, 1e-3, 1e-2],        # Regularization strength
    "sgd__learning_rate": ["constant", "invscaling", "adaptive"],
    "sgd__eta0": [0.01, 0.1, 0.5],           # Initial learning rate
    "sgd__loss": ["squared_error", "huber"]  # Loss function
}

# GridSearchCV
grid = GridSearchCV(pipe, param_grid, scoring=rmse_scorer, cv=5, n_jobs=-1)
grid.fit(X_train, y_train_log)

print("Best SGDRegressor Params:", grid.best_params_)
print("Best CV RMSE:", -grid.best_score_)

# Evaluate on test set
y_pred_test = grid.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test_log, y_pred_test))
print("Test RMSE:", test_rmse)

```



# GAMs with Shape Constraints

**Purpose:**

* **Generalized Additive Models (GAMs)** model the target as a **sum of smooth functions** of features.
* Shape constraints allow **monotonicity**, **convexity**, or other domain-specific restrictions.
* Useful when you have **prior knowledge** about feature-target relationships.

**Key Concepts:**

* Additive decomposition: target = f1(x1) + f2(x2) + ... + fn(xn)
* Shape constraints: enforce **monotone increase/decrease** or **convex/concave** behavior.
* Handles **non-linear relationships** while retaining interpretability.

**Implementation (Python / pygam):**

```python
from pygam import LinearGAM, s, f
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import numpy as np

# -----------------------------
# Target
# -----------------------------
y_train_val = y_train.squeeze()
y_test_val = y_test.squeeze()

X_train_np = X_train_final.to_numpy()
X_test_np = X_test_final.to_numpy()

# -----------------------------
# K-Fold CV
# -----------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold_rmse = []

# Define monotone constraints per feature
# 1 = increasing, -1 = decreasing, 0 = no constraint
# Example: all features monotone increasing
constraints = [1] * X_train_final.shape[1]

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_np)):
    print(f"\n===== Fold {fold+1} =====")
    X_tr, X_val = X_train_np[train_idx], X_train_np[val_idx]
    y_tr, y_val = y_train_val.iloc[train_idx], y_train_val.iloc[val_idx]

    gam = LinearGAM(s(0, constraints=constraints[0]))
    # Add all features
    for i in range(1, X_train_final.shape[1]):
        gam.term_features.append(s(i, constraints=constraints[i]))

    gam.gridsearch(X_tr, y_tr)
    preds_val = gam.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, preds_val))
    fold_rmse.append(rmse)
    print(f"Fold RMSE: {rmse:.4f}")

print("\nAverage CV RMSE:", np.mean(fold_rmse))

# -----------------------------
# Test set prediction
# -----------------------------
pred_test = gam.predict(X_test_np)
test_rmse = np.sqrt(mean_squared_error(y_test_val, pred_test))
print("Test RMSE:", test_rmse)

```

**Competition Tips:**

* Good for **small to medium datasets** with smooth trends.
* Use shape constraints to **inject domain knowledge** and prevent overfitting.
* Combine with **cross-validation** for hyperparameter tuning (number of splines, lambda).
* Can be a strong **baseline model** in tabular competitions due to interpretability and robustness.





---

---

