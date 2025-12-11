



## Regularized Logistic Regression

Logistic Regression can easily overfit when dealing with high-dimensional data or correlated predictors.  
Regularization introduces a penalty on the model coefficients to control model complexity and improve generalization.

### Why Regularize Logistic Regression?
- Prevents overfitting, especially when predictors >> observations.
- Handles multicollinearity by shrinking unstable coefficients.
- Can perform implicit feature selection depending on the regularizer.

### Types of Regularization

| Method | Penalty | Effect on Coefficients | Notes |
|--------|---------|-----------------------|------|
| **L1 (Lasso)** | Sum of absolute values (`|β|`) | Shrinks some coefficients → **exact zero** | Good for feature selection |
| **L2 (Ridge)** | Sum of squared values (`β²`) | Shrinks coefficients smoothly → **no zeros** | Good for highly correlated predictors |
| **Elastic Net** | Combination of L1 & L2 | Balanced shrinkage + sparsity | Best when many correlated features |

---

### Scikit-Learn Code Example

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Standardization is recommended for regularized models
model = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5))
])
```
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

| Hyperparameter | Meaning                                                     |
| -------------- | ----------------------------------------------------------- |
| `C`            | Inverse of regularization strength (small C → more penalty) |
| `penalty`      | `"l1"`, `"l2"`, `"elasticnet"`                              |
| `l1_ratio`     | Balance between L1 and L2 when using ElasticNet             |
| `solver`       | Must support chosen penalty (e.g., `saga` for ElasticNet)   |

Tip: Use GridSearchCV or RandomizedSearchCV to tune C and l1_ratio.

When to Use Regularized Logistic Regression?

Many predictors compared to observations

Strong collinearity

Need feature selection

Sparse data (L1 helps)