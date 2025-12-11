# Data Transformation Overview

Data transformation prepares raw features into representations suitable for machine learning models.

---

## ⚙️ When to Use
- Before fitting models that assume normalized or standardized data.
- To handle skewed features, categorical encoding, or polynomial expansion.
- As part of preprocessing pipelines.

---

## 📦 Main Types
1. **Scaling** — Adjusts numerical ranges (e.g., StandardScaler, MinMax).
2. **Normalization** — Transforms feature magnitude (e.g., L1/L2 normalization).
3. **Power Transform** — Makes distributions more Gaussian (e.g., Box-Cox, Yeo-Johnson).
4. **Encoding** — Converts categorical variables into numeric form (e.g., One-Hot, Ordinal).
5. **Discretization** — Converts continuous features into bins.
6. **Polynomial Features** — Adds interaction and higher-order terms.

---

## 🧩 Integration
Combine transformations in a `Pipeline` or `ColumnTransformer`:

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

transformer = ColumnTransformer([
    ('num', StandardScaler(), numeric_cols),
    ('cat', OneHotEncoder(), categorical_cols)
])

pipeline = Pipeline([
    ('transform', transformer),
    ('model', LogisticRegression())
])

```
# Feature Engineering Tips

---

✅ Start simple: scaling + encoding covers 80% of transformations.  
✅ Avoid data leakage: fit transformers only on train set.  
✅ Use `Pipeline` to automate transformations.  
✅ Visualize before and after transformations.  
✅ Keep a consistent column order after encoding.