# ColumnTransformer for Mixed Data Types

Real-world datasets often contain a mix of numerical and categorical variables. These features usually require different preprocessing techniques:

- Numerical → scaling, normalization, power transforms, imputation
- Categorical → encoding, imputation, ordinal mapping

Scikit-learn provides the `ColumnTransformer` class to apply **specific** transformations to **selected** columns.

---

## 24.2 Challenge of Transforming Different Data Types

You may want to stack transformations using a `Pipeline`.  
Example: imputing → scaling for numerical features.

```python
# define pipeline
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

pipeline = Pipeline(steps=[
    ('i', SimpleImputer(strategy='median')),
    ('s', MinMaxScaler())
])

# transform training data
train_X = pipeline.fit_transform(train_X)
```
However, datasets usually mix numerical + categorical features → require different treatment.

## How to Use the ColumnTransformer

A ColumnTransformer defines transforms as tuples:
```
(Name, TransformerObject, Columns)
```

Example 1 — Apply One-Hot Encoding to categorical columns 0 and 1
```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

transformer = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(), [0, 1])]
)

```

Example 2 — Different imputers for numerical vs categorical features

```python
from sklearn.impute import SimpleImputer

t = [
    ('num', SimpleImputer(strategy='median'), [0, 1]),
    ('cat', SimpleImputer(strategy='most_frequent'), [2, 3])
]
transformer = ColumnTransformer(transformers=t)

```


#### Keeping Unmentioned Columns

By default: other columns are dropped
Use remainder='passthrough' to keep them:

```python
transformer = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(), [2, 3])],
    remainder='passthrough'
)
```

#### Transforming the Data

```python
train_X = transformer.fit_transform(train_X)

```


# ColumnTransformer + Pipeline (BEST PRACTICE)

Combines preprocessing + model training so the transformations are applied:

- during training

- during testing (cross-validation)

- on future new data

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# define model
model = LogisticRegression()

# define transform
transformer = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(), [0, 1])]
)

# define pipeline
pipeline = Pipeline(steps=[('t', transformer), ('m', model)])

# fit and predict using transformed data automatically
pipeline.fit(train_X, train_y)
yhat = pipeline.predict(test_X)
```

✔ This approach avoids data leakage and ensures consistent preprocessing everywhere.