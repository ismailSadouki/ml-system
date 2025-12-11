# Tree-based SOTA


---

# **LightGBM**


---

## **✨ Key Advantages**

* **Very fast training** — uses histogram-based splitting.
* **Highly accurate** — often top performer in ML competitions.
* **Handles large datasets** efficiently.
* **Native categorical feature handling** (`categorical_feature=`).
* **Supports GPU training** for faster experimentation.
* **Regularization** options to reduce overfitting.
* Useful for **feature importance**, **leaf embeddings**, and **stacking**.

---

## **📌 When to Use LightGBM**

Use LightGBM when:

* You work with **medium or large tabular datasets**.
* You want better accuracy than linear models.
* You want **interpretability** (feature importance, SHAP).
* You need **fast training cycles**.
* Your features are mixed: numeric + categorical.

---

## **🚀 Basic Python Example**

```python
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import numpy as np

train_data = lgb.Dataset(X_train, label=y_train)
test_data = lgb.Dataset(X_test, label=y_test)

params = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
}

model = lgb.train(
    params,
    train_data,
    valid_sets=[train_data, test_data],
    num_boost_round=1000,
    early_stopping_rounds=50
)

preds = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
print("RMSE:", rmse)
```

---

## **📊 Feature Importance**

```python
lgb.plot_importance(model, max_num_features=20)
```

---

## **🔥 Tips for Better Performance**

* Increase `num_leaves` → higher complexity, more accuracy.
* Decrease `learning_rate` and increase `num_boost_round`.
* Use `max_depth` to control overfitting.
* Use `categorical_feature=` to handle categories natively.
* Tune with **Optuna**, **Hyperopt**, or **sklearn RandomizedSearch**.

---


Perfect! I can create a **comprehensive Markdown guide** for **LightGBM hyperparameter tuning**, including categories of parameters, tips, examples, and practical strategies. Here's a ready-to-use version:

---

# **LightGBM Hyperparameter Tuning Guide**



---

## **1️⃣ Core Parameters**

### **1.1 num_leaves**

* Maximum number of leaves per tree.
* Controls **tree complexity**.
* **Rule of thumb**: `num_leaves ≤ 2^(max_depth)`.
* Higher → more expressive but higher risk of overfitting.

### **1.2 max_depth**

* Maximum depth of the tree.
* Prevents overfitting by limiting tree growth.
* Use `-1` for no limit (default).

### **1.3 learning_rate**

* Step size for updating trees.
* Smaller values → slower but more stable convergence.
* Often paired with **larger `n_estimators`**.

### **1.4 n_estimators / num_boost_round**

* Number of boosting iterations (trees).
* Use early stopping with a validation set to prevent overfitting.

---

## **2️⃣ Regularization Parameters**

### **2.1 min_data_in_leaf**

* Minimum number of samples per leaf.
* Prevents overfitting by ensuring leaf has enough data.
* Common range: 20–100.

### **2.2 lambda_l1, lambda_l2**

* L1/L2 regularization on leaf weights.
* Helps reduce overfitting.

### **2.3 feature_fraction**

* Fraction of features used per tree (column subsampling).
* Default: 1.0 → use all features.
* Values 0.6–0.9 often improve generalization.

### **2.4 bagging_fraction & bagging_freq**

* Row subsampling (stochastic gradient boosting).
* `bagging_fraction` = fraction of rows per iteration.
* `bagging_freq` = frequency of bagging (e.g., 5 → every 5 iterations).

---

## **3️⃣ Categorical Parameters**

* `categorical_feature`: pass column names for LightGBM to handle natively.
* Can improve performance vs. one-hot encoding.

---

## **4️⃣ Advanced Parameters**

| Parameter           | Purpose                                                             |
| ------------------- | ------------------------------------------------------------------- |
| `max_bin`           | Number of bins for histogram-based algorithm (default 255)          |
| `min_gain_to_split` | Minimum gain to make a split (prevents splits with low improvement) |
| `boosting_type`     | 'gbdt', 'dart', 'goss'                                              |
| `objective`         | Regression, binary, multiclass, etc.                                |
| `metric`            | Loss metric: rmse, logloss, auc, etc.                               |

---

## **5️⃣ Tuning Strategy**

### **5.1 Step 1: Start with baseline**

```python
from lightgbm import LGBMRegressor

model = LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    random_state=42
)
```

### **5.2 Step 2: Tune tree complexity**

* Tune `num_leaves`, `max_depth`, `min_data_in_leaf`.

### **5.3 Step 3: Tune regularization**

* Tune `lambda_l1`, `lambda_l2`, `feature_fraction`, `bagging_fraction`, `bagging_freq`.

### **5.4 Step 4: Tune learning rate & n_estimators**

* Lower `learning_rate` → increase `n_estimators`.
* Use **early stopping** to prevent overfitting:

```python
model.fit(
    X_train, y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric='rmse',
    early_stopping_rounds=50
)
```

### **5.5 Step 5: Tune advanced options**

* `max_bin`, `min_gain_to_split`, `boosting_type`.

---

## **6️⃣ Hyperparameter Tuning Techniques**

1. **Grid Search**: exhaustive search over defined parameter grid.
2. **Randomized Search**: sample random combinations → faster.
3. **Bayesian Optimization**: e.g., Optuna, Hyperopt → efficient, automatic.
4. **Manual tuning**: for small datasets or fine control.

---

## **7️⃣ Practical Tips**

* Always use **validation set** for early stopping.
* LightGBM **handles missing values** natively; don’t impute unless necessary.
* Categorical features → pass as categorical rather than one-hot.
* Use **SHAP values** to understand feature importance.
* Start simple → tune progressively to avoid overfitting.

---

## **8️⃣ Python Example — Bayesian Tuning with Optuna**

```python
import optuna
from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_val_score

def objective(trial):
    params = {
        "num_leaves": trial.suggest_int("num_leaves", 20, 150),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 100),
        "lambda_l1": trial.suggest_float("lambda_l1", 0, 5),
        "lambda_l2": trial.suggest_float("lambda_l2", 0, 5),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 10)
    }

    model = LGBMRegressor(**params, n_estimators=1000)
    score = -cross_val_score(model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error").mean()
    return score

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=50)

print("Best params:", study.best_params)
```

---

## ✅ Summary

* LightGBM is **fast, accurate, and flexible** for tabular data.
* Tune **tree complexity → regularization → learning rate → advanced options**.
* Use **early stopping** and **validation sets** to prevent overfitting.
* **Bayesian optimization** is recommended for efficient hyperparameter search.

---



To **enable GPU training** in your current LightGBM + GridSearchCV setup, you just need to set the `device` (and sometimes `gpu_platform_id` / `gpu_device_id`) in the `LGBMRegressor`.

Here’s how to modify your code for GPU usage:

---

```python
# -----------------------------
# LightGBM regressor with GPU
# -----------------------------
lgb_model = lgb.LGBMRegressor(
    objective='regression',
    metric='rmse',
    n_jobs=-1,
    random_state=42,
    verbose=-1,
    device='gpu',          # Enable GPU
    gpu_platform_id=0,     # optional, usually 0
    gpu_device_id=0        # optional, usually 0
)
```

---

### Notes:

1. **Requirements**:

   * You need **LightGBM compiled with GPU support**.
   * If you installed via `pip install lightgbm`, GPU support may **not be included**.
   * On Linux, to ensure GPU LightGBM:

```bash
git clone --recursive https://github.com/microsoft/LightGBM
cd LightGBM
mkdir build ; cd build
cmake -DUSE_GPU=ON ..
make -j$(nproc)
```

2. **GPU parameters you can tweak**:

   * `max_bin`: smaller bins (~255) for faster GPU training.
   * `tree_learner`: usually `'serial'` for single-GPU, `'gpu'` also works.
   * `gpu_platform_id` / `gpu_device_id`: usually 0 unless multiple GPUs.

---

### Example with your code:

```python
lgb_model = lgb.LGBMRegressor(
    objective='regression',
    metric='rmse',
    n_jobs=-1,
    random_state=42,
    verbose=-1,
    device='gpu',          # enable GPU
    gpu_platform_id=0,
    gpu_device_id=0
)

grid = GridSearchCV(
    estimator=lgb_model,
    param_grid=param_grid,
    scoring=rmse_scorer,
    cv=5,
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train_final, y_train_log)
```

---



💡 **Tip:** For very large datasets like Ames Housing, GPU can speed up training **10–50x**, but for smaller datasets, CPU may actually be faster due to GPU initialization overhead.

---


# LightGBM Hyperparameters Guide

## Tree Structure Parameters

| Hyperparameter | Description | Impact |
|----------------|-------------|--------|
| num_leaves | Maximum number of leaves in one tree. Default: 31 | Higher values increase model complexity and risk of overfitting |
| max_depth | Maximum depth of a tree. Default: -1 (no limit) | Limits tree growth; prevents overfitting if set |
| learning_rate | Step size for each iteration. Default: 0.1 | Controls how quickly the model learns. Smaller values make training more robust but slower |

## Regularization Parameters

| Hyperparameter | Description | Impact |
|----------------|-------------|--------|
| reg_alpha | L1 regularization term on weights | Increases sparsity and can reduce overfitting |
| reg_lambda | L2 regularization term on weights | Reduces model complexity and overfitting |
| min_child_samples | Minimum number of samples in a leaf | Higher values reduce overfitting by making leaves more robust |

## Boosting Parameters

| Hyperparameter | Description | Impact |
|----------------|-------------|--------|
| n_estimators | Number of boosting rounds (trees) | More trees can improve performance but may overfit and increase training time |
| boosting_type | Type of boosting ('gbdt', 'dart', 'goss', etc.) | Affects speed, accuracy, and overfitting |

## Sampling Parameters

| Hyperparameter | Description | Impact |
|----------------|-------------|--------|
| feature_fraction | Fraction of features used per iteration. Default: 1.0 | Values like 0.8–0.9 work well for most datasets |
| bagging_fraction | Fraction of data used per iteration. Default: 1.0 | Use with bagging_freq > 0. Values like 0.8 are common |
| bagging_freq | Frequency of bagging. Default: 0 (disabled) | Controls how often data subsampling occurs |

## GOSS Parameters (for 'goss' boosting)

| Hyperparameter | Description | Impact |
|----------------|-------------|--------|
| top_rate | Fraction of large-gradient samples retained in GOSS. Default: 0.2 | Controls the proportion of high-impact samples |
| other_rate | Fraction of small-gradient samples sampled in GOSS. Default: 0.1 | Controls the proportion of low-impact samples |

---

# Hyperparameter Values Based on Data Size

The optimal hyperparameter values depend on the dataset size (number of samples and features).

### Small Datasets (<10,000 samples)

| Hyperparameter | Value |
|----------------|-------|
| num_leaves | 20–50 to avoid overfitting |
| max_depth | 3–6 to keep trees shallow |
| learning_rate | 0.05–0.1 for moderate learning |
| n_estimators | 50–200 to prevent overtraining |
| min_child_samples | 50–100 to ensure robust leaves |
| lambda_l1, lambda_l2 | 1–10 for strong regularization |
| feature_fraction, bagging_fraction | 0.8–1.0 to use most features/data |

### Medium Datasets (10,000–100,000 samples)

| Hyperparameter | Value |
|----------------|-------|
| num_leaves | 50–100 for more complex trees |
| max_depth | 6–10 for deeper trees |
| learning_rate | 0.03–0.1 for balanced learning |
| n_estimators | 100–200 for sufficient iterations |
| min_child_samples | 20–50 for moderate robustness |
| lambda_l1, lambda_l2 | 0.1–1 for mild regularization |
| feature_fraction, bagging_fraction | 0.7–0.9 for subsampling |

### Large Datasets (>100,000 samples)

| Hyperparameter | Value |
|----------------|-------|
| num_leaves | 100–255 for high capacity |
| max_depth | 10–15 or -1 (no limit) for complex patterns |
| learning_rate | 0.01–0.05 for slow, robust learning |
| n_estimators | 200–500 for extensive boosting |
| min_child_samples | 10–20 for efficiency |
| lambda_l1, lambda_l2 | 0–0.1 for minimal regularization |
| feature_fraction, bagging_fraction | 0.6–0.8 for speed |




To further improve your LightGBM models:

    - Experiment with larger hyperparameter grids or RandomizedSearchCV for efficiency.
    - Use early stopping to optimize training time.
    - Explore LightGBM’s native support for categorical features and custom loss functions.



Readers’ guide on parameter tuning strategies to optimize LightGBM:

Optimizing LightGBM models involves careful parameter tuning, which significantly impacts performance. Here are essential strategies for parameter tuning:

1. Learning Rate (Shrinkage Rate): Start by tuning the learning rate (‘learning_rate’), a crucial hyperparameter affecting convergence speed. Lower rates generally yield more accurate models but require more trees.

2. Number of Trees: Tune the number of boosted trees (‘num_iterations’ or ‘num_boost_round’) using early stopping. Monitor the validation metric (‘metric’) and halt training when it stops improving.

3. Tree-Specific Parameters: Adjust tree-specific parameters, such as ‘num_leaves’, which controls tree complexity. Increasing this value might enhance performance but could lead to overfitting.

4. Max Depth and Min Data in Leaf: Fine-tune tree depth (‘max_depth’) and the minimum number of data points in a leaf node (‘min_data_in_leaf’). Higher depth or minimum data in leaves may overfit; finding the right balance is crucial.

5. Regularization Parameters: Experiment with regularization parameters like ‘lambda’ (L2 regularization) and ‘min_gain_to_split’ (minimum gain to perform a split). These help prevent overfitting.

6. Feature Importance and Sampling Parameters: Tune feature fraction (‘feature_fraction’) and bagging fraction (‘bagging_fraction’) to control the ratio of features and data used per iteration. These can enhance robustness.

7. Parallel and GPU Parameters: Adjust parameters related to parallelism (‘num_threads’, ‘device’) for faster training. Utilizing GPUs (‘device’=‘gpu’) can significantly accelerate computation.

8. Categorical Features Handling: Optimize categorical feature handling using ‘cat_feature’ and ‘cat_l2' parameters to specify categorical columns and apply L2 regularization.

9. Optimize Data Partitioning: Tune parameters like ‘max_bin’ and ‘min_data_in_bin’ to adjust data partitioning, especially for continuous features.

10. Optimize for Speed and Memory: Use parameters like ‘enable_bundle’, ‘use_missing’, and ‘categorical_feature’ to optimize LightGBM for memory and speed.

---


---

## 2️⃣ DART Boosting

* Randomly drops trees during training.
* Reduces overfitting.
* Slightly slower than GBDT.


**Usage:**

```python
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

X_tr, X_val, y_tr, y_val = train_test_split(X_train_final, y_train, test_size=0.2, random_state=42)

model_dart = LGBMRegressor(
    boosting_type='dart',
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model_dart.fit(
    X_tr, y_tr,
    eval_set=[(X_val, y_val)],
    eval_metric='rmse',
    early_stopping_rounds=50,
    verbose=50
)

y_pred_val = model_dart.predict(X_val)
rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_val))
print("Validation RMSE:", rmse_val)
```

**DART-specific Parameters:**

* `drop_rate` (default 0.1) → probability of dropping a tree.
* `skip_drop` (default 0.5) → probability of skipping drop.
* `max_drop` (default 50) → max number of dropped trees.

```python
model_dart = LGBMRegressor(
    boosting_type='dart',
    num_leaves=31,
    learning_rate=0.05,
    n_estimators=1000,
    subsample=0.8,
    colsample_bytree=0.8,
    drop_rate=0.1,
    max_drop=50,
    skip_drop=0.5,
    random_state=42
)
```

**Tips:**

* Use early stopping.
* Works best for high-dimensional/noisy datasets.
* Slightly slower convergence than GBDT.

---

## 3️⃣ Parameter Tuning Strategy (All Boosting Types)

| Parameter          | Range / Notes                           |
| ------------------ | --------------------------------------- |
| `learning_rate`    | 0.01 – 0.1                              |
| `num_leaves`       | 20 – 128                                |
| `max_depth`        | -1 or 3 – 12                            |
| `n_estimators`     | 500 – 5000 (early stopping recommended) |
| `subsample`        | 0.6 – 0.9                               |
| `colsample_bytree` | 0.6 – 0.9                               |
| `min_data_in_leaf` | 20 – 100                                |
| `drop_rate` (DART) | 0.05 – 0.2                              |
| `skip_drop` (DART) | 0.3 – 0.7                               |
| `max_drop` (DART)  | 10 – 50                                 |
| `reg_alpha`        | 0 – 1                                   |
| `reg_lambda`       | 0 – 1                                   |

**Strategy:**

1. Start with default parameters.
2. Adjust `learning_rate` + `n_estimators`.
3. Tune `num_leaves`, `max_depth`, `subsample`, `colsample_bytree`.
4. Tune DART-specific params if using DART.

---


---

## 5️⃣ Tips for Competitions

1. Combine with feature engineering:

   * Deep Feature Synthesis (DFS)
   * Gaussianization
   * Target encoding
   * Rank-Gauss / Power transforms
2. Use **early stopping** to prevent overfitting.
3. For high-cardinality categorical variables, try target encoding before LightGBM.
4. For very large datasets, consider `GOSS` for faster training.
5. Tune carefully: small changes in `num_leaves`, `drop_rate`, `subsample` can improve leaderboard score.

---

## 6️⃣ Summary

* **GBDT**: Fast, reliable, default choice.
* **DART**: Reduces overfitting, slightly slower.
* **GOSS**: Fast training on large datasets.
* Hyperparameter tuning + feature engineering are key to winning competitions.

```
```

# LightGBM: GOSS Sampling

## Gradient-based One-Side Sampling (GOSS)

**Purpose:**

* Speeds up training on large datasets.
* Reduces memory usage.
* Focuses on instances with large gradients while sampling instances with small gradients randomly.

**Usage:**

```python
from lightgbm import LGBMRegressor

model_goss = LGBMRegressor(
    boosting_type='goss',
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    subsample=0.8,  # only small gradient instances are sampled
    colsample_bytree=0.8,
    random_state=42
)

model_goss.fit(X_train_final, y_train, eval_metric='rmse')
```

**Important Parameters:**

* `top_rate`: Fraction of instances with large gradients to keep (default 0.2).
* `other_rate`: Fraction of instances with small gradients to randomly sample (default 0.1).
* `subsample`: Fraction of data used for sampling (affects small gradient instances).

**Tips:**

* Works best on **large datasets**.
* Maintains performance while **reducing training time**.
* Can be combined with early stopping for further efficiency.

**Example Tuning:**

```python
model_goss = LGBMRegressor(
    boosting_type='goss',
    top_rate=0.2,
    other_rate=0.1,
    n_estimators=2000,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
```

**Key Takeaways:**

* GOSS is a **fast alternative** to standard GBDT on large tabular datasets.
* Focus on **high-gradient instances** to optimize learning efficiency.
* Best used when **GBDT training time is high** and dataset is big.


# LightGBM: Monotonic Constraints

**Purpose:**

* Enforce a relationship between features and the target.
* Useful when domain knowledge suggests that increasing a feature should always increase (or decrease) the target.

**Usage:**

```python
from lightgbm import LGBMRegressor

# Example: Feature 0 should increase target, Feature 1 should decrease target
monotone_constraints = [1, -1] + [0]*(X_train_final.shape[1]-2)  # 0 for no constraint

model_monotone = LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    monotone_constraints=monotone_constraints,
    random_state=42
)

model_monotone.fit(X_train_final, y_train, eval_metric='rmse')
```

**Key Notes:**

* `1` enforces **increasing monotonicity**.
* `-1` enforces **decreasing monotonicity**.
* `0` means **no constraint**.
* Can slightly reduce model flexibility, but **improves interpretability**.
* Works with GBDT, DART, and GOSS boosting types.

**Tips:**

* Useful for **financial, insurance, and risk models**.
* Combine with cross-validation to check **performance impact**.



---
---
---



# - CatBoost Oblivious Trees


# CatBoost: Oblivious Trees

**Purpose:**

* CatBoost uses **symmetric (oblivious) decision trees**.
* All splits at the same depth use the **same feature and threshold**.
* Ensures faster evaluation and **better generalization**.

**Key Features:**

* **Efficient storage and computation** due to symmetric structure.
* Reduces overfitting by enforcing consistent splits.
* Naturally supports **categorical features** without explicit one-hot encoding.

**Basic Usage:**

```python
from catboost import CatBoostRegressor

model = CatBoostRegressor(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    loss_function='RMSE',
    random_seed=42,
    cat_features=cat_features  # list of categorical column indices
)

model.fit(X_train_final, y_train, eval_set=(X_test_final, y_test), verbose=100, early_stopping_rounds=50)
```

**Tips:**

* Great for tabular datasets with **categorical variables**.
* **Minimal preprocessing** required for categorical features.
* Use **early stopping** to prevent overfitting.
* Experiment with `depth` and `learning_rate` for performance tuning.


---
---
---



# XGBoost 

**Overview:**

* Extreme Gradient Boosting (XGBoost) is a highly optimized implementation of gradient boosted decision trees.
* Known for **speed, regularization, and flexibility**, making it top choice for Kaggle competitions and large tabular datasets.

---

## 1️⃣ Advanced Parameter Tuning

**Tree-specific parameters:**

* `max_depth`: Higher allows more complex trees; risk of overfitting.
* `min_child_weight`: Minimum sum of instance weight needed in a child; controls overfitting.
* `gamma`: Minimum loss reduction required to make a split; acts as a regularizer.
* `max_delta_step`: Useful for unbalanced datasets.

**Boosting parameters:**

* `learning_rate` (`eta`): Shrinkage of leaf weights; lower is safer but needs more trees.
* `n_estimators`: Number of trees; use early stopping to avoid overfitting.
* `booster`: `gbtree` (tree-based), `gblinear` (linear), `dart` (dropout trees).

**Sampling parameters:**

* `subsample`: Fraction of training instances for each tree; prevents overfitting.
* `colsample_bytree`: Fraction of features used per tree.
* `colsample_bylevel`: Fraction of features for each tree level.
* `colsample_bynode`: Fraction of features per split.

**Regularization parameters:**

* `lambda` (L2 regularization), `alpha` (L1 regularization).

**Learning task parameters:**

* `objective`: `reg:squarederror`, `reg:pseudohubererror`, `binary:logistic`, etc.
* `eval_metric`: RMSE, MAE, logloss, AUC.

---

## 2️⃣ Advanced Techniques for Competitions

**1. Early stopping:**

```python
model = xgb.XGBRegressor(
    n_estimators=5000,
    learning_rate=0.01,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train,
          eval_set=[(X_val, y_val)],
          eval_metric='rmse',
          early_stopping_rounds=100,
          verbose=100)
```

**2. Handling categorical variables:**

* One-hot encoding for low-cardinality features.
* Target encoding or CatBoost-like embeddings for high-cardinality features.

**3. Monotonic constraints:**

* Example: `monotone_constraints=[1, 0, -1, ...]`

**4. Tree method optimization:**

* `tree_method='hist'` for large datasets.
* `grow_policy='lossguide'` for better accuracy on sparse or large data.
* `single_precision_histogram=True` for memory optimization.

**5. Feature interactions:**

* Use `interaction_constraints` to limit feature interactions for domain knowledge.
* Example: `interaction_constraints=[['feature1', 'feature2'], ['feature3', 'feature4']]`

**6. DART boosting:**

* Reduces overfitting by randomly dropping trees.
* Parameters: `sample_type`, `normalize_type`, `rate_drop`, `skip_drop`.

**7. GOSS sampling alternative:**

* Focus on high-gradient samples for speed (LightGBM specific, but similar concepts can be applied).

**8. Cross-validation and bagging:**

* Use `xgb.cv()` with folds to find optimal `n_estimators`.
* Bag multiple XGBoost models for ensemble.

**9. Feature importance & SHAP:**

```python
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_val)
shap.summary_plot(shap_values, X_val)
```

* Helps understand feature interactions and contributions.

**10. Post-processing:**

* Out-of-fold predictions for stacking.
* Target transformation (log, Box-Cox) for skewed targets.

---

**Tips for Competitions:**

* Use **low learning rates** + high number of trees + early stopping.
* Experiment with **monotonic constraints** if domain knowledge exists.
* Combine **feature engineering** with cross-validation to avoid leakage.
* Regularly monitor validation metrics to prevent overfitting.
* Use **SHAP values** for feature selection or feature interactions.


```python
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd

# -----------------------------
# Log-transform target
# -----------------------------
y_train_log = np.log1p(y_train.squeeze())
y_test_log = np.log1p(y_test.squeeze())

# -----------------------------
# Hyperparameters for small dataset
# -----------------------------
params = {
    "objective": "reg:squarederror",
    "learning_rate": 0.05,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.9,
    "reg_alpha": 1,
    "reg_lambda": 1,
    "gamma": 0,
    "n_estimators": 2000,   # fixed boosting rounds
    "verbosity": 1,
    "tree_method": "hist",  # fast
    "random_state": 42
    # You can add monotone_constraints=[...] if needed
}

# -----------------------------
# K-Fold CV
# -----------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
models = []
fold_rmse = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_final)):
    print(f"\n===== Fold {fold+1} =====")
    X_tr, X_val = X_train_final.iloc[train_idx], X_train_final.iloc[val_idx]
    y_tr, y_val = y_train_log.iloc[train_idx], y_train_log.iloc[val_idx]

    model = xgb.XGBRegressor(**params)

    # No early stopping
    model.fit(X_tr, y_tr, verbose=50)

    models.append(model)
    preds_val = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds_val))
    fold_rmse.append(rmse)
    print(f"Fold RMSE: {rmse:.4f}")

print("\nAverage CV RMSE:", np.mean(fold_rmse))

# -----------------------------
# Predict test set using average of fold models
# -----------------------------
test_pred_log = np.mean([m.predict(X_test_final) for m in models], axis=0)
test_rmse_log = np.sqrt(mean_squared_error(y_test_log, test_pred_log))
print("Test RMSE (log scale):", test_rmse_log)

# Convert back to original scale
test_pred = np.expm1(test_pred_log)
test_rmse_orig = np.sqrt(mean_squared_error(y_test.squeeze(), test_pred))
print("Test RMSE (original scale):", test_rmse_orig)
```


# XGBoost Tweedie Objective

**Purpose:**

* The **Tweedie objective** in XGBoost is used for **insurance claim modeling, rainfall prediction, or any data with a compound Poisson-Gamma distribution**.
* <mark>Useful when the target variable is non-negative and has many zeros with a long tail</mark>.

**Key Parameters:**

* `objective='reg:tweedie'`
* `tweedie_variance_power`: Determines the variance structure.

  * 1 < p < 2 for compound Poisson-Gamma (typical insurance claim scenario)
  * p = 0: Normal
  * p = 1: Poisson
  * p = 2: Gamma

**Basic Usage:**

```python
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd

# -----------------------------
# Log-transform target (optional)
# Tweedie usually models positive targets, so log-transform may not be needed
# If y has zeros, do NOT log-transform
# -----------------------------
# y_train_log = np.log1p(y_train.squeeze())
# y_test_log = np.log1p(y_test.squeeze())
y_train_val = y_train.squeeze()
y_test_val = y_test.squeeze()

# -----------------------------
# Hyperparameters for Tweedie
# -----------------------------
params = {
    "objective": "reg:tweedie",
    "learning_rate": 0.05,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.9,
    "reg_alpha": 1,
    "reg_lambda": 1,
    "gamma": 0,
    "n_estimators": 2000,
    "tree_method": "hist",   # fast
    "verbosity": 1,
    "random_state": 42,
    "tweedie_variance_power": 1.5  # p in (1,2) usually; 1=Poisson, 2=Gamma
}

# -----------------------------
# K-Fold CV
# -----------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
models = []
fold_rmse = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_final)):
    print(f"\n===== Fold {fold+1} =====")
    X_tr, X_val = X_train_final.iloc[train_idx], X_train_final.iloc[val_idx]
    y_tr, y_val = y_train_val.iloc[train_idx], y_train_val.iloc[val_idx]

    model = xgb.XGBRegressor(**params)

    # No early stopping
    model.fit(X_tr, y_tr, verbose=50)

    models.append(model)
    preds_val = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds_val))
    fold_rmse.append(rmse)
    print(f"Fold RMSE: {rmse:.4f}")

print("\nAverage CV RMSE:", np.mean(fold_rmse))


# -----------------------------
# Predict test set using average of fold models
# -----------------------------

# Compute log-scale predictions
test_pred_log = np.log1p(test_pred)
y_test_log = np.log1p(y_test_val)

test_rmse_log = np.sqrt(mean_squared_error(y_test_log, test_pred_log))
print("Test RMSE (log scale):", test_rmse_log)

test_pred = np.mean([m.predict(X_test_final) for m in models], axis=0)
test_rmse = np.sqrt(mean_squared_error(y_test_val, test_pred))
print("Test RMSE:", test_rmse)

```

**Tips:**

* **Tune `tweedie_variance_power`** carefully depending on the data distribution.
* Works well with **zero-inflated targets**.
* Combine with **feature engineering** and **cross-validation** for best results in competitions.



# XGBoost Fair Loss

**Purpose:**

* The **Fair loss** function in XGBoost is a **robust regression loss**.
* <mark>It reduces the influence of outliers compared to RMSE, making the model less sensitive to extreme values</mark>.

**Key Parameters:**

* `objective='reg:squarederror'` with custom fair loss via `xgb.train` or `reg:linear` in older versions.
* `fair_c`: Hyperparameter controlling the robustness to outliers (higher `c` = less sensitive).

**Fair Loss Function:**

* Loss: `L(y, f) = c^2 * (|y - f| / c - log(1 + |y - f| / c))`
* Gradient: `g = c * (y - f) / (|y - f| + c)`
* Hessian: `h = c^2 / (|y - f| + c)^2`

**Basic Usage:**

```python
import xgboost as xgb
import numpy as np

def fair_obj(preds, dtrain, c=1.0):
    y = dtrain.get_label()
    x = preds - y
    grad = c * x / (np.abs(x) + c)
    hess = c**2 / (np.abs(x) + c)**2
    return grad, hess

dtrain = xgb.DMatrix(X_train_final, label=y_train)
dtest = xgb.DMatrix(X_test_final, label=y_test)

params = {
    'max_depth': 6,
    'eta': 0.05,
    'objective': 'reg:squarederror',  # placeholder
    'eval_metric': 'rmse'
}

bst = xgb.train(
    params,
    dtrain,
    num_boost_round=1000,
    obj=lambda preds, dtrain: fair_obj(preds, dtrain, c=1.0),
    evals=[(dtrain, 'train'), (dtest, 'eval')],
    early_stopping_rounds=50,
    verbose_eval=50
)
```
✅ Notes:

- c in fair_obj controls robustness; lower c → more robust to outliers. Typical values: 1–2.

- xgb.train is needed for custom objective; XGBRegressor doesn’t support lambda/objective for custom gradients.

- RMSE is still used as evaluation metric, but the training uses Fair loss.

**Trade-offs**:

- If your dataset has no extreme outliers, using Fair loss may not change RMSE much, sometimes even slightly worse if RMSE is dominated by large target values.

- You may need to tune c (the robustness parameter). Typical values are 1–2, but you can try small increments like 0.5, 1, 1.5, 2 and compare validation RMSE.

**Tips for Competitions:**

* **Good for datasets with extreme outliers** in the target.
* **Tune `fair_c`** based on your target's outlier severity.
* Combine with **robust preprocessing**, e.g., Winsorization or Rank-Gauss transforms, for best results.


# XGBoost Quantile Loss

**Purpose:**

* The **Quantile loss** function (also called **pinball loss**) is used for **quantile regression**.
* It predicts a specific quantile (e.g., median, 0.9th percentile) of the target distribution.
* Useful in **uncertainty estimation** and modeling asymmetric error distributions.

**Key Parameters:**

* `alpha`: Desired quantile (0 < alpha < 1), e.g., 0.5 for median.
* Custom objective function needed as XGBoost doesn't have built-in quantile objective.

**Quantile Loss Function:**

* Loss: `L(y, f) = max(alpha * (y - f), (alpha - 1) * (y - f))`
* Gradient: `g = alpha - 1 if y - f < 0 else alpha`
* Hessian: `h = 1` (or small constant)

**Basic Usage:**

```python
import xgboost as xgb
import numpy as np

def quantile_obj(preds, dtrain, alpha=0.5):
    y = dtrain.get_label()
    x = y - preds
    grad = np.where(x > 0, -alpha, 1 - alpha)
    hess = np.ones_like(y)  # constant hessian
    return grad, hess

# DMatrix
dtrain = xgb.DMatrix(X_train_final, label=y_train)
dtest = xgb.DMatrix(X_test_final, label=y_test)

params = {
    'max_depth': 6,
    'eta': 0.05,
    'objective': 'reg:squarederror',  # placeholder
    'eval_metric': 'mae'
}

bst = xgb.train(
    params,
    dtrain,
    num_boost_round=1000,
    obj=lambda preds, dtrain: quantile_obj(preds, dtrain, alpha=0.9),
    evals=[(dtrain, 'train'), (dtest, 'eval')],
    early_stopping_rounds=50,
    verbose_eval=50
)
```

**Tips for Competitions:**

* **Use different quantiles** (e.g., 0.1, 0.5, 0.9) to estimate prediction intervals.
* Works well with **skewed distributions**.
* Combine with **robust preprocessing** like log transforms or Rank-Gauss for best results.



# XGBoost Advanced Custom Objectives: Poisson, Gamma, and Custom Losses

## Poisson Regression

**Purpose:**

* Model **count data** (non-negative integers) with **Poisson distribution**.
* Useful in insurance claims, event counts, and rare event modeling.

**Key Parameters:**

* `objective='count:poisson'`
* `base_score`, `max_delta_step` can help with convergence.

**Basic Usage:**

```python
import xgboost as xgb

model = xgb.XGBRegressor(
    objective='count:poisson',
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train_final, y_train,
          eval_set=[(X_test_final, y_test)],
          eval_metric='rmse',
          early_stopping_rounds=50)
```

---

## Gamma Regression

**Purpose:**

* Model **positive continuous skewed targets** with Gamma distribution.
* Useful for insurance severity modeling.

**Implementation:**

* XGBoost does not have a direct Gamma objective; use **custom objective**.

**Custom Gamma Loss Example:**

```python
def gamma_obj(preds, dtrain):
    y = dtrain.get_label()
    preds = np.clip(preds, 1e-6, None)
    grad = (preds - y) / (preds**2)
    hess = (y / (preds**3))
    return grad, hess

bst = xgb.train(
    params={'max_depth': 6, 'eta': 0.05},
    dtrain=dtrain,
    num_boost_round=1000,
    obj=gamma_obj,
    evals=[(dtrain, 'train'), (dtest, 'eval')],
    early_stopping_rounds=50
)
```

---

## Custom Losses

**Purpose:**

* Handle specific distributions, asymmetric penalties, or competition-specific metrics.

**General Steps:**

1. Define **loss function**, gradient, and Hessian.
2. Pass it to `xgb.train(obj=custom_loss)`.

**Example: Custom Huber Loss:**

```python
def huber_obj(preds, dtrain, delta=1.0):
    y = dtrain.get_label()
    x = preds - y
    grad = np.where(np.abs(x) <= delta, x, delta * np.sign(x))
    hess = np.where(np.abs(x) <= delta, 1.0, 1e-6)
    return grad, hess

bst = xgb.train(
    params={'max_depth': 6, 'eta': 0.05},
    dtrain=dtrain,
    num_boost_round=1000,
    obj=huber_obj,
    evals=[(dtrain, 'train'), (dtest, 'eval')],
    early_stopping_rounds=50
)
```

competition-ready XGBoost pipeline that can handle numeric-only data, using Tweedie/Poisson/Gamma objectives with optional robust custom losses (Fair/Quantile), including K-Fold CV, log-scale RMSE, and original-scale RMSE.

```python
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd

# -----------------------------
# Target (numeric-only)
# -----------------------------
y_train_val = y_train.squeeze()
y_test_val = y_test.squeeze()

# -----------------------------
# Custom robust losses
# -----------------------------
def fair_obj(preds, dtrain, c=1.0):
    y = dtrain.get_label()
    x = preds - y
    den = np.abs(x)/c + 1
    grad = c * x / den
    hess = c**2 / (den**2)
    return grad, hess

def quantile_obj(preds, dtrain, alpha=0.5):
    y = dtrain.get_label()
    x = y - preds
    grad = np.where(x > 0, -alpha, 1 - alpha)
    hess = np.ones_like(grad)
    return grad, hess

# Example: Robust Tweedie-like custom loss
def robust_tweedie(preds, dtrain, p=1.5, c=1.0):
    y = dtrain.get_label()
    x = preds - y
    grad = np.sign(x) * (np.abs(x)**(p-1))
    grad = grad / (np.abs(x)/c + 1)  # Fair robustness
    hess = np.ones_like(grad)
    return grad, hess

# -----------------------------
# Hyperparameters
# -----------------------------
params = {
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.9,
    "reg_alpha": 1,
    "reg_lambda": 1,
    "n_estimators": 2000,
    "tree_method": "hist",
    "verbosity": 1,
    "random_state": 42,
    "objective": "reg:tweedie",        # Poisson/Gamma/Tweedie baseline
    "tweedie_variance_power": 1.5      # 1=Poisson, 1.5=compound Poisson-Gamma
}

# -----------------------------
# K-Fold CV
# -----------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
models = []
fold_rmse = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_final)):
    print(f"\n===== Fold {fold+1} =====")
    X_tr, X_val = X_train_final.iloc[train_idx], X_train_final.iloc[val_idx]
    y_tr, y_val = y_train_val.iloc[train_idx], y_train_val.iloc[val_idx]

    train_set = xgb.DMatrix(X_tr, label=y_tr)
    valid_set = xgb.DMatrix(X_val, label=y_val)

    # Choose one of the objectives: baseline Tweedie, Fair, Quantile, or robust Tweedie
    # obj_fn = None                     # Use baseline Tweedie
    # obj_fn = lambda p,d: fair_obj(p,d,c=1.0)
    # obj_fn = lambda p,d: quantile_obj(p,d,alpha=0.5)
    obj_fn = lambda p,d: robust_tweedie(p,d,p=1.5,c=1.0)

    model = xgb.train(
        params,
        train_set,
        num_boost_round=2000,
        obj=obj_fn,
        evals=[(valid_set, 'validation')],
        verbose_eval=50
    )

    models.append(model)
    preds_val = model.predict(valid_set)
    rmse = np.sqrt(mean_squared_error(y_val, preds_val))
    fold_rmse.append(rmse)
    print(f"Fold RMSE: {rmse:.4f}")

print("\nAverage CV RMSE:", np.mean(fold_rmse))

# -----------------------------
# Predict test set using average of fold models
# -----------------------------
test_dmatrix = xgb.DMatrix(X_test_final)
test_pred = np.mean([m.predict(test_dmatrix) for m in models], axis=0)

# Original-scale RMSE
test_rmse_orig = np.sqrt(mean_squared_error(y_test_val, test_pred))
print("Test RMSE (original scale):", test_rmse_orig)

# Log-scale RMSE
test_pred_log = np.log1p(test_pred)
y_test_log = np.log1p(y_test_val)
test_rmse_log = np.sqrt(mean_squared_error(y_test_log, test_pred_log))
print("Test RMSE (log scale):", test_rmse_log)
```
✅ **Features of this pipeline**:

1. Tweedie / Poisson / Gamma baseline (reg:tweedie) → handles non-negative targets naturally.

2. Custom robust losses (Fair, Quantile, Robust Tweedie) → reduce influence of outliers.

3. 5-Fold CV averaging → stabilizes predictions, lowers variance.

4. Original-scale and log-scale RMSE → for competition comparison.

5. Fully numeric data ready, no early stopping, all tuned for leaderboard reliability.

6. Easy to switch objectives: just change the obj_fn lambda.

**Tips for Competitions:**

* Always **clip predictions** if required to avoid invalid values (e.g., negative rates for Poisson/Gamma).
* Combine **custom objectives** with CV and early stopping.
* Preprocess data with **log, Winsorization, or Rank-Gauss transforms** for skewed targets.
