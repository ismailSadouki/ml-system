# Discretization

---

Numerical input variables may have a highly skewed or non-standard distribution. This could be caused by outliers in the data, multi-modal distributions, highly exponential distributions, and more. Many machine learning algorithms prefer or perform better when numerical features with non-standard probability distributions are made discrete.

The discretization transform provides an automatic way to change a numeric input variable to have a different data distribution, which in turn can be used as input to a predictive model.

**Discretizing** means converting continuous numerical values into **categorical bins or intervals**. For example, turning age (a number) into categories like:

- 0–18 → "Child"
- 19–35 → "Young Adult"
- 36–60 → "Adult"
- 61+ → "Senior"

### 🔹 Why discretization can help

1. **Simplifies the structure for models**  
    - Tree-based models (Decision Trees, Random Forests, XGBoost) benefit because they naturally split features into intervals.  
    - Discretized features reduce the number of possible splits and make models more interpretable and faster to train.

2. **Reduces the impact of outliers**  
    - Outliers in numeric features can distort learning for algorithms like logistic regression, k-NN, or neural networks. Binning removes this sensitivity.

3. **Handles non-linearities better**  
    - Some algorithms assume linear relationships between features and the target. Discretization lets the model capture non-linear patterns more easily (e.g., one-hot encoding the bins).

4. **Improves performance with sparse or irregular data**  
    - Features with clumped or uneven distributions can mislead the model. Discretizing into balanced or meaningful bins (like quantiles) can regularize the learning process.

Discretization transforms convert numerical input or output variables to discrete ordinal labels. The **KBinsDiscretizer** can change the structure and distribution of numeric variables to improve model performance.

---

## Change Data Distribution

Some algorithms require categorical or ordinal inputs, such as rule-based algorithms or certain decision tree models. Highly skewed, multi-modal, or outlier-heavy distributions can degrade performance.  

A **multi-modal distribution** is a probability distribution with **more than one "peak" or mode**.

Discretization can transform each input variable into a discrete probability distribution where each value is assigned an ordinal label. This is called a **binning** or **discretization transform**.

---

## KBinsDiscretizer

Binning, also called categorization or discretization, translates quantitative variables into qualitative buckets. The number of bins is referred to as `k` in k-bins. Methods include:

- **Uniform**: Each bin has equal width.  
- **Quantile**: Each bin has an equal number of observations.  
- **Clustered (k-means)**: Clusters are identified, and examples assigned to clusters.

Arguments in `KBinsDiscretizer`:

- `strategy`: `'uniform'`, `'quantile'`, or `'kmeans'`  
- `n_bins`: Number of bins (must fit data and strategy)  
- `encode`: `'ordinal'` (default) or `'onehot'`  

Example:

```python
# discretization transform the raw data
from sklearn.preprocessing import KBinsDiscretizer

kbins = KBinsDiscretizer(n_bins=10, encode='ordinal', strategy='uniform')
data_trans = kbins.fit_transform(data)
```


## k-Means Discretization Transform
k-means discretization fits k clusters for each variable, assigning observations to clusters. Usually, 3–5 clusters are enough.
```python
# k-means discretization transform
trans = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='kmeans')
data = trans.fit_transform(data)
```

## Quantile Discretization Transform
Quantile discretization splits observations into k groups with roughly equal numbers of samples. Typically, 5–10 bins are sufficient.

Number of bins is a tunable hyperparameter that affects model performance.
```python
# quantile discretization transform
trans = KBinsDiscretizer(n_bins=10, encode='ordinal', strategy='quantile')
data = trans.fit_transform(data)
```





We chose the number of bins as an arbitrary number; in this case, 10. This hyperparameter
can be tuned to explore the effect of the resolution of the transform on the resulting skill of the
model.


![](https://i.imgur.com/OgEptRx.png)
![](https://i.imgur.com/RJwuGC1.png)
