# 26. Dimensionality Reduction

Dimensionality Reduction is the process of **reducing the number of input features** while preserving as much useful information as possible.

> 🧠 The goal: simplify the dataset → reduce noise → improve performance → reduce overfitting → speed up training

- It might be performed after data cleaning and data scaling and before training a predictive model.

- any dimensionality reduction performed on training data must also be performed on new data, such as a test dataset, validation dataset, and data when making a prediction with the final model.


---

# Why Dimensionality Reduction?

High-dimensional datasets can cause:

- **Curse of dimensionality**
- Increased computation cost
- More **noise** & less signal
- **Overfitting** → poor generalization
- Harder visualization and interpretation

> 🧪 Rule of Thumb:  
> If features >> samples → dimensionality reduction is highly recommended

---

## Principal Component Analysis (PCA)

PCA is the most popular linear dimensionality reduction technique.  
It projects the data into a **new feature space** where:

- Components are **uncorrelated**
- Ordered by **maximum variance**
- Keeps only the most important components

### 🌟 When PCA helps

| Case | PCA Benefit |
|------|--------------|
| Multicollinearity (correlated features) | ✔ Removes redundancy |
| Many numeric features | ✔ Reduces dimensionality |
| Visualization | ✔ 2D/3D projection |
| Noise presence | ✔ Keeps only strong signals |

---

### PCA Example Code

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# scale features first (very important for PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# apply PCA
pca = PCA(n_components=0.95)  # keep 95% of variance
X_pca = pca.fit_transform(X_scaled)

print("Original shape:", X.shape)
print("Reduced shape:", X_pca.shape)
print("Explained variance ratio:", pca.explained_variance_ratio_)
```

# Choosing Number of Components

We can plot the cumulative explained variance:

```python
import matplotlib.pyplot as plt
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.grid()
plt.show()

```
    ⚙ Hyperparameter to tune: n_components
    Χ test using cross-validation for best value   



### When PCA is NOT a Good Choice

| Situation                    |            Use PCA?           |
| ---------------------------- | :---------------------------: |
| Non-linear relationships     |       ❌ Use t-SNE / UMAP      |
| Features are categorical     |  ❌ Encode first or avoid PCA  |
| You need interpretability    | ❌ PCA components are abstract |
| Low dimensional data already |       ❌ Limited benefit       |



### Summary Table

| Method | Linear? |   Preserves Structure?   | Good for Visualization? |
| ------ | :-----: | :----------------------: | :---------------------: |
| PCA    |    ✔    |      Variance-based      |            ✔            |
| t-SNE  |    ❌    |      Local structure     |          ⭐⭐⭐⭐⭐          |
| UMAP   |    ❌    | Local + Global structure |           ⭐⭐⭐⭐          |


## Partial Least Squares (PLS)
- What it does: Simultaneously reduces dimensionality and performs regression.

- Unlike PCA (unsupervised), PLS finds components that maximize covariance between predictors (X) and target (y).

- Useful when predictors are highly correlated or p >> n (more features than observations).
```python
from sklearn.cross_decomposition import PLSRegression

pls = PLSRegression(n_components=5)
pls.fit(X_train, y_train)
y_pred = pls.predict(X_test)
```

**When to use**
| Situation                                 | Why PLS is Useful                                                |
| ----------------------------------------- | ---------------------------------------------------------------- |
| High-dimensional data (`p >> n`)          | Reduces predictors while keeping predictive power                |
| Strong multicollinearity among predictors | PLS handles correlated variables better than standard regression |
| Need regression with many predictors      | PLS projects to a smaller component space                        |
| Supervised dimension reduction needed     | Components maximize covariance with target                       |

**When NOT to Use PLS**

| Situation                                         | Reason                                                                    |
| ------------------------------------------------- | ------------------------------------------------------------------------- |
| Small number of predictors                        | PLS is overkill; simple regression works                                  |
| Interpretability of original features is critical | PLS components are linear combinations → original feature meaning is lost |
| Nonlinear relationships                           | Standard PLS is linear; consider kernel PLS or other nonlinear methods    |
| Tree-based models                                 | PLS does not provide advantage; trees handle correlations naturally       |

**Tips & Best Practices**

1. Standardize predictors before applying PLS (important for components).

2. Choose the number of components carefully:

3. Too few → underfitting

4. Too many → overfitting

5. Use cross-validation to select the optimal number.

6. Scaling target variable can improve numerical stability (optional).

7. PLS is robust to multicollinearity, but check for extreme outliers beforehand.

8. PLS works best with continuous target; for classification, use PLS-DA (PLS Discriminant Analysis).



## 📌 Linear Discriminant Analysis (LDA)

Linear Discriminant Analysis (LDA) is a supervised learning method used for:
- **Dimensionality Reduction**
- **Multiclass Classification**

It seeks to find a **linear combination of features** that **maximizes the separation** between classes.

> “Find the combination of the predictors that gives maximum separation between the centers of the data while minimizing the variation within each group.”

---

### 🔹 When to Use LDA
- When the data is linearly separable
- When reducing dimensions while preserving **class-discriminative information**
- When you want a supervised alternative to PCA

---

### ⚠️ Important Notes
- Standardizing features before LDA is recommended
- Maximum number of LDA components = **number of classes − 1**

---

### 🔧 LDA with Scikit-Learn

#### 1️⃣ Basic Transform Example
```python
# prepare dataset
data = ...
# define transform
lda = LinearDiscriminantAnalysis()
# fit transform
lda.fit(data)
# apply transform
transformed = lda.transform(data)
```
#### 2️⃣ Using LDA in a Pipeline
```python
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB

steps = [('lda', LinearDiscriminantAnalysis()), ('model', GaussianNB())]
model = Pipeline(steps=steps)
```
#### 3️⃣ Standardizing Before LDA
```python
from sklearn.preprocessing import StandardScaler

steps = [
    ('scaler', StandardScaler()),
    ('lda', LinearDiscriminantAnalysis()),
    ('model', GaussianNB())
]
model = Pipeline(steps=steps)

```

#### 📊 Choosing the Number of LDA Components

We can evaluate performance with different dimensionality reductions:
```python
from numpy import mean, std
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

def get_models():
    models = dict()
    for i in range(1, 10):
        steps = [
            ('lda', LinearDiscriminantAnalysis(n_components=i)),
            ('model', GaussianNB())
        ]
        models[str(i)] = Pipeline(steps=steps)
    return models

def evaluate_model(model, X, y):
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
    scores = cross_val_score(model, X, y, scoring='accuracy', cv=cv, n_jobs=-1)
    return scores

# define dataset
X, y = get_dataset()

# evaluate models
models = get_models()
results, names = list(), list()
for name, model in models.items():
    scores = evaluate_model(model, X, y)
    results.append(scores)
    names.append(name)
    print('>%s %.3f (%.3f)' % (name, mean(scores), std(scores)))

# Visualization
from matplotlib import pyplot

pyplot.boxplot(results, labels=names, showmeans=True)
pyplot.show()

```


## 📌 Singular Value Decomposition (SVD) for Dimensionality Reduction

SVD is a linear algebra technique used to create a **projection of sparse datasets** prior to fitting a model.

### 🔹 What is Sparse Data?
Sparse data refers to datasets where **many feature values are zero**, common in:

- Recommender Systems
- Customer-Product Purchases
- User-Song Listen Counts
- User-Movie Ratings
- Text Classification
- One-Hot Encoded Data
- Bag-of-Words Counts
- TF/IDF Features

SVD projects data from **m columns (features)** to a **subspace with ≤ m columns**, retaining the essence of the original data. It is widely used in:

- Matrix operations (e.g., pseudo-inverse)
- Data reduction for machine learning

---

### 🔧 SVD with Scikit-Learn

#### 1️⃣ Basic Transform
```python
from sklearn.decomposition import TruncatedSVD

data = ...
# define transform
svd = TruncatedSVD()
# fit transform
svd.fit(data)
# apply transform
transformed = svd.transform(data)
```

#### 2️⃣ Using SVD in a Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

steps = [('svd', TruncatedSVD()), ('model', LogisticRegression())]
model = Pipeline(steps=steps)
```

#### 3️⃣ Normalizing Before SVD

```python
from sklearn.preprocessing import MinMaxScaler

steps = [
    ('norm', MinMaxScaler()),
    ('svd', TruncatedSVD()),
    ('model', LogisticRegression())
]
model = Pipeline(steps=steps)
```

✔️ Key Points

SVD works best on sparse or high-dimensional data.

Normalizing or scaling features is recommended if the input variables have different units.

The output of SVD is a projection; it does not preserve original column names or interpretations.

Combining SVD with a pipeline ensures smooth integration with downstream learning algorithms


---
---

# Manifold Learning (Non-Linear Dimensionality Reduction)

> These techniques assume that high-dimensional data lie on a lower-dimensional manifold and attempt to preserve the structure of the data when projecting it to fewer dimensions.


**🧠 Key Idea**

Reduce dimensions while maintaining meaningful distance/relationship between points — often for visualization.

**📌 Techniques**
- Self-Organizing Map (SOM)

- Sammon Mapping

- Multidimensional Scaling (MDS)

- t-SNE (t-distributed Stochastic Neighbor Embedding)

- Isomap

- Locally Linear Embedding (LLE)

- UMAP (Uniform Manifold Approximation and Projection) — ⚡ modern and fast
(Added because it is widely used in ML + deep learning)

** 📉 Unlike PCA or LDA:**
- 🚫 Feature names are lost
- 🔄 Non-linear relationships preserved
- 🎯 Mainly used for visualization, not for predictive modeling

| Method     | Linear?                              | Preserves           | Best for                         | Notes                        |
| ---------- | ------------------------------------ | ------------------- | -------------------------------- | ---------------------------- |
| **MDS**    | ❌ Non-linear (can be linear variant) | Pairwise distances  | Visualization                    | Slow on large datasets       |
| **Isomap** | ❌                                    | Geodesic distance   | Non-linear structures            | Good for curved manifolds    |
| **LLE**    | ❌                                    | Local neighborhood  | High-dimensional → 2D            | Sensitive to noise           |
| **t-SNE**  | ❌                                    | Local similarity    | 2D visualization                 | Can distort global structure |
| **UMAP**   | ❌                                    | Both local + global | Visualization + ML preprocessing | Faster than t-SNE            |

**Example Code: t-SNE + Scatter Plot**

```python
from sklearn.manifold import TSNE
from sklearn.datasets import load_digits
from matplotlib import pyplot as plt

# Load data
data = load_digits()
X, y = data.data, data.target

# Manifold Reduction
tsne = TSNE(n_components=2, learning_rate='auto', init='pca')
X_reduced = tsne.fit_transform(X)

# Plot
plt.scatter(X_reduced[:,0], X_reduced[:,1], c=y)
plt.title("t-SNE Projection of Digits Dataset")
plt.show()

```

** Example Code: UMAP**

```python
import umap
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine

# Load data
data = load_wine()
X, y = data.data, data.target

# UMAP Reduction
reducer = umap.UMAP(n_components=2)
X_umap = reducer.fit_transform(X)

plt.scatter(X_umap[:,0], X_umap[:,1], c=y)
plt.title("UMAP Projection - Wine Dataset")
plt.show()

```

**When to use Manifold Learning?**
| Use case                            | Recommended                     |
| ----------------------------------- | ------------------------------- |
| Visualizing clusters in 2D or 3D    | ⭐ t-SNE / UMAP                  |
| Need interpretability               | ❌ Avoid (features lose meaning) |
| Non-linear structure exists         | YES                             |
| Feature preprocessing for ML models | UMAP > t-SNE                    |


# Autoencoder Methods (Deep Learning Dimensionality Reduction)

> A deep neural network learns to compress data into a smaller representation (encoder)
> and reconstruct it back (decoder). After training, only the encoder is used for projection.

**🧠 Key Idea**

- Learn a compact representation through self-supervised learning

- Preserve non-linear structure in the data

- Useful for feature extraction before classification models

**📌 Architecture Overview**
```
Input → Encoder → Bottleneck (Low-D Features) → Decoder → Reconstructed Input
```
- Encoder = reduces dimensionality

- Decoder = reconstructs input

- Bottleneck layer = final learned representation (features)

| Type                                | Best Use                                | Notes                           |
| ----------------------------------- | --------------------------------------- | ------------------------------- |
| **Basic Autoencoder**               | Non-linear dimensionality reduction     | Hard to interpret               |
| **Denoising Autoencoder (DAE)**     | Noise removal + better feature learning | Adds noise during training      |
| **Sparse Autoencoder**              | Extract only important features         | Encourages sparsity             |
| **Variational Autoencoder (VAE)**   | Generate new samples                    | Uses probabilistic latent space |
| **Convolutional Autoencoder (CAE)** | Images                                  | Preserves spatial features      |

**🔍 Strengths vs Weaknesses**

| Strengths                                       | Weaknesses                  |
| ----------------------------------------------- | --------------------------- |
| Handles complex non-linear data                 | Hard to interpret           |
| Works well with large/high-dimensional datasets | Requires GPU for efficiency |
| Output features often improve ML performance    | Training can be unstable    |

** 🧪 Example: Basic Autoencoder in Keras (MNIST)**
```python
from keras.layers import Input, Dense
from keras.models import Model
from keras.datasets import mnist
import numpy as np

# Load data
(x_train, _), (x_test, _) = mnist.load_data()
x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:]))) / 255.0
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:]))) / 255.0

# Define dimensions
input_dim = x_train.shape[1]
encoding_dim = 32  # bottleneck

# Build autoencoder
input_layer = Input(shape=(input_dim,))
encoded = Dense(encoding_dim, activation='relu')(input_layer)
decoded = Dense(input_dim, activation='sigmoid')(encoded)

autoencoder = Model(input_layer, decoded)
encoder = Model(input_layer, encoded)

autoencoder.compile(optimizer='adam', loss='binary_crossentropy')
autoencoder.fit(x_train, x_train, epochs=20, batch_size=256, shuffle=True)

# Use encoder for dimensionality reduction
X_train_reduced = encoder.predict(x_train)
X_test_reduced = encoder.predict(x_test)

```
**🎯 When to Use Autoencoders?**

| Scenario                                                    | Use?        |
| ----------------------------------------------------------- | ----------- |
| You need **non-linear** dimensionality reduction            | ✔️          |
| Working with **images, audio, or signals**                  | ✔️          |
| Need to preserve **meaningful features** for classification | ✔️          |
| Need interpretability of new features                       | ❌ Not ideal |

