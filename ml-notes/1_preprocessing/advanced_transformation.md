# Gaussianization Using Flow Models — Competition Essentials

## 1️⃣ What is Gaussianization?
Gaussianization transforms a feature (or full feature space) into a **Gaussian (normal) distribution**.  
Using **normalizing flow models**, this transformation becomes **learned**, flexible, and invertible.

Normalizing flows learn:
\[
z = f(x) \quad \text{such that } z \sim \mathcal{N}(0, I)
\]
where \(f\) is a sequence of invertible transformations.

You get:
- Features with **Gaussian-like distribution**
- Better behavior for many models
- Ability to map back to original space if needed

---

## 2️⃣ Why Use Flow-Based Gaussianization?
Flows can remove:
- Heavy skew  
- Multi-modality  
- Complex nonlinear structure  
- Outliers  
- Heteroscedasticity  

Much stronger than:
- Yeo–Johnson  
- Box–Cox  
- RankGauss  
- Standard scaling  

---

## 3️⃣ Use Case
- Data with very complex distributions  
- When linear models or neural networks underperform due to messy features  
- When you want **powerful nonlinear preprocessing**  
- Especially useful in:
  - Pricing datasets  
  - Financial datasets  
  - Insurance datasets  
  - Noisy real-world datasets

---

## 4️⃣ Strengths
- Removes complex distributional artifacts  
- Makes features **closer to normal**, improving:
  - ✔ Linear regression  
  - ✔ Bayesian models  
  - ✔ MLPs  
  - ✔ Kernel models  
- Can drastically stabilize training  
- Can be done feature-wise or multidimensionally  
- Learnable → adapts to dataset structure  

---

## 5️⃣ Weaknesses
- Requires a flow model (e.g., RealNVP, NICE, Glow).  
- Slower than classical transforms.  
- Overkill for simple datasets.  
- Tree-based models (LightGBM, CatBoost) may not benefit much.  
- Adds pipeline complexity.

---

## 6️⃣ Metrics / Impact
Expected improvements in:
- **R²**  
- **RMSE / MAE**  
- **CV stability**  
- **Neural network convergence**  
- **Linear model performance after transformation**

Often provides **big gains** when data is highly messy, nonlinear, or multimodal.

---

## 7️⃣ Competition Strategy
Use when:
- ✔ Neural networks or linear models struggle  
- ✔ Extremely skewed or irregular features  
- ✔ Hard tabular dataset (e.g., insurance loss/kaggle challenges)  
- ✔ You want model-agnostic transformations

Avoid when:
- ❌ Only using tree models  
- ❌ Dataset is simple or already well-behaved  
- ❌ You can't afford additional training time  


**Popular flow architectures used for Gaussianization:**
- RealNVP (NICE / coupling layers)
- MAF – Masked Autoregressive Flow
- IAF – Inverse Autoregressive Flow
- NSF – Neural Spline Flow
- Glow
- FlowMatching / Diffusion flows (newer but similar idea)
- 
**These models:**

- Learn correlations across features
- Learn nonlinear transforms
- Make the entire dataset look like a multivariate Normal

⭐ Why it’s powerful?

✔ remove skewness
✔ remove covariances
✔ remove heavy tails
✔ Gaussianize everything jointly
✔ make linear models behave like deep models

**This is why flows are used for:**

- generative modeling

- density estimation

- tabular ML competitions (rare, but very effective)

- transforming data for downstream tasks


**When to use flow Gaussianization in tabular ML?**

✔ You have messy, heavy-tailed numeric distributions
✔ You want a model that assumes Gaussianity
✔ You want to reduce feature engineering complexity

❌ Do NOT use it when:
- you are using tree models (XGBoost, LightGBM, CatBoost) → they do NOT benefit
- or very small training sets (flows take time to train)

### 🏗 How to actually use Gaussianization with flows (PyTorch)
Example using RealNVP (simple, fast for tabular):

```python
num_cols = X_train.select_dtypes(include=['float64', 'int64']).columns.tolist()
X_train_num = X_train[num_cols].values.astype('float32')
```

Define a Normalizing Flow

This is a minimal RealNVP architecture:

```python
import torch
from nflows.flows import Flow
from nflows.transforms import CompositeTransform, AffineCouplingTransform, ReversePermutation
from nflows.distributions import StandardNormal
from nflows.nn.nets import ResidualNet  # correct import

# -------------------------------
# 1. Prepare numeric data
# -------------------------------
num_cols = X_train_num.select_dtypes(include=['float64', 'int64']).columns.tolist()

x_train_np = X_train_num[num_cols].to_numpy().astype('float32')
x_test_np = X_test[num_cols].to_numpy().astype('float32')

x_train_t = torch.tensor(x_train_np)
x_test_t = torch.tensor(x_test_np)

D = x_train_t.shape[1]  # number of features

# -------------------------------
# 2. Build RealNVP-like flow
# -------------------------------
num_coupling_layers = 6
transforms = []

for i in range(num_coupling_layers):
    # Affine coupling layer
    transforms.append(
        AffineCouplingTransform(
            mask=torch.arange(D) % 2,
            transform_net_create_fn=lambda in_features, out_features: ResidualNet(
                in_features, out_features, hidden_features=64, context_features=None
            )
        )
    )
    # Permutation layer
    transforms.append(ReversePermutation(features=D))

transform = CompositeTransform(transforms)
base_dist = StandardNormal([D])
flow = Flow(transform, base_dist)

# -------------------------------
# 3. Train the flow
# -------------------------------
optimizer = torch.optim.Adam(flow.parameters(), lr=1e-3)

for epoch in range(150):
    optimizer.zero_grad()
    loss = -flow.log_prob(x_train_t).mean()
    loss.backward()
    optimizer.step()
    
    if epoch % 25 == 0:
        print(f"Epoch {epoch}, loss: {loss.item():.4f}")

# -------------------------------
# 4. Transform data (Gaussianize)
# -------------------------------
with torch.no_grad():
    Z_train = flow._transform.forward(x_train_t)[0].numpy()
    Z_test = flow._transform.forward(x_test_t)[0].numpy()

print("Gaussianization done. Shapes:", Z_train.shape, Z_test.shape)

```
Now, Z_train is multivariate standard normal 🤯.

**Result**

You now have a perfectly Gaussianized dataset:

- All features are ~ N(0,1)
- No skew
- No heavy tails
- Joint relationships removed
- Linear models perform much better
- PCA becomes optimal

Should you scale after Gaussianization?

No. Flows output already-standardized Gaussian data


---

### TL;DR
- **Gaussianization with flow models = advanced feature normalization using normalizing flows.**  
- Extremely powerful for fixing complex distributions.  
- Big gains for **linear/MLP/kernel models**, minimal effect for **trees**.
