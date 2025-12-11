
## Polynomial Features

- Linear algorithms (like linear regression and logistic regression) respond well to polynomial features.  
- Polynomial regression extends linear models by adding predictors obtained by raising each original predictor to a power.  
  Example: cubic regression uses X, X², X³ as predictors to fit non-linear patterns.

---

## 23.3 Polynomial Feature Transform

```python
# perform a polynomial features transform of the dataset
from sklearn.preprocessing import PolynomialFeatures

trans = PolynomialFeatures(degree=2)
data = trans.fit_transform(data)
```
- interaction_only=True: Only includes raw values (degree 1) and interactions between pairs of features. Defaults to False.
- include_bias=True: Includes a bias column. Defaults to True.


## Effect of Polynomial Degree
We can vary the degree and observe the resulting number of features:
```python
from matplotlib import pyplot
from sklearn.preprocessing import PolynomialFeatures

num_features = list()
degrees = [i for i in range(1, 6)]
for d in degrees:
    trans = PolynomialFeatures(degree=d)
    data = trans.fit_transform(X)
    num_features.append(data.shape[1])
    print('Degree: %d, Features: %d' % (d, data.shape[1]))

# plot degree vs number of features
pyplot.plot(degrees, num_features)
pyplot.show()

```

**Tips:**
- More features can lead to overfitting and worse results.

- Treat the polynomial degree as a hyperparameter and test different values.

## Polynomial Features for Model Evaluation
```python
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.neighbors import KNeighborsClassifier
from numpy import mean, std
import matplotlib.pyplot as pyplot

# get a list of models to evaluate
def get_models():
    models = dict()
    for d in range(1,5):
        trans = PolynomialFeatures(degree=d)
        model = KNeighborsClassifier()
        models[str(d)] = Pipeline(steps=[('t', trans), ('m', model)])
    return models

# evaluate a given model using cross-validation
def evaluate_model(model, X, y):
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=1)
    scores = cross_val_score(model, X, y, scoring='accuracy', cv=cv, n_jobs=-1)
    return scores

# define dataset
X, y = get_dataset('sonar.csv')  # replace with your dataset

# evaluate models
models = get_models()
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