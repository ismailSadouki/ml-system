## ⚙️ When to Use
- Always check for duplicates after loading or merging data.
- Before feature engineering or train-test split.
- Note: if u dont remove them they may appear in train and test data.

## When removing duplicates can hurt performance
Sometimes, duplicates aren’t errors, they are real repetitions that represent frequency information.

For example:

In a customer churn dataset, if 50 customers have exactly the same features and all churned, that repetition is real evidence of a pattern.

In text classification, duplicate texts may reflect common phrases that your model should learn as important.

In imbalanced datasets, duplicates can help the model “see” more examples of a minority class.

🚫 Removing them in such cases reduces the true signal — leading to underfitting or poorer

# Rule of thump 
Always do two experiments:

Train with duplicates.

Train without duplicates.

#### Count Duplicates
```python
X.duplicated().sum()
```


#### Identify Duplicate Rows
```python
duplicates = X.duplicated()
X[duplicates]
```

#### Remove Duplicates
```python 
X = X.drop_duplicates()
```

#### Drop Based on Subset of Columns
```python
X = X.drop_duplicates(subset=["column1", "column2"])
```