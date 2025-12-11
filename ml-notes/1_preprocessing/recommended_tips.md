# Sequential steps
Thinking of feature engineering as a blueprint forces us to think of the ordering
of our preprocessing steps. Although each particular problem requires you
to think of the eﬀects of sequential preprocessing, there are some general
suggestions that you should consider:
• If using a log or Box-Cox transformation, don’t center the data ﬁrst or do
any operations that might make the data non-positive. Alternatively, use the
Yeo-Johnson transformation so you don’t have to worry about this.
• One-hot or dummy encoding typically results in sparse data which many
algorithms can operate eﬃciently on. If you standardize sparse data you will
create dense data and you loose the computational eﬃciency. Consequently,
it’s often preferred to standardize your numeric features and then one-
hot/dummy encode.
• If you are lumping infrequently occurring categories together, do so before
one-hot/dummy encoding.
• Although you can perform dimension reduction procedures on categorical
features, it is common to primarily do so on numeric features when doing so
for feature engineering purposes.


While your project’s needs may vary, here is a suggested order of potential
steps that should work for most problems:

1. Filter out zero or near-zero variance features.
2. Perform imputation if required.
3. Normalize to resolve numeric feature skewness.
4. Standardize (center and scale) numeric features.
5. Perform dimension reduction (e.g., PCA) on numeric features.
6. One-hot or dummy encode categorical features.











- Cyclical Encoding (sin/cos) for Monthes columns.
