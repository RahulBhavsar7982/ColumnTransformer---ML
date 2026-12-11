# ColumnTransformer in Scikit-Learn

A hands-on Jupyter notebook that shows how to apply **different preprocessing steps to different columns** of a dataset, first the manual way, then the clean way using scikit-learn's `ColumnTransformer`.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

---

## Overview

Real datasets mix numeric columns, ordered categories, unordered categories and missing values, and each needs its own treatment. Doing this by hand means transforming every column separately and stitching the results together. `ColumnTransformer` lets you define all of it in one object.

This notebook uses a small **COVID toy dataset** to compare both approaches.

## Dataset

`covid_toy.csv` has 100 rows with these columns:

| Column      | Type                        | Preprocessing used          |
| ----------- | --------------------------- | --------------------------- |
| `age`       | Numeric                     | Passed through unchanged    |
| `gender`    | Categorical (no order)      | One-Hot Encoding            |
| `fever`     | Numeric, 10 missing values  | `SimpleImputer`             |
| `cough`     | Categorical (Mild < Strong) | Ordinal Encoding            |
| `city`      | Categorical (no order)      | One-Hot Encoding            |
| `has_covid` | Target (Yes / No)           | Not transformed             |

## What the Notebook Covers

1. **Loading and inspecting the data:** `head()` and a check for missing values.
2. **Train/test split:** 80/20 split of features and target.
3. **The manual approach (without ColumnTransformer):**
   - `SimpleImputer` on `fever`
   - `OrdinalEncoder` on `cough` with explicit order `Mild`, `Strong`
   - `OneHotEncoder(drop='first')` on `gender` and `city`
   - Extracting `age` and joining everything with `np.concatenate`
4. **The ColumnTransformer approach:** the same three transformations declared in a single object, with `remainder='passthrough'` to keep `age`.
5. **Verifying the output shape:** both methods give 7 columns (fever, cough, gender, 3 city columns, age).

## Key Takeaways

- `ColumnTransformer` replaces many manual steps with **one object**, which is less error-prone and easier to read.
- Each transformer is defined as `(name, transformer, columns)`.
- `remainder='passthrough'` keeps the columns you didn't mention (here `age`), while the default `'drop'` removes them.
- **Fit on the training data only** (`fit_transform`), then use **`transform`** on the test data so the test set never influences what the transformers learn.
- `ColumnTransformer` can be placed inside a `Pipeline`, together with a model, to build a complete workflow.

## Tech Stack

- Python
- NumPy
- Pandas
- scikit-learn

## Project Structure

```
.
├── day28-ColumnTransfromer.ipynb   # Main notebook
├── covid_toy.csv                   # Dataset
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/RahulBhavsar7982/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install the dependencies**
   ```bash
   pip install numpy pandas scikit-learn jupyter
   ```

3. **Launch the notebook**
   ```bash
   jupyter notebook day28-ColumnTransfromer.ipynb
   ```

> **Note:** Make sure `covid_toy.csv` is in the same folder as the notebook and read it with `pd.read_csv('covid_toy.csv')`. The `sparse_output` argument in `OneHotEncoder` requires scikit-learn 1.2 or newer.

## Example

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

transformer = ColumnTransformer(transformers=[
    ('tnf1', SimpleImputer(), ['fever']),
    ('tnf2', OrdinalEncoder(categories=[['Mild', 'Strong']]), ['cough']),
    ('tnf3', OneHotEncoder(sparse_output=False, drop='first'), ['gender', 'city'])
], remainder='passthrough')

X_train_transformed = transformer.fit_transform(X_train)
X_test_transformed = transformer.transform(X_test)
```

## Author

**Rahul Bhavsar**
B.Sc. Computer Science student | Aspiring Data Scientist
GitHub: [@RahulBhavsar7982](https://github.com/RahulBhavsar7982)

## Next Steps

- Put the `ColumnTransformer` and a classifier into a single `Pipeline`
- Train a model to predict `has_covid` and evaluate it
- Use `handle_unknown='ignore'` in the encoder for unseen categories

---

If you found this useful, consider giving the repo a star.
