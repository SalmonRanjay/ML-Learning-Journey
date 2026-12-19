# ML Learning Journey: Amsterdam rentals, from CSV to neural network

My AI/ML term in one project. I take one dataset, Amsterdam apartment listings, and work it the way a developer would: import it, check its quality, explore it, clean it, build a scikit-learn pipeline, train classical models, and then solve the same two problems with neural networks.

Two problems, one dataset:

- **Regression:** predict the monthly `rent` in euros.
- **Classification:** predict whether a listing is *premium* (rent above the training-set median).

I picked this dataset because it has all three kinds of features that need different handling:

| Kind | Columns | How classical models see it | How the neural net sees it |
|---|---|---|---|
| Numerical | `area`, `rooms`, `bathrooms`, `construction_year`, `garden_area_m2` | imputed + `StandardScaler` | scaled floats |
| Categorical | `energy`, `neighborhood`, `balcony`, `furnished`, ... | `OneHotEncoder` | one `nn.Embedding` per column |
| Text | `facilities` ("Shower, Bath, Toilet, Lift") | `TfidfVectorizer` | token ids, `nn.Embedding` + mean pooling |

## How to walk the journey

Every phase lives on its own branch, and each branch builds on the one before it. Start on `main`, then switch forward:

```bash
git switch main
git switch 02-data-quality
```

`git branch` lists them all. To see exactly what a phase added, compare it with the previous one:

```bash
git diff 05-preprocessing-pipeline 06-regression-models --stat
```

| Branch | Notebook | What I learn there |
|---|---|---|
| `main` | `01_data_import.ipynb` | Load the CSV, list columns, dtypes, shapes, sort features into numeric / categorical / text |
| `02-data-quality` | `02_data_quality.ipynb` | Missing values, duplicate rows, statistical summary |
| `03-eda` | `03_exploratory_analysis.ipynb` | Distributions, outliers, correlation matrix, categories and text against rent |
| `04-cleaning-features` | `04_cleaning_and_features.ipynb` | Fix bad values, parse garden size, turn facilities into tokens, drop leaky/ID columns |
| `05-preprocessing-pipeline` | `05_preprocessing_pipeline.ipynb` | Train/test split, `ColumnTransformer`: scaling, one-hot, TF-IDF, `Pipeline` |
| `06-regression-models` | `06_regression_models.ipynb` | Linear Regression, SVR, KNN regressor: MAE, RMSE, R², residual plots |
| `07-classification-models` | `07_classification_models.ipynb` | Logistic Regression, SVM, KNN, K-Means: accuracy, precision, recall, F1, ROC AUC |
| `08-neural-net-regression` | `08_neural_net_regression.ipynb` | Embedding layers for categories and text, concatenation in `forward`, loss per epoch |
| `09-neural-net-classification` | `09_neural_net_classification.ipynb` | Same network with a classification head, final comparison of every model |

Each notebook reads what the previous one saved (under `data/`), so a phase runs on its own once you are on its branch. Outputs are committed, so you can read them without running anything.

## Running it

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```

## Code style

Code follows Clean Code: small single-purpose functions with descriptive names, dataclasses instead of long parameter lists, no flag arguments. Each notebook opens with a **toolbox** cell holding the functions it introduces; the cells below call them. When two notebooks need the same code, it moves into the small `journey/` package instead of being copied, and the branch where that happens says so.
