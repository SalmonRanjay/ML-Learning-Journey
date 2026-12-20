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

## v2: one growing notebook, class-based (`opus_notebooks/`)

v2 retells the same journey as **one notebook that grows the way a developer builds one file**. Each phase copies the previous notebook under the next name and adds only the new work below it, so `09_neural_net_classification.ipynb` contains every phase and runs top to bottom on its own. Each stage is frozen on its own branch, and each branch keeps the earlier files:

| Branch | Notebook added |
|---|---|
| `v2/01-data-import` | `opus_notebooks/01_data_import.ipynb` |
| `v2/02-data-quality` | `opus_notebooks/02_data_quality.ipynb` |
| `v2/03-eda` | `opus_notebooks/03_exploratory_analysis.ipynb` |
| `v2/04-cleaning-features` | `opus_notebooks/04_cleaning_and_features.ipynb` |
| `v2/05-preprocessing-pipeline` | `opus_notebooks/05_preprocessing_pipeline.ipynb` |
| `v2/06-regression-models` | `opus_notebooks/06_regression_models.ipynb` |
| `v2/07-classification-models` | `opus_notebooks/07_classification_models.ipynb` |
| `v2/08-neural-net-regression` | `opus_notebooks/08_neural_net_regression.ipynb` |
| `v2/09-neural-net-classification` | `opus_notebooks/09_neural_net_classification.ipynb` |

To see what a phase added, diff two consecutive notebooks on the last branch, or open the newer one and scroll to its `# Phase 0N` heading.

The work is done by small classes in Spring Boot style roles: `ProjectConfig` (configuration), `FileManager` (the only class that touches disk), services such as `DataLoader`, `QualityInspector`, `DataCleaner`, `RegressionEvaluator` and `Trainer`, factories such as `PreprocessorFactory`, and `*Plotter` classes that only draw. Later phases reuse earlier classes unchanged, so no shared `journey/` package is needed. v2 writes its outputs to `data_v2/`; the v1 notebooks, `journey/` and `data/` are untouched. The coding rules are in `CLAUDE.md`.
