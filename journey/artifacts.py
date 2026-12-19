"""Where each phase saves what the next phase reads, and how to read it back."""
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @classmethod
    def from_notebooks_folder(cls, notebooks_folder: Path) -> "ProjectPaths":
        return cls(root=notebooks_folder.resolve().parent)

    @property
    def clean_data(self) -> Path:
        return self.root / "data" / "interim" / "rentals_clean.csv"

    @property
    def splits_folder(self) -> Path:
        return self.root / "data" / "splits"

    @property
    def train_split(self) -> Path:
        return self.splits_folder / "train.csv"

    @property
    def test_split(self) -> Path:
        return self.splits_folder / "test.csv"

    @property
    def split_facts(self) -> Path:
        return self.splits_folder / "split_facts.json"

    @property
    def preprocessor(self) -> Path:
        return self.splits_folder / "preprocessor_unfitted.joblib"

    @property
    def results_folder(self) -> Path:
        return self.root / "data" / "results"

    def metrics_file(self, name: str) -> Path:
        return self.results_folder / f"{name}.csv"


@dataclass(frozen=True)
class DataSplits:
    train: pd.DataFrame
    test: pd.DataFrame
    premium_threshold: float


def save_splits(splits: DataSplits, paths: ProjectPaths) -> None:
    paths.splits_folder.mkdir(parents=True, exist_ok=True)
    splits.train.to_csv(paths.train_split, index=False)
    splits.test.to_csv(paths.test_split, index=False)
    paths.split_facts.write_text(json.dumps({"premium_threshold": splits.premium_threshold}, indent=2))


def load_splits(paths: ProjectPaths) -> DataSplits:
    facts = json.loads(paths.split_facts.read_text())
    return DataSplits(
        train=pd.read_csv(paths.train_split),
        test=pd.read_csv(paths.test_split),
        premium_threshold=facts["premium_threshold"],
    )


def save_preprocessor(preprocessor, paths: ProjectPaths) -> None:
    """Saved unfitted: each model notebook clones it and fits its own copy on the training rows."""
    joblib.dump(preprocessor, paths.preprocessor)


def load_preprocessor(paths: ProjectPaths):
    return joblib.load(paths.preprocessor)


def save_metrics(metrics_table: pd.DataFrame, name: str, paths: ProjectPaths) -> None:
    """Each model notebook saves its scores so the final comparison can read them all."""
    paths.results_folder.mkdir(parents=True, exist_ok=True)
    metrics_table.to_csv(paths.metrics_file(name))


def load_metrics(name: str, paths: ProjectPaths) -> pd.DataFrame:
    return pd.read_csv(paths.metrics_file(name), index_col=0)
