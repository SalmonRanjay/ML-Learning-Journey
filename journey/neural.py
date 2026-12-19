"""Building blocks for the rental neural networks: encoding, dataset, network and training loop.

Written inline in notebook 08, moved here in phase 09 when the classification network needed
exactly the same pieces.
"""
import copy
from dataclasses import dataclass, field
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from journey.features import FeatureSpec

UNKNOWN_CATEGORY_INDEX = 0
PADDING_INDEX = 0
UNKNOWN_TOKEN_INDEX = 1


# ---------------------------------------------------------------- turning columns into integers

class CategoryVocabulary:
    """Gives each category of one column an integer index.

    Index 0 is shared by categories too rare to learn from and by categories never seen in
    training, so a new neighbourhood in the test set still gets a valid index.
    """

    def __init__(self, minimum_count: int):
        self.minimum_count = minimum_count
        self.index_of = {}

    def fit(self, values: pd.Series) -> "CategoryVocabulary":
        counts = values.value_counts()
        frequent_categories = sorted(counts[counts >= self.minimum_count].index)
        self.index_of = {category: index for index, category in enumerate(frequent_categories, start=1)}
        return self

    @property
    def size(self) -> int:
        """Rows the embedding table needs: one per known category plus the shared unknown row."""
        return len(self.index_of) + 1

    def encode(self, values: pd.Series) -> np.ndarray:
        return values.map(self.index_of).fillna(UNKNOWN_CATEGORY_INDEX).astype(np.int64).to_numpy()


class TokenVocabulary:
    """Gives each facility token an index: 0 = padding, 1 = unknown token, 2 onward = known tokens."""

    def __init__(self):
        self.index_of = {}

    def fit(self, texts: pd.Series) -> "TokenVocabulary":
        tokens = sorted({token for text in texts for token in text.split()})
        self.index_of = {token: index for index, token in enumerate(tokens, start=2)}
        return self

    @property
    def size(self) -> int:
        return len(self.index_of) + 2

    def encode_text(self, text: str) -> list:
        return [self.index_of.get(token, UNKNOWN_TOKEN_INDEX) for token in text.split()]

    def encode(self, texts: pd.Series, sequence_length: int) -> np.ndarray:
        """Every text becomes a row of exactly `sequence_length` ids, right-padded with 0."""
        # Why: a batch is one rectangular tensor, so listings with 1 facility and with 6
        # facilities must have the same length. Padding fills the gap; the model ignores it.
        padded = np.full((len(texts), sequence_length), PADDING_INDEX, dtype=np.int64)
        for row, text in enumerate(texts):
            token_ids = self.encode_text(text)[:sequence_length]
            padded[row, :len(token_ids)] = token_ids
        return padded


@dataclass(frozen=True)
class EncodedRentals:
    """The three model inputs as NumPy arrays, one row per listing."""
    numeric: np.ndarray      # float32, [rows, numeric columns]
    categorical: np.ndarray  # int64,   [rows, categorical columns]
    tokens: np.ndarray       # int64,   [rows, sequence length]


class RentalEncoder:
    """Learns every input conversion from the training rows, then applies the same one to any rows."""

    def __init__(self, features: FeatureSpec, minimum_category_count: int):
        self.features = features
        self.minimum_category_count = minimum_category_count

    def fit(self, rentals: pd.DataFrame) -> "RentalEncoder":
        self.numeric_transformer_ = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        self.numeric_transformer_.fit(rentals[list(self.features.numeric)])
        self.category_vocabularies_ = {
            column: CategoryVocabulary(self.minimum_category_count).fit(rentals[column])
            for column in self.features.categorical
        }
        texts = rentals[self.features.text]
        self.token_vocabulary_ = TokenVocabulary().fit(texts)
        self.sequence_length_ = int(texts.str.split().str.len().max())
        return self

    def transform(self, rentals: pd.DataFrame) -> EncodedRentals:
        return EncodedRentals(
            numeric=self.numeric_transformer_.transform(rentals[list(self.features.numeric)]).astype(np.float32),
            categorical=np.column_stack([vocabulary.encode(rentals[column])
                                         for column, vocabulary in self.category_vocabularies_.items()]),
            tokens=self.token_vocabulary_.encode(rentals[self.features.text], self.sequence_length_),
        )

    @property
    def category_sizes(self) -> list:
        return [vocabulary.size for vocabulary in self.category_vocabularies_.values()]


# ---------------------------------------------------------------- validation split

def split_off_validation(train_rentals: pd.DataFrame, share: float, seed: int) -> tuple:
    """Carve a validation set out of the training rows, stratified on rent quintiles."""
    # Why: a network needs rows it never trains on to decide when to stop; the test set
    # stays untouched so the final scores compare fairly with the classical models.
    rent_quintile = pd.qcut(train_rentals["rent"], q=5, labels=False)
    return train_test_split(train_rentals, test_size=share, random_state=seed, stratify=rent_quintile)


# ---------------------------------------------------------------- PyTorch dataset

class RentalDataset(Dataset):
    """Hands PyTorch one listing at a time as (dict of input tensors, target tensor)."""

    def __init__(self, encoded: EncodedRentals, targets: np.ndarray):
        self.numeric = torch.from_numpy(encoded.numeric)
        self.categorical = torch.from_numpy(encoded.categorical)
        self.tokens = torch.from_numpy(encoded.tokens)
        self.targets = torch.from_numpy(np.asarray(targets, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        inputs = {"numeric": self.numeric[index], "categorical": self.categorical[index], "tokens": self.tokens[index]}
        return inputs, self.targets[index]


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    validation: DataLoader
    test: DataLoader


def make_loaders(datasets: dict, batch_size: int, seed: int) -> DataLoaders:
    """Only the training loader shuffles: a new order each epoch, the same order on every run."""
    shuffle_generator = torch.Generator().manual_seed(seed)
    return DataLoaders(
        train=DataLoader(datasets["train"], batch_size=batch_size, shuffle=True, generator=shuffle_generator),
        validation=DataLoader(datasets["validation"], batch_size=batch_size),
        test=DataLoader(datasets["test"], batch_size=batch_size),
    )


# ---------------------------------------------------------------- the network

def embedding_size_for(category_count: int) -> int:
    """Rule of thumb: about half the number of categories, capped at 16 dimensions."""
    return min(16, (category_count + 1) // 2)


@dataclass(frozen=True)
class NetworkShape:
    numeric_count: int
    category_sizes: list
    token_vocabulary_size: int
    token_embedding_size: int = 8
    hidden_sizes: tuple = (128, 64)
    dropout: float = 0.2


def build_mlp(input_size: int, hidden_sizes: tuple, dropout: float) -> nn.Sequential:
    """Linear -> ReLU -> Dropout for each hidden size, then one output number."""
    layers = []
    for hidden_size in hidden_sizes:
        layers += [nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Dropout(dropout)]
        input_size = hidden_size
    layers.append(nn.Linear(input_size, 1))
    return nn.Sequential(*layers)


class TabularTextNet(nn.Module):
    """Numbers, categories and text in, one number out.

    Each categorical column has its own embedding table, the facility tokens share one
    embedding table, and the three kinds of input are concatenated into one vector
    before the fully connected layers.
    """

    def __init__(self, shape: NetworkShape):
        super().__init__()
        self.category_embeddings = nn.ModuleList(
            nn.Embedding(size, embedding_size_for(size)) for size in shape.category_sizes)
        self.token_embedding = nn.Embedding(shape.token_vocabulary_size, shape.token_embedding_size,
                                            padding_idx=PADDING_INDEX)
        combined_size = (shape.numeric_count
                         + sum(embedding.embedding_dim for embedding in self.category_embeddings)
                         + shape.token_embedding_size)
        self.head = build_mlp(combined_size, shape.hidden_sizes, shape.dropout)

    def embed_categories(self, categorical: torch.Tensor) -> torch.Tensor:
        """[batch, columns] of ints -> one [batch, dim] vector per column, glued side by side."""
        per_column = [embedding(categorical[:, column]) for column, embedding in enumerate(self.category_embeddings)]
        return torch.cat(per_column, dim=1)

    def embed_text(self, tokens: torch.Tensor) -> torch.Tensor:
        """[batch, sequence] of ids -> [batch, sequence, dim] -> average of the real tokens -> [batch, dim]."""
        token_vectors = self.token_embedding(tokens)
        # Why: padding rows of the table are zeros, but dividing by the padded length would
        # still shrink the average for short lists, so I divide by the count of real tokens.
        is_real_token = (tokens != PADDING_INDEX).unsqueeze(-1).float()
        real_token_count = is_real_token.sum(dim=1).clamp(min=1)
        return (token_vectors * is_real_token).sum(dim=1) / real_token_count

    def combine_inputs(self, numeric, categorical, tokens) -> torch.Tensor:
        """The key step: three differently shaped inputs become one [batch, features] matrix."""
        return torch.cat([numeric, self.embed_categories(categorical), self.embed_text(tokens)], dim=1)

    def forward(self, numeric, categorical, tokens) -> torch.Tensor:
        return self.head(self.combine_inputs(numeric, categorical, tokens)).squeeze(-1)


def run_model(model: nn.Module, inputs: dict) -> torch.Tensor:
    return model(inputs["numeric"], inputs["categorical"], inputs["tokens"])


# ---------------------------------------------------------------- training

@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int = 300
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    patience: int = 25


@dataclass(frozen=True)
class TrainingTask:
    """What 'good' means for one problem: the loss to minimise and a readable metric to watch."""
    loss_function: nn.Module
    metric_name: str
    metric: Callable  # (model outputs, targets) as NumPy arrays -> float


@dataclass
class TrainingHistory:
    train_loss: list = field(default_factory=list)
    validation_loss: list = field(default_factory=list)
    validation_metric: list = field(default_factory=list)
    best_epoch: int = 0


class EarlyStopping:
    """Keeps the weights from the best validation epoch; signals a stop after `patience` epochs without improvement."""

    def __init__(self, patience: int):
        self.patience = patience
        self.best_loss = float("inf")
        self.best_state = None
        self.epochs_without_improvement = 0

    def update(self, validation_loss: float, model: nn.Module) -> None:
        if validation_loss < self.best_loss:
            self.best_loss = validation_loss
            self.best_state = copy.deepcopy(model.state_dict())
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

    @property
    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience


def train_one_epoch(model: nn.Module, loader: DataLoader, task: TrainingTask, optimizer) -> float:
    """One pass over the training rows: forward, loss, backward, update, batch by batch."""
    model.train()
    total_loss = 0.0
    for inputs, targets in loader:
        optimizer.zero_grad()
        loss = task.loss_function(run_model(model, inputs), targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(targets)
    return total_loss / len(loader.dataset)


def predict_outputs(model: nn.Module, loader: DataLoader) -> tuple:
    """Raw model outputs and targets for every row, with dropout off and no gradients."""
    model.eval()
    outputs, targets = [], []
    with torch.no_grad():
        for inputs, batch_targets in loader:
            outputs.append(run_model(model, inputs))
            targets.append(batch_targets)
    return torch.cat(outputs).numpy(), torch.cat(targets).numpy()


def evaluate_epoch(model: nn.Module, loader: DataLoader, task: TrainingTask) -> tuple:
    outputs, targets = predict_outputs(model, loader)
    loss = task.loss_function(torch.from_numpy(outputs), torch.from_numpy(targets)).item()
    return loss, task.metric(outputs, targets)


def fit_model(model: nn.Module, loaders: DataLoaders, task: TrainingTask, config: TrainingConfig) -> TrainingHistory:
    """Train until the validation loss stops improving, then restore the best weights."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    early_stopping = EarlyStopping(config.patience)
    history = TrainingHistory()
    for _ in range(config.max_epochs):
        history.train_loss.append(train_one_epoch(model, loaders.train, task, optimizer))
        validation_loss, validation_metric = evaluate_epoch(model, loaders.validation, task)
        history.validation_loss.append(validation_loss)
        history.validation_metric.append(validation_metric)
        early_stopping.update(validation_loss, model)
        if early_stopping.should_stop:
            break
    model.load_state_dict(early_stopping.best_state)
    history.best_epoch = int(np.argmin(history.validation_loss)) + 1
    return history


def plot_training_history(history: TrainingHistory, task: TrainingTask, title: str) -> None:
    """Loss per epoch for train and validation, and the validation metric, with the restored epoch marked."""
    epochs = range(1, len(history.train_loss) + 1)
    figure, (loss_axis, metric_axis) = plt.subplots(1, 2, figsize=(12, 3.8))
    loss_axis.plot(epochs, history.train_loss, label="train loss")
    loss_axis.plot(epochs, history.validation_loss, label="validation loss")
    metric_axis.plot(epochs, history.validation_metric, color="#4c9a2a")
    for axis in (loss_axis, metric_axis):
        axis.axvline(history.best_epoch, linestyle="--", color="grey", label=f"best epoch ({history.best_epoch})")
        axis.set_xlabel("epoch")
    loss_axis.set_ylabel("loss")
    loss_axis.set_title(f"{title}: loss per epoch")
    loss_axis.legend()
    metric_axis.set_ylabel(task.metric_name)
    metric_axis.set_title(f"{title}: validation {task.metric_name} per epoch")
    plt.tight_layout()
    plt.show()
