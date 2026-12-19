"""Which column plays which role. Every model notebook reads the same contract."""
from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    numeric: tuple
    categorical: tuple
    text: str
    regression_target: str
    classification_target: str

    @property
    def input_columns(self) -> list:
        return [*self.numeric, *self.categorical, self.text]


RENTAL_FEATURES = FeatureSpec(
    numeric=("area", "construction_year", "rooms", "bathrooms", "garden_area_m2"),
    categorical=("balcony", "storage", "parking", "furnished", "garage", "garden", "energy", "neighborhood"),
    text="facilities",
    regression_target="rent",
    classification_target="is_premium",
)
