"""Re-ranking from an expert's stars: stars and profiles passed over both train the model."""

import pandas as pd

from talent_ranker.config import FEEDBACK_WEIGHT
from talent_ranker.model import predict_fit, train_fit_model


class StarRanker:
    """Ranks profiles by fit, and re-ranks every time the expert stars one.

    Starring a profile says "this one is ideal" (label 1). The profiles listed above it were
    read and passed over, so they count as "not ideal" (label 0). These expert judgements
    replace the automatic labels of those profiles and count `feedback_weight` times as much.
    With `learn_from_passed_over=False`, only the stars are used (to measure what they add).
    `visible` marks the profiles shown to the recruiter (default: all); only those can be starred
    or passed over.
    """
    
    def __init__(
        self,
        features,
        auto_labels: pd.Series,
        feedback_weight: float = FEEDBACK_WEIGHT,
        learn_from_passed_over: bool = True,
        visible: pd.Series | None = None,
    ):
        self.features = features
        self.auto_labels = auto_labels
        self.feedback_weight = feedback_weight
        self.learn_from_passed_over = learn_from_passed_over
        self.visible = pd.Series(True, index=auto_labels.index) if visible is None else visible
        self.starred: list = []
        self.passed_over: set = set()
        self.fit = self._train()

    def ranking(self) -> pd.Series:
        """Fit of every profile, best first."""
        return self.fit.sort_values(ascending=False, kind="stable")

    def star(self, profile) -> None:
        """Mark `profile` as ideal, learn from it, and re-rank."""
        if profile in self.starred:
            return
        if not self.visible[profile]:
            raise ValueError(f"profile {profile} is not on the recruiter's list")
        rest = self.ranking().drop(self.starred).index
        reading_list = rest[self.visible[rest].to_numpy()]  # what the expert is reading
        if self.learn_from_passed_over:
            self.passed_over |= set(reading_list[: reading_list.get_loc(profile)])
            self.passed_over.discard(profile)
        self.starred.append(profile)
        self.fit = self._train()

    def training_labels(self) -> tuple[pd.Series, pd.Series]:
        """Automatic labels with the expert's judgements on top, and how much each row counts."""
        labels = self.auto_labels.astype("Float64")
        weights = pd.Series(1.0, index=labels.index)
        judgements = {**dict.fromkeys(self.passed_over, 0), **dict.fromkeys(self.starred, 1)}
        for profile, label in judgements.items():
            labels[profile] = label
            weights[profile] = self.feedback_weight
        return labels, weights

    def _train(self) -> pd.Series:
        labels, weights = self.training_labels()
        model = train_fit_model(self.features, labels, sample_weight=weights)
        return predict_fit(model, self.features, labels.index)