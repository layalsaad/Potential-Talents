"""Honest checks for a model trained on few, automatic labels."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from talent_ranker.config import MODEL_C, RANDOM_STATE


def out_of_fold_fit(
    features,
    labels: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    C: float = MODEL_C,
    random_state: int = RANDOM_STATE,
) -> pd.Series:
    """Fit probability for each labelled row, predicted by a model that never saw its group.

    Rows in the same group (for example the same job title) always stay together, so a
    title can never be in training and testing at the same time.
    """
    has_label = labels.notna().to_numpy()
    y = labels[has_label].astype(int).to_numpy()
    cv = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    proba = cross_val_predict(
        LogisticRegression(C=C, max_iter=1000),
        features[has_label],
        y,
        groups=groups[has_label].to_numpy(),
        cv=cv,
        method="predict_proba",
    )[:, 1]
    return pd.Series(proba, index=labels.index[has_label], name="fit")


def bootstrap_stability(
    features,
    labels: pd.Series,
    n_rounds: int = 200,
    C: float = MODEL_C,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """How much the ranking moves when the model is trained on resampled labels.

    Each round draws the labelled rows with replacement, retrains, and compares the new
    ranking of all rows with the full model's ranking (Spearman: 1 = identical order).
    """
    has_label = labels.notna().to_numpy()
    full_model = LogisticRegression(C=C, max_iter=1000).fit(
        features[has_label], labels[has_label].astype(int).to_numpy()
    )
    full = pd.Series(full_model.predict_proba(features)[:, 1])
    labelled = np.flatnonzero(has_label)
    rng = np.random.default_rng(random_state)
    correlations = []
    for _ in range(n_rounds):
        sample = rng.choice(labelled, size=len(labelled), replace=True)
        y = labels.iloc[sample].astype(int).to_numpy()
        if len(set(y)) < 2:  # a resample with one class cannot train a model
            continue
        model = LogisticRegression(C=C, max_iter=1000).fit(features[sample], y)
        resampled = pd.Series(model.predict_proba(features)[:, 1])
        correlations.append(full.corr(resampled, method="spearman"))
    return np.array(correlations)




def average_precision(is_ideal_in_rank_order) -> float:
    """Mean of precision@k at every position k that holds an ideal profile (1 = all on top)."""
    is_ideal = np.asarray(is_ideal_in_rank_order, dtype=int)
    if is_ideal.sum() == 0:
        return np.nan
    precision_at_k = np.cumsum(is_ideal) / np.arange(1, len(is_ideal) + 1)
    return float(precision_at_k[is_ideal == 1].mean())


def simulate_expert(
    ranker,
    ideal: pd.Series,
    n_stars: int = 5,
    learn: bool = True,
    mistake_rate: float = 0.0,
    random_state: int | None = None,
) -> pd.DataFrame:
    """A simulated expert reads the list from the top and stars the first ideal profile.

    `ideal` is the expert's hidden taste (True/False per profile); the ranker never sees it.
    After every star, the rest of the list (starred profiles removed) is scored against it.
    With `learn=False` the ranking is never updated: the baseline to beat.
    With `mistake_rate`, that share of stars goes to a random non-ideal profile in the top 10.
    Pass a fresh ranker: it is changed by the simulation.
    """
    rng = np.random.default_rng(random_state)
    fixed_ranking = ranker.ranking()
    starred, rows = [], []
    for n in range(n_stars + 1):
        current = ranker.ranking() if learn else fixed_ranking
        rest = current.drop(starred).index
        is_ideal = ideal.loc[rest].to_numpy(dtype=bool)
        next_ideal = int(np.argmax(is_ideal)) + 1 if is_ideal.any() else None
        rows.append(
            {
                "stars": n,
                "average precision": average_precision(is_ideal),
                "next ideal at": next_ideal,
            }
        )
        if n == n_stars or next_ideal is None:
            break
        pick = rest[next_ideal - 1]
        wrong_picks = rest[:10][~is_ideal[:10]]
        if rng.random() < mistake_rate and len(wrong_picks) > 0:
            pick = rng.choice(wrong_picks)
        starred.append(pick)
        if learn:
            ranker.star(pick)
    return pd.DataFrame(rows).set_index("stars")