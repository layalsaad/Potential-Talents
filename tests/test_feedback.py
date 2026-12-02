import numpy as np
import pandas as pd
import pytest

from talent_ranker.evaluation import average_precision, simulate_expert
from talent_ranker.feedback import StarRanker
from talent_ranker.model import tfidf_features


@pytest.fixture
def titles():
    return pd.Series(
        [
            "Aspiring Human Resources Analyst",
            "Aspiring Human Resources Manager",
            "Seeking Human Resources Role",
            "Human Resources Generalist",
            "Human Resources Director",
            "English Teacher",
            "Math Teacher",
        ],
        index=list("abcdefg"),
    )


@pytest.fixture
def ranker(titles):
    features, _ = tfidf_features(titles)
    auto_labels = pd.Series([1, 1, 1, pd.NA, pd.NA, 0, 0], index=titles.index, dtype="Int64")
    return StarRanker(features, auto_labels)


def test_starring_records_the_star_and_the_profiles_passed_over(ranker):
    reading_list = ranker.ranking().index.tolist()
    target = "d"  # a working HR profile the automatic labels never called a fit
    position = reading_list.index(target)
    ranker.star(target)
    assert ranker.starred == [target]
    assert ranker.passed_over == set(reading_list[:position])
    labels, weights = ranker.training_labels()
    assert labels[target] == 1 and weights[target] == ranker.feedback_weight
    assert all(labels[p] == 0 for p in ranker.passed_over)


def test_stars_only_mode_ignores_profiles_passed_over(titles):
    features, _ = tfidf_features(titles)
    auto_labels = pd.Series([1, 1, 1, pd.NA, pd.NA, 0, 0], index=titles.index, dtype="Int64")
    ranker = StarRanker(features, auto_labels, learn_from_passed_over=False)
    ranker.star("d")
    assert ranker.starred == ["d"]
    assert ranker.passed_over == set()


def test_starring_moves_similar_profiles_up(ranker):
    before = ranker.ranking().index.get_loc("e")
    ranker.star("d")  # "Human Resources Generalist" -> the other working HR title should rise
    after = ranker.ranking().index.get_loc("e")
    assert after < before


def test_starring_twice_changes_nothing(ranker):
    ranker.star("d")
    fit = ranker.fit.copy()
    ranker.star("d")
    assert ranker.starred == ["d"]
    pd.testing.assert_series_equal(ranker.fit, fit)


def test_average_precision():
    assert average_precision([1, 0, 1, 0]) == pytest.approx(5 / 6)
    assert average_precision([1, 1, 0]) == 1.0
    assert np.isnan(average_precision([0, 0]))


def test_learning_beats_a_fixed_ranking_for_a_different_taste(titles):
    features, _ = tfidf_features(titles)
    auto_labels = pd.Series([1, 1, 1, pd.NA, pd.NA, 0, 0], index=titles.index, dtype="Int64")
    ideal = titles.str.contains("Generalist|Director")  # the expert wants working HR
    fixed = simulate_expert(StarRanker(features, auto_labels), ideal, n_stars=1, learn=False)
    learned = simulate_expert(StarRanker(features, auto_labels), ideal, n_stars=1)
    assert learned.loc[1, "next ideal at"] < fixed.loc[1, "next ideal at"]



def test_only_visible_profiles_can_be_starred_or_passed_over(titles):
    features, _ = tfidf_features(titles)
    auto_labels = pd.Series([1, 1, 1, pd.NA, pd.NA, 0, 0], index=titles.index, dtype="Int64")
    visible = pd.Series(True, index=titles.index)
    visible[["a", "f"]] = False  # removed from the recruiter's list
    ranker = StarRanker(features, auto_labels, visible=visible)
    with pytest.raises(ValueError, match="not on the recruiter's list"):
        ranker.star("f")
    ranker.star("d")
    assert "a" not in ranker.passed_over