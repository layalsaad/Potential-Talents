import pandas as pd
import pytest

from talent_ranker.filtering import (
    flag_profiles,
    is_job_ad,
    senior_for_early_career,
    too_short_to_judge,
)
from talent_ranker.pipeline import rank_for_role

KEYWORDS = ["aspiring human resources", "seeking human resources"]


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Acme Staffing is seeking HR Professionals!! (408) 709-2621", True),
        ("Call 408.709.2621 for HR jobs", True),
        ("Aspiring Human Resources Professional", False),
        ("Graduating May 2020, seeking an HR position", False),
    ],
)
def test_is_job_ad(title, expected):
    assert is_job_ad(title) is expected


def test_too_short_to_judge():
    assert too_short_to_judge("Student")
    assert too_short_to_judge("Always at it")  # only one meaningful word
    assert not too_short_to_judge("Student at Chapman University")
    assert not too_short_to_judge("HR")  # spelled out to "human resources"


def test_senior_flag_only_on_early_career_searches():
    title = "Director Human Resources at EY"
    assert senior_for_early_career(title, KEYWORDS)
    assert not senior_for_early_career(title, ["human resources director"])
    assert not senior_for_early_career("Aspiring HR Analyst", KEYWORDS)


def test_flag_profiles_has_one_column_per_rule():
    flags = flag_profiles(pd.Series(["Student", "Director of HR"]), KEYWORDS)
    assert flags.columns.tolist() == [
        "job ad",
        "too short to judge",
        "senior for an early-career search",
    ]
    assert flags.loc[0, "too short to judge"] and flags.loc[1, "senior for an early-career search"]


@pytest.fixture
def profiles():
    titles = [
        "Aspiring Human Resources Professional",
        "Seeking Human Resources Position",
        "Human Resources Generalist",
        "Acme Staffing is seeking Human Resources staff (408) 709-2621",
        "English Teacher",
        "Math Teacher",
    ]
    return pd.DataFrame({"job_title": titles}, index=[10, 11, 12, 13, 14, 15])


def test_rank_for_role_removes_only_sure_cases_with_a_reason(profiles):
    result = rank_for_role(profiles, KEYWORDS)
    removed = result.loc[~result["kept"], "removed because"].to_dict()
    assert removed == {
        13: "job ad, not a candidate",
        14: "no word in common with the keywords",
        15: "no word in common with the keywords",
    }
    kept = result[result["kept"]]
    assert kept["rank"].tolist() == [1, 2, 3]
    assert kept["fit"].is_monotonic_decreasing
    assert result.loc[~result["kept"], "rank"].isna().all()


def test_rank_for_role_handles_a_role_nobody_fits(profiles):
    result = rank_for_role(profiles, ["registered nurse"])
    assert not result["kept"].any()



def test_rank_for_role_learns_from_stars(profiles):
    before = rank_for_role(profiles, KEYWORDS)
    after = rank_for_role(profiles, KEYWORDS, stars=[12])  # "Human Resources Generalist"
    assert after.loc[12, "starred"] and not before.loc[12, "starred"]
    assert after.loc[12, "rank"] < before.loc[12, "rank"]


def test_rank_for_role_refuses_to_star_a_removed_profile(profiles):
    with pytest.raises(ValueError, match="cannot star a removed profile"):
        rank_for_role(profiles, KEYWORDS, stars=[14])  # "English Teacher"