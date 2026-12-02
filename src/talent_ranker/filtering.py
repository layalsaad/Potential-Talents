"""Who should not be on the list: rules that remove or flag profiles, whatever the role."""

import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from talent_ranker.similarity import normalize_text

# A phone number such as (408) 709-2621, or a company announcing that it "is seeking/hiring".
JOB_AD = re.compile(r"\(?\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}|\bis (?:seeking|hiring)\b", re.IGNORECASE)
SENIOR = re.compile(
    r"\b(?:director|vp|svp|evp|chief|head|senior|officer|president|chro)\b", re.IGNORECASE
)
EARLY_CAREER = re.compile(
    r"\b(?:aspiring|seeking|student|intern|internship|entry|junior|graduate|trainee)\b",
    re.IGNORECASE,
)


def is_job_ad(title: str) -> bool:
    """A company's advert rather than a person: it has a phone number or "is seeking/hiring"."""
    return bool(JOB_AD.search(title))


def too_short_to_judge(title: str, min_words: int = 2) -> bool:
    """Fewer than `min_words` meaningful words (for example a bare "Student")."""
    words = re.findall(r"[a-z]+", normalize_text(title))
    return len([w for w in words if w not in ENGLISH_STOP_WORDS]) < min_words


def senior_for_early_career(title: str, keywords: list[str]) -> bool:
    """A senior title (director, VP, chief…) when the keywords describe an early-career role."""
    early_search = any(EARLY_CAREER.search(keyword) for keyword in keywords)
    return early_search and bool(SENIOR.search(title))


def flag_profiles(titles: pd.Series, keywords: list[str]) -> pd.DataFrame:
    """One True/False column per rule, for every title."""
    return pd.DataFrame(
        {
            "job ad": titles.map(is_job_ad),
            "too short to judge": titles.map(too_short_to_judge),
            "senior for an early-career search": titles.map(
                lambda title: senior_for_early_career(title, keywords)
            ),
        }
    )