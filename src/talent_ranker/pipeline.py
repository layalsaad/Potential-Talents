"""The whole ranking for one role: similarity, automatic labels, fit, filters and cut-off."""

import pandas as pd

from talent_ranker.config import NOT_FIT_MAX_SCORE
from talent_ranker.feedback import StarRanker
from talent_ranker.filtering import flag_profiles
from talent_ranker.labelling import auto_label
from talent_ranker.model import tfidf_features
from talent_ranker.similarity import tfidf_similarity


def rank_for_role(
    profiles: pd.DataFrame, keywords: list[str], stars: list | tuple = ()
) -> pd.DataFrame:
    """Score, filter and rank the profiles for one role, best first.

    Profiles are removed only when we are sure they do not belong: a job ad, or no word in
    common with the keywords (the automatic "not a fit" zone). Everything else is kept and
    ranked by fit; doubtful cases are flagged for the recruiter instead of being dropped.
    `stars` are profiles the recruiter starred, in order; each one re-ranks the list.
    """
    titles = profiles["job_title"]
    similarity = tfidf_similarity(titles, keywords)
    labels = auto_label(similarity)
    flags = flag_profiles(titles, keywords)

    removed_because = pd.Series(pd.NA, index=profiles.index, dtype="string")
    removed_because[similarity <= NOT_FIT_MAX_SCORE] = "no word in common with the keywords"
    removed_because[flags["job ad"]] = "job ad, not a candidate"
    kept = removed_because.isna()

    for profile in stars:
        if not kept[profile]:
            raise ValueError(f"cannot star a removed profile ({removed_because[profile]})")
    if labels.eq(1).any() and labels.eq(0).any():
        features, _ = tfidf_features(titles)
        ranker = StarRanker(features, labels, visible=kept)
        for profile in stars:
            ranker.star(profile)
        fit = ranker.fit
    elif stars:
        raise ValueError("no profile clearly matches these keywords, so stars cannot be learned")
    else:  # one class only (e.g. nobody matches the role): nothing to learn, use similarity
        fit = similarity.rename("fit")

    result = profiles.assign(similarity=similarity, auto_label=labels, fit=fit).join(flags)
    result["starred"] = result.index.isin(list(stars))
    result["kept"] = kept
    result["removed because"] = removed_because
    result = result.sort_values(["kept", "fit"], ascending=False, kind="stable")
    result["rank"] = pd.Series(range(1, len(result) + 1), index=result.index).where(result["kept"])
    return result.astype({"rank": "Int64"})