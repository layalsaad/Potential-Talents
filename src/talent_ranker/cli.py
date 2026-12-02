"""Command-line tool: rank candidates for a role, re-ranked by the candidates you starred."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from talent_ranker.config import DATA_PATH, KEYWORDS, OUTPUT_PATH
from talent_ranker.data import deduplicate, load_candidates
from talent_ranker.pipeline import rank_for_role

FLAG_COLUMNS = ["too short to judge", "senior for an early-career search"]
OUTPUT_COLUMNS = [
    "id",
    "rank",
    "fit",
    "starred",
    "kept",
    "removed because",
    *FLAG_COLUMNS,
    "job_title",
    "location",
    "connections",
]


def profile_of(profiles: pd.DataFrame, candidate_id: int):
    """The profile (one row per distinct person) that an original id belongs to."""
    for profile, ids in profiles["ids"].items():
        if candidate_id in ids:
            return profile
    raise ValueError(f"id {candidate_id} is not in the file")


def one_row_per_id(result: pd.DataFrame) -> pd.DataFrame:
    """Give every original id its profile's rank and fit, in ranking order."""
    rows = result.explode("ids").rename(columns={"ids": "id"})
    return rows[OUTPUT_COLUMNS].reset_index(drop=True)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="talent-rank",
        description="Rank sourced candidates for a role; each --star re-ranks the list.",
    )
    parser.add_argument("data", nargs="?", type=Path, default=DATA_PATH, help="candidates .xlsx")
    parser.add_argument("--keywords", nargs="+", default=KEYWORDS, help="words for the role")
    parser.add_argument(
        "--star",
        type=int,
        action="append",
        default=[],
        metavar="ID",
        help="id of an ideal candidate; repeat in the order you starred them",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="CSV file to write")
    parser.add_argument("--top", type=int, default=10, help="how many candidates to print")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        profiles = deduplicate(load_candidates(args.data))
        stars = [profile_of(profiles, candidate_id) for candidate_id in args.star]
        result = rank_for_role(profiles, args.keywords, stars=stars)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    rows = one_row_per_id(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output, index=False)

    kept = result[result["kept"]]
    print(f"Role: {' | '.join(args.keywords)}")
    print(
        f"{len(result)} distinct people ({len(rows)} rows): {len(kept)} kept, "
        f"{len(result) - len(kept)} removed. Starred ids: {args.star or 'none'}"
    )
    for _, person in kept.head(args.top).iterrows():
        star = "*" if person["starred"] else " "
        flags = [rule for rule in FLAG_COLUMNS if person[rule]]
        note = f"  [{'; '.join(flags)}]" if flags else ""
        position = f"#{person['rank']:<3}{star} id {person['ids'][0]:<4}"
        print(f"{position} fit {person['fit']:.2f}  {person['job_title'][:55]}{note}")
    print(f"Full list written to {args.output}")
    return 0