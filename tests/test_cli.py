import pandas as pd
import pytest

from talent_ranker.cli import main


@pytest.fixture
def candidates_file(tmp_path):
    path = tmp_path / "candidates.xlsx"
    pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7],
            "job_title": [
                "Aspiring Human Resources Professional",
                "Aspiring Human Resources Professional",  # same person as id 1
                "Seeking Human Resources Position",
                "Human Resources Generalist at Acme",
                "Acme Staffing is seeking HR staff (408) 709-2621",
                "English Teacher",
                "Math Teacher",
            ],
            "location": ["Houston", "Houston", "Austin", "Dallas", "San Jose", "Kanada", "Lyon"],
            "connection": [85, 85, "500+", 120, "500+", 40, 12],
            "fit": [None] * 7,
        }
    ).to_excel(path, index=False)
    return path


def test_writes_one_row_per_original_id(candidates_file, tmp_path, capsys):
    output = tmp_path / "ranked.csv"
    assert main([str(candidates_file), "--output", str(output)]) == 0
    ranked = pd.read_csv(output)
    assert sorted(ranked["id"]) == [1, 2, 3, 4, 5, 6, 7]
    assert (
        ranked.loc[ranked["id"] == 1, "rank"].item() == ranked.loc[ranked["id"] == 2, "rank"].item()
    )
    removed = ranked[~ranked["kept"]].set_index("id")["removed because"].to_dict()
    assert removed[5] == "job ad, not a candidate"
    assert removed[6] == removed[7] == "no word in common with the keywords"
    assert "Full list written to" in capsys.readouterr().out


def test_a_star_re_ranks_the_list(candidates_file, tmp_path):
    output = tmp_path / "ranked.csv"
    main([str(candidates_file), "--output", str(output)])
    before = pd.read_csv(output).set_index("id")["rank"]
    main([str(candidates_file), "--output", str(output), "--star", "4"])
    after = pd.read_csv(output).set_index("id")
    assert after.loc[4, "starred"]
    assert after.loc[4, "rank"] < before[4]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--star", "99"], "id 99 is not in the file"),
        (["--star", "6"], "cannot star a removed profile"),
    ],
)
def test_bad_stars_stop_with_a_clear_error(candidates_file, tmp_path, capsys, extra, message):
    output = tmp_path / "ranked.csv"
    assert main([str(candidates_file), "--output", str(output), *extra]) == 1
    assert message in capsys.readouterr().err
    assert not output.exists()


def test_missing_file_stops_with_a_clear_error(tmp_path, capsys):
    assert main([str(tmp_path / "nope.xlsx")]) == 1
    assert "Data file not found" in capsys.readouterr().err