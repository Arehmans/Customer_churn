"""Download planning (no network)."""
import pytest

import setup_data as sd


def test_plan_matches_nested_names():
    listing = [{"name": "train.csv.7z", "size": 1}, {"name": "transactions.csv.7z", "size": 2},
               {"name": "data/churn_comp_refresh/train_v2.csv.7z", "size": 3},
               {"name": "data/churn_comp_refresh/transactions_v2.csv.7z", "size": 4},
               {"name": "user_logs.csv.7z", "size": 9}]
    plan = sd.plan_downloads(listing, sd.NEEDED)
    assert plan["train_v2.csv.7z"]["name"] == "data/churn_comp_refresh/train_v2.csv.7z"
    assert "user_logs.csv.7z" not in plan


def test_plan_refuses_music_recommendation():
    with pytest.raises(SystemExit):
        sd.plan_downloads([{"name": "train.csv.7z"}, {"name": "songs.csv.7z"}], ["train.csv.7z"])


def test_plan_missing_file():
    with pytest.raises(SystemExit):
        sd.plan_downloads([{"name": "train.csv.7z"}], sd.NEEDED)
