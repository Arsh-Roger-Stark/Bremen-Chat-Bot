import pandas as pd
from data_layer import CrimeData
from agent import CrimeAgent


def test_classify_categories():
    assert CrimeData._classify("Police report about burglary and stolen property") == "Theft / burglary"
    assert CrimeData._classify("Paint vandalism at a building") == "Vandalism / property damage"
    assert CrimeData._classify("A completely unrelated neutral sentence") == "Other / unclassified"


def fake_data():
    obj = CrimeData("unused.parquet")
    df = pd.DataFrame({
        "date_posted": pd.to_datetime(["2026-09-01", "2026-09-02", "2026-09-08", "2026-09-09"]),
        "title_en": ["Burglary report", "Paint vandalism", "Burglary at home", "Elderly woman scam"],
        "description_en": ["A burglary was reported", "Paint vandalism reported", "Another burglary reported", "An elderly woman was targeted by a scam"],
        "district": ["Mitte", "Horn", "Mitte", "Horn"],
        "url": ["https://example.test/1", "https://example.test/2", "https://example.test/3", "https://example.test/4"],
    })
    df["_search_text"] = (df["title_en"] + " " + df["description_en"]).str.lower()
    df["_category"] = df["_search_text"].map(obj._classify)
    obj.df = df
    return obj


def test_district_by_category_and_spike():
    data = fake_data()
    result = data.district_by_category()
    assert result["total_reports"] == 4
    assert result["leaders"]
    spike = data.spike_analysis(interval="week")
    assert spike["tool"] == "spike_analysis"
    assert "latest_period" in spike


def test_elderly_mentions_are_explicitly_candidates():
    result = fake_data().elderly_mentions()
    assert result["candidate_count"] == 1
    assert "not confirmed elderly victims" in result["caveat"]


def test_agent_routes_elderly_and_category_rankings():
    data = fake_data()
    agent = CrimeAgent(data)
    assert agent._plan("Which crime targets elderly people?")[0] == "elderly_mentions"
    assert agent._plan("Which district has the highest volume for each crime type?")[0] == "district_by_category"
