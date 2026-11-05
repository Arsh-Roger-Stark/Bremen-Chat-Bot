import pandas as pd
from data_layer import CrimeData, best_category
from agent import CrimeAgent


def test_best_category():
    assert best_category("Police report about burglary and stolen property") == "Theft / burglary"
    assert best_category("Paint vandalism at a building") == "Vandalism / property damage"
    assert best_category("79-year-old mugged in apartment") == "Robbery"
    assert best_category("Man arrested with a firearm") == "Weapons"  # not "Fire"
    assert best_category("Body recovered by the fire brigade") is None  # "fire brigade" ignored
    assert best_category("A completely unrelated neutral sentence") is None


def fake_data():
    obj = CrimeData("unused.parquet")
    df = pd.DataFrame({
        "date_posted": pd.to_datetime(["2026-09-01", "2026-09-02", "2026-09-08", "2026-09-09"]),
        "title_en": ["Burglary report", "Paint vandalism", "Burglary at home", "Elderly woman scam"],
        "description_en": ["A burglary was reported", "Paint vandalism reported", "Another burglary reported",
                           "An elderly woman was targeted by a scam"],
        "district": ["Mitte", "Horn", "Mitte", "Horn"],
        "url": ["https://example.test/1", "https://example.test/2", "https://example.test/3", "https://example.test/4"],
    })
    df["_search_text"] = (df["title_en"] + " " + df["description_en"]).str.lower()
    df["_category"] = [best_category(t, d) or "Other / unclassified"
                       for t, d in zip(df["title_en"], df["description_en"])]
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


def test_district_filter_is_exact():
    data = fake_data()
    assert data.count_by_district()["matched_reports"] == 4
    assert data.category_distribution(district="Mitte")["total_reports"] == 2
    assert data.category_distribution(district="Mit")["total_reports"] == 0  # no partial matches


def test_elderly_mentions_are_explicitly_candidates():
    result = fake_data().elderly_mentions()
    assert result["candidate_count"] == 1
    assert result["top_type"] == "Fraud / scams"
    assert "not confirmed elderly victims" in result["caveat"]


def test_agent_routing():
    agent = CrimeAgent(fake_data())
    assert agent._plan("Which crime targets elderly people?")[0] == "elderly_mentions"
    assert agent._plan("Which district has the highest volume for each crime type?")[0] == "district_by_category"
    assert agent._plan("Are there holiday spikes?")[0] == "holiday_spikes"
    assert agent._plan("Show me reports about burglary")[0] == "search_reports"
    # "mostly" must not be read as a district.
    assert agent._plan("Which crime mostly targets old people?")[1]["district"] is None