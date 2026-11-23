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

# ---------- districts ----------
from districts import normalize_district, district_in_text


def test_district_normalization():
    assert normalize_district("Bahnhofsvorstadt") == ("Mitte", "ok")
    assert normalize_district("Neu Schwachausen") == ("Schwachhausen", "ok")      # misspelling
    assert normalize_district("Ostertor/Steintor") == ("", "multiple")            # two Stadtteile
    assert normalize_district("Steintor, Fesenfeld") == ("Östliche Vorstadt", "ok")  # same Stadtteil
    assert normalize_district("Bremerhaven") == ("", "outside_bremen")
    assert normalize_district("Autobahn 27") == ("", "motorway")
    assert normalize_district("null") == ("", "missing")
    assert district_in_text("Are bike thefts rising in Ostertor?") == "Mitte"
    assert district_in_text("Which crime mostly targets old people?") is None


# ---------- new tools ----------
def test_keyword_filter_and_rising():
    data = fake_data()
    data.df["district"] = ["Mitte", "Horn-Lehe", "Mitte", "Horn-Lehe"]
    r = data.count_by_district(keywords=["burglar"])
    assert r["matched_reports"] == 2
    t = data.trend(keywords="burglary")
    assert "yearly_totals" in t and "last_12_vs_previous_12" in t


def test_unknown_tool_and_bad_args_do_not_crash():
    data = fake_data()
    assert "error" in data.execute("drop_table", {})
    r = data.execute("count_by_district", {"category": "Theft / burglary", "made_up": 1})
    assert r["ignored_arguments"] == ["made_up"]


# ---------- agent loop with a stand-in for Gemini ----------
from llm import Reply
from agent import unverified_numbers


class FakeLLM:
    """Plays Gemini: first asks for a tool, then answers using the tool's number."""
    embedding_model = None

    def __init__(self, script):
        self.script, self.seen = list(script), []

    def user_message(self, text):
        return {"role": "user", "text": text}

    def tool_results_message(self, results):
        self.seen.extend(results)
        return {"role": "tool", "results": results}

    def generate(self, messages, system, tools):
        step = self.script.pop(0)
        return step(self) if callable(step) else step


def test_agent_calls_tools_then_answers():
    data = fake_data()
    llm = FakeLLM([
        Reply(calls=[("category_distribution", {"district": "Mitte"})], raw={"role": "model"}),
        lambda me: Reply(text=f"Mitte had {me.seen[0][1]['total_reports']} reports. Key numbers: 2 reports."),
    ])
    out = CrimeAgent(data, llm=llm).ask("What crime types are in Mitte?")
    assert out["mode"] == "agent"
    assert out["tools"] == ["category_distribution"]
    assert "2 reports" in out["answer"]
    assert out["unverified_numbers"] == []


def test_agent_falls_back_when_gemini_fails():
    class Broken(FakeLLM):
        def generate(self, *a):
            raise RuntimeError("429 quota exceeded")
    out = CrimeAgent(fake_data(), llm=Broken([])).ask("Which crime targets elderly people?")
    assert out["mode"] == "fallback" and out["tool"] == "elderly_mentions"
    assert "Gemini unavailable" in out["answer"]


def test_invented_numbers_are_flagged():
    trace = [{"result": {"reports": 42}}]
    assert unverified_numbers("There were 42 reports, up 37%.", "q", trace) == ["37"]


def test_thousands_separator_is_not_flagged():
    assert unverified_numbers("Across 5,124 reports.", "q", [{"result": {"rows": 5124}}]) == []


def test_rounded_and_rule_numbers_are_not_flagged():
    trace = [{"result": {"change_percent": 200.0}}]
    assert unverified_numbers("Up 200%, but fewer than 20 reports.", "q", trace) == []


def test_agent_moves_to_next_model_when_quota_runs_out():
    from llm import QuotaExhausted

    class TwoModels(FakeLLM):
        models = ["a", "b"]
        model = "a"
        exhausted = []

        def next_model(self):
            self.exhausted.append(self.model)
            self.model = "b"
            return True

        def generate(self, messages, system, tools):
            if self.model == "a":
                raise QuotaExhausted("daily free limit reached for a")
            return Reply(text="Answer from model b.")

    out = CrimeAgent(fake_data(), llm=TwoModels([])).ask("hi")
    assert out["mode"] == "agent" and "model b" in out["answer"]
