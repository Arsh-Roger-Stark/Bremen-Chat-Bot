"""Local-only data access and deterministic analysis for Bremen police reports."""
from __future__ import annotations
import os
import re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from districts import STADTTEILE, district_in_text, normalize_district

REQUIRED_COLUMNS = ["date_posted", "title_en", "description_en", "district", "url"]
TEXT_COLUMNS = ["title_en", "description_en"]

# Transparent MVP taxonomy. These are heuristic categories, not source-provided labels.
# Each report gets ONE category: the one with the most keyword hits
# (title hits count 3x). Ties go to the category listed first.
CATEGORY_RULES = {
    "Robbery": ["robbery", "robberies", "robbed", "robber", "robbers", "mugged", "mugging", "snatched", "snatch", "hold-up"],
    "Fraud / scams": ["fraud", "fraudster", "fraudsters", "scam", "scams", "scammer", "scammers", "con artist", "con artists",
                      "bogus", "fake police", "phishing", "shock call", "trick", "deception"],
    "Theft / burglary": ["theft", "thefts", "thief", "thieves", "stolen", "steal", "stealing", "burglary", "burglaries", "burglar",
                         "burglars", "shoplifting", "shoplifter", "break-in", "broke into", "pickpocket", "pickpockets"],
    "Assault / violence": ["assault", "assaulted", "attack", "attacked", "attacks", "violence", "violent", "fight", "brawl",
                           "stab", "stabbed", "stabbing", "beaten", "punched", "kicked", "homicide", "murder", "killed",
                           "threatened", "insulted", "ambushed", "altercation", "pepper spray"],
    "Weapons": ["weapon", "weapons", "firearm", "firearms", "gun", "pistol", "shots", "shooting", "shot", "ammunition", "knife"],
    "Drugs": ["drug", "drugs", "narcotics", "cocaine", "cannabis", "marijuana", "heroin", "dealer", "dealers"],
    "Fire / arson": ["arson", "fire", "fires", "blaze", "set fire", "set on fire", "incendiary", "burning", "burned"],
    "Vandalism / property damage": ["vandalism", "vandal", "vandals", "graffiti", "property damage", "damaged", "smashed", "smash"],
    "Traffic / road incidents": ["traffic accident", "accident", "collision", "crash", "hit-and-run", "hit and run", "drunk driving",
                                 "drunk driver", "speeding", "traffic", "autobahn", "pedestrian", "cyclist", "pedelec", "e-scooter"],
    "Missing / wanted person": ["missing", "missing person", "wanted", "manhunt", "public search", "arrest warrant"],
}
_CATEGORY_PATTERNS = {
    cat: re.compile(r"(?<!\w)(?:" + "|".join(re.escape(k) for k in kws) + r")(?!\w)")
    for cat, kws in CATEGORY_RULES.items()
}

def best_category(title: str, description: str = "") -> str | None:
    """Return the single best-matching category, or None if nothing matches."""
    # "fire brigade" appears in many non-fire reports (rescues, accidents).
    noise = re.compile(r"fire (?:brigade|department|service|fighters?)|firefighters?")
    title, description = noise.sub(" ", title.lower()), noise.sub(" ", description.lower())
    best, best_score = None, 0
    for cat, pat in _CATEGORY_PATTERNS.items():
        score = 3 * len(pat.findall(title)) + len(pat.findall(description))
        if score > best_score:
            best, best_score = cat, score
    return best

class DataUnavailableError(RuntimeError):
    pass

class CrimeData:
    def __init__(self, path: str | None = None):
        configured = path or os.getenv("CRIME_DATA_PATH", "./data/bremen_crime_data_2026.parquet")
        self.path = Path(configured)
        self.df: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        if self.df is not None:
            return self.df
        if not self.path.exists():
            raise DataUnavailableError(
                f"Dataset not found at {self.path}. Copy bremen_crime_data_2026.parquet into ./data/ "
                "or set CRIME_DATA_PATH to its location."
            )
        try:
            df = pd.read_parquet(self.path)
        except Exception as exc:
            raise DataUnavailableError(
                "Could not read the Parquet dataset. Install requirements.txt (especially pyarrow) "
                f"and check the file path. Details: {exc}"
            ) from exc
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise DataUnavailableError(f"Dataset is missing required columns: {', '.join(missing)}")
        df = df.copy()
        df["date_posted"] = pd.to_datetime(df["date_posted"], errors="coerce")
        for c in TEXT_COLUMNS + ["district", "url"]:
            df[c] = df[c].fillna("").astype(str).str.strip()
            # The source stores missing values as the text "None" or "null".
            df.loc[df[c].str.lower().isin(["none", "null", "nan"]), c] = ""
        # The same report occasionally appears twice; keep one copy per URL.
        df = df[~(df["url"].ne("") & df["url"].duplicated())].reset_index(drop=True)
        # Map the messy district values to Bremen's 23 official Stadtteile (see districts.py).
        df["district_raw"] = df["district"]
        mapped = [normalize_district(v) for v in df["district_raw"]]
        df["district"] = [m[0] for m in mapped]
        df["district_status"] = [m[1] for m in mapped]
        df["_search_text"] = (df["title_en"] + " " + df["description_en"]).str.lower()
        df["_category"] = [best_category(t, d) or "Other / unclassified"
                           for t, d in zip(df["title_en"], df["description_en"])]
        self.df = df
        return df

    def profile(self) -> dict[str, Any]:
        df = self.load()
        valid_dates = df["date_posted"].dropna()
        return {
            "rows": int(len(df)),
            "columns": int(len(df.columns) - 4),
            "date_min": valid_dates.min().date().isoformat() if len(valid_dates) else "unknown",
            "date_max": valid_dates.max().date().isoformat() if len(valid_dates) else "unknown",
            "districts": int(df.loc[df["district"].ne(""), "district"].nunique()),
            "missing_dates": int(df["date_posted"].isna().sum()),
            "missing_districts": int(df["district"].eq("").sum()),
            "district_status": {k: int(v) for k, v in df["district_status"].value_counts().items()},
            "district_note": "Districts are Bremen's 23 official Stadtteile. Reports that name several Stadtteile, "
                             "a motorway, a place outside Bremen, or no usable place have no district.",
            "missing_urls": int(df["url"].eq("").sum()),
            "categories_note": "Categories are heuristic labels generated by keyword rules, not labels supplied in the dataset.",
        }

    @staticmethod
    def _official_district(district: str | None) -> str | None:
        """Accept an official Stadtteil or a neighbourhood name ("Ostertor" -> "Mitte")."""
        if not district:
            return None
        if district.lower() in {s.lower() for s in STADTTEILE}:
            return next(s for s in STADTTEILE if s.lower() == district.lower())
        return district_in_text(district) or district

    @staticmethod
    def _keyword_mask(text: pd.Series, keywords: list[str] | str | None) -> pd.Series:
        """True where any keyword starts a word in the text ("bike" also finds "bikes")."""
        if isinstance(keywords, str):
            keywords = [k for k in re.split(r"[,;|]", keywords) if k.strip()]
        keywords = [k.strip().lower() for k in (keywords or []) if k and k.strip()]
        if not keywords:
            return pd.Series(True, index=text.index)
        pattern = r"(?<!\w)(?:" + "|".join(re.escape(k) for k in keywords) + r")"
        return text.str.contains(pattern, regex=True, na=False)

    def _filtered(self, district: str | None = None, category: str | None = None,
                  start_date: str | None = None, end_date: str | None = None,
                  keywords: list[str] | str | None = None) -> pd.DataFrame:
        df = self.load()
        out = df
        district = self._official_district(district)
        if district:
            out = out[out["district"].str.lower() == district.lower()]
        if category:
            out = out[out["_category"] == category]
        if start_date:
            out = out[out["date_posted"] >= pd.Timestamp(start_date)]
        if end_date:
            out = out[out["date_posted"] <= pd.Timestamp(end_date)]
        if keywords:
            out = out[self._keyword_mask(out["_search_text"], keywords)]
        return out

    def search_reports(self, query: str, district: str | None = None, limit: int = 8) -> dict[str, Any]:
        """Lexical search over supplied English title and description only."""
        df = self._filtered(district=district)
        # Ignore question words like "show", "reports", "about".
        stop = {"show", "find", "give", "list", "tell", "what", "which", "where", "when", "who", "how", "are", "were",
                "was", "the", "and", "for", "with", "from", "about", "into", "any", "all", "some", "there", "this",
                "that", "have", "has", "had", "did", "does", "can", "you", "please", "report", "reports", "incident",
                "incidents", "case", "cases", "crime", "crimes", "police", "bremen", "mentioning", "involving", "recent"}
        if district:
            stop |= set(district.lower().split())
        terms = [t for t in re.findall(r"[a-zäöüß0-9'-]+", query.lower()) if len(t) > 2 and t not in stop]
        if not terms:
            return {"tool": "search_reports", "query": query, "count": 0, "reports": []}
        title = df["title_en"].str.lower()
        scores = pd.Series(0, index=df.index, dtype="int64")
        for term in terms:
            # Simple stem: "burglary" also finds "burglar", "burglars", "burglaries".
            stem = re.sub(r"(?:ies|es|s|y)$", "", term) if len(term) > 4 else term
            pat = r"\b" + re.escape(stem)
            scores += 3 * title.str.count(pat).astype("int64") + df["_search_text"].str.count(pat).astype("int64")
        ranked = pd.DataFrame({"score": scores, "date": df["date_posted"]})
        ranked = ranked[ranked["score"] > 0].sort_values(["score", "date"], ascending=False)
        hits = df.loc[ranked.head(limit).index]
        reports = [self._report_row(row, int(scores.loc[idx])) for idx, row in hits.iterrows()]
        return {"tool": "search_reports", "query": query, "count": int((scores > 0).sum()), "reports": reports}

    @staticmethod
    def _report_row(row: pd.Series, score: int | None = None) -> dict[str, Any]:
        return {
            "date_posted": row["date_posted"].date().isoformat() if pd.notna(row["date_posted"]) else None,
            "title": row["title_en"], "district": row["district"],
            "category": row["_category"], "url": row["url"],
            "excerpt": (row["description_en"][:500] + ("…" if len(row["description_en"]) > 500 else "")),
            **({"keyword_match_score": score} if score is not None else {}),
        }

    def count_by_district(self, category: str | None = None, start_date: str | None = None,
                          end_date: str | None = None, limit: int = 15,
                          keywords: list[str] | str | None = None) -> dict[str, Any]:
        df = self._filtered(category=category, start_date=start_date, end_date=end_date, keywords=keywords)
        grouped = df[df["district"].ne("")].groupby("district").size().sort_values(ascending=False).head(limit)
        return {"tool": "count_by_district", "category_filter": category, "keyword_filter": keywords,
                "start_date": start_date, "no_district": int(df["district"].eq("").sum()),
                "end_date": end_date, "matched_reports": int(len(df)),
                "results": [{"district": str(k), "reports": int(v)} for k, v in grouped.items()],
                "date_semantics": "Counts use date_posted (publication date), not necessarily incident date."}

    def district_by_category(self, start_date: str | None = None, end_date: str | None = None) -> dict[str, Any]:
        """Return per-category district leaders and citywide heuristic category shares."""
        df = self._filtered(start_date=start_date, end_date=end_date)
        valid = df[df["district"].ne("")]
        if valid.empty:
            return {"tool": "district_by_category", "leaders": [], "composition": [], "total_reports": int(len(df))}
        grouped = valid.groupby(["_category", "district"]).size().rename("reports").reset_index()
        leaders = []
        for category, group in grouped.groupby("_category"):
            top = group[group["reports"] == group["reports"].max()].sort_values("district")
            leaders.append({"category": str(category), "top_districts": [{"district": str(r.district), "reports": int(r.reports)} for r in top.itertuples()]})
        counts = df["_category"].value_counts()
        total = int(counts.sum())
        composition = [{"category": str(k), "reports": int(v), "share_percent": round(float(v / total * 100), 1) if total else 0} for k, v in counts.items()]
        return {"tool": "district_by_category", "leaders": sorted(leaders, key=lambda x: x["category"]),
                "composition": composition, "total_reports": total,
                "category_method": "Transparent keyword heuristics; not validated ground-truth labels."}

    def category_distribution(self, district: str | None = None, start_date: str | None = None,
                              end_date: str | None = None,
                              keywords: list[str] | str | None = None) -> dict[str, Any]:
        df = self._filtered(district=district, start_date=start_date, end_date=end_date, keywords=keywords)
        counts = df["_category"].value_counts()
        total = int(counts.sum())
        return {"tool": "category_distribution", "district_filter": self._official_district(district),
                "keyword_filter": keywords, "start_date": start_date,
                "end_date": end_date, "total_reports": total,
                "results": [{"category": str(k), "reports": int(v), "share_percent": round(float(v / total * 100), 1) if total else 0}
                            for k, v in counts.items()],
                "category_method": "Transparent keyword heuristics; not validated ground-truth labels."}

    def trend(self, district: str | None = None, category: str | None = None,
              interval: str = "month", start_date: str | None = None,
              end_date: str | None = None, limit: int = 36,
              keywords: list[str] | str | None = None) -> dict[str, Any]:
        df = self._filtered(district=district, category=category, start_date=start_date, end_date=end_date,
                            keywords=keywords)
        df = df.dropna(subset=["date_posted"])
        freq = "W" if interval == "week" else "MS"
        seasonal, spikes, partial = [], [], []
        if df.empty:
            results = []
        else:
            all_counts = df.set_index("date_posted").resample(freq).size()
            grouped = all_counts.tail(limit)
            results = [{"period": idx.strftime("%Y-%m-%d"), "reports": int(val)} for idx, val in grouped.items()]
            # Seasonal pattern: average reports per calendar month, using full months only.
            # Use the citywide series to find where data coverage is complete
            # (it has a gap until mid-2020, and the last month is partial).
            city = self._filtered(start_date=start_date, end_date=end_date).dropna(subset=["date_posted"])
            city_m = city.set_index("date_posted").resample("MS").size()
            ok = city_m[city_m >= 0.5 * city_m.median()].index
            start, end = ok.min(), ok.max()
            partial = [idx.strftime("%Y-%m") for idx in city_m.index if idx > end]
            monthly = df.set_index("date_posted").resample("MS").size().reindex(
                pd.date_range(start, end, freq="MS"), fill_value=0)
            full = monthly
            last_day = end + pd.offsets.MonthEnd(0)
            results = [r for r in results if pd.Timestamp(r["period"]) <= last_day] or results
            if len(full) >= 12 and full.mean() >= 3:  # too few reports → no reliable pattern
                avg = full.groupby(full.index.month).mean()
                seasonal = [{"month": pd.Timestamp(2000, m, 1).strftime("%B"), "avg_reports": round(float(v), 1)}
                            for m, v in avg.sort_values(ascending=False).items()]
            # Spike months: more than 2 standard deviations above the mean.
            if len(full) >= 6 and full.std() > 0 and full.mean() >= 3:
                z = (full - full.mean()) / full.std()
                spikes = [{"period": idx.strftime("%Y-%m"), "reports": int(full[idx])} for idx in z[z > 2].index]
        yearly, rising = [], None
        if not df.empty:
            # Yearly totals (with how many months of data each year has) and a stated
            # definition of "rising": the last 12 full months vs the 12 months before.
            by_year = monthly.groupby(monthly.index.year)
            yearly = [{"year": int(y), "reports": int(g.sum()), "months_with_data": int(len(g))}
                      for y, g in by_year]
            if len(monthly) >= 24:
                last, prev = int(monthly.iloc[-12:].sum()), int(monthly.iloc[-24:-12].sum())
                rising = {"last_12_months": f"{monthly.index[-12]:%Y-%m} to {monthly.index[-1]:%Y-%m}",
                          "last_12_reports": last, "previous_12_reports": prev,
                          "change_percent": round((last - prev) / prev * 100, 1) if prev else None,
                          "small_numbers": last + prev < 20,
                          "definition": "Rising = more reports in the last 12 full months than in the 12 months before."}
        return {"tool": "trend", "district_filter": self._official_district(district), "category_filter": category,
                "keyword_filter": keywords,
                "interval": interval, "start_date": start_date, "end_date": end_date,
                "results": results, "seasonal_ranking": seasonal, "spike_months": spikes,
                "yearly_totals": yearly, "last_12_vs_previous_12": rising,
                "incomplete_months": partial,
                "coverage": f"{start:%Y-%m} to {end:%Y-%m}" if not df.empty else None,
                "date_semantics": "Publication-date trend only; not incident-date trend."}

    def elderly_mentions(self, district: str | None = None, limit: int = 12) -> dict[str, Any]:
        df = self._filtered(district=district)
        # Candidate detection only; it does not prove the older person is a victim.
        # Words for older people, or a stated age of 65 or more.
        words = r"\b(?:elderly|older (?:man|woman|person|people|resident|victim|lady|gentleman)|senior citizens?|seniors|pensioners?)\b"
        ages = r"\b(?:6[5-9]|[7-9]\d|1[01]\d)(?:-year-old|\s*years old)\b|\baged (?:6[5-9]|[7-9]\d|1[01]\d)\b"
        mask = (df["_search_text"].str.contains(words, regex=True, na=False)
                | df["_search_text"].str.contains(ages, regex=True, na=False))
        candidates = df[mask].copy()
        category_counts = candidates["_category"].value_counts().head(10)
        district_counts = candidates[candidates["district"].ne("")].groupby("district").size().sort_values(ascending=False).head(10)
        # Top district for the most common crime type (ignoring "Other").
        typed = candidates[candidates["_category"] != "Other / unclassified"]
        top_type, top_type_districts = None, []
        if not typed.empty:
            top_type = typed["_category"].value_counts().index[0]
            sub = typed[(typed["_category"] == top_type) & typed["district"].ne("")]
            top_type_districts = [{"district": str(k), "reports": int(v)}
                                  for k, v in sub.groupby("district").size().sort_values(ascending=False).head(3).items()]
            # Show examples of the top type first.
            first = typed[typed["_category"] == top_type]
            candidates = pd.concat([first, candidates.drop(first.index)])
        hits = candidates.head(limit)
        return {"tool": "elderly_mentions", "district_filter": district,
                "candidate_count": int(mask.sum()),
                "candidate_category_counts": [{"category": str(k), "reports": int(v)} for k, v in category_counts.items()],
                "candidate_district_counts": [{"district": str(k), "reports": int(v)} for k, v in district_counts.items()],
                "top_type": top_type, "top_type_districts": top_type_districts,
                "reports": [self._report_row(row) for _, row in hits.iterrows()],
                "caveat": "These are text-match candidates only, not confirmed elderly victims. Mentions may refer to victims, witnesses, suspects, or other people. Review the linked report context before making a claim."}

    def spike_analysis(self, district: str | None = None, category: str | None = None,
                       interval: str = "week") -> dict[str, Any]:
        """Compare the latest complete observed period with the immediately preceding period in this dataset."""
        df = self._filtered(district=district, category=category).dropna(subset=["date_posted"])
        if df.empty:
            return {"tool": "spike_analysis", "results": [], "note": "No dated records match the filters."}
        freq = "W-SUN" if interval == "week" else "MS"
        counts = df.set_index("date_posted").resample(freq).size()
        if len(counts) < 2:
            return {"tool": "spike_analysis", "results": [], "note": "At least two observed periods are required for a comparison."}
        latest, previous = int(counts.iloc[-1]), int(counts.iloc[-2])
        delta = latest - previous
        pct = round((delta / previous) * 100, 1) if previous else (None if latest == 0 else "new_from_zero")
        latest_label = counts.index[-1] - pd.Timedelta(days=6) if interval == "week" else counts.index[-1]
        previous_label = counts.index[-2] - pd.Timedelta(days=6) if interval == "week" else counts.index[-2]
        return {"tool": "spike_analysis", "district_filter": district, "category_filter": category,
                "interval": interval,
                "latest_period": {"period": latest_label.strftime("%Y-%m-%d"), "reports": latest},
                "previous_period": {"period": previous_label.strftime("%Y-%m-%d"), "reports": previous},
                "change_reports": delta, "change_percent": pct,
                "note": "This is a simple comparison of the latest two observed publication periods, not a validated anomaly detector. It does not establish causation or a holiday effect."}

    @staticmethod
    def _holiday_days(years) -> dict[pd.Timestamp, str]:
        """Bremen public holidays + Christmas/New Year period, with 2 extra days
        because reports are usually published a day or two after the incident."""
        from dateutil.easter import easter
        days = {}
        def add(start, n, name):
            for i in range(n + 2):  # +2 days publication lag
                days.setdefault(pd.Timestamp(start) + pd.Timedelta(days=i), name)
        for y in years:
            e = pd.Timestamp(easter(y))
            add(e - pd.Timedelta(days=2), 4, "Easter")
            add(f"{y}-05-01", 1, "May Day")
            add(e + pd.Timedelta(days=39), 1, "Ascension Day")
            add(e + pd.Timedelta(days=50), 1, "Whit Monday")
            add(f"{y}-10-03", 1, "German Unity Day")
            add(f"{y}-10-31", 1, "Reformation Day")
            add(f"{y}-12-24", 8, "Christmas / New Year")  # Dec 24 – Dec 31 (+ Jan 1–2 via lag)
        return days

    def holiday_spikes(self, district: str | None = None, category: str | None = None) -> dict[str, Any]:
        """(1) Are holiday days busier than normal days, per crime type?
        (2) Which district + crime type had unusually busy single weeks, and what was in them?"""
        df = self._filtered(district=district, category=category).dropna(subset=["date_posted"])
        # Only use the period with full data coverage (see trend()).
        city = self.load().dropna(subset=["date_posted"])
        m = city.set_index("date_posted").resample("MS").size()
        ok = m[m >= 0.5 * m.median()].index
        start, end = ok.min(), ok.max() + pd.offsets.MonthEnd(0)
        df = df[(df["date_posted"] >= start) & (df["date_posted"] <= end)]
        if df.empty:
            return {"tool": "holiday_spikes", "holiday_effect": [], "spike_weeks": [], "note": "No dated records match the filters."}

        all_days = pd.date_range(start, end, freq="D")
        hol = self._holiday_days(range(start.year, end.year + 1))
        is_hol = all_days.isin(list(hol.keys()))
        n_hol, n_norm = int(is_hol.sum()), int((~is_hol).sum())
        day = df["date_posted"].dt.normalize()
        df = df.assign(_holiday=day.isin(list(hol.keys())))

        # (1) Holiday vs normal days: reports per day, per crime type.
        effect = []
        for cat, g in df.groupby("_category"):
            h, n = int(g["_holiday"].sum()), int((~g["_holiday"]).sum())
            if h < 5:  # too few holiday reports to compare
                continue
            hr, nr = h / n_hol, n / n_norm
            effect.append({"category": str(cat), "holiday_reports": h, "holiday_per_day": round(hr, 2),
                           "normal_per_day": round(nr, 2), "ratio": round(hr / nr, 2) if nr else None})
        effect.sort(key=lambda x: x["ratio"] or 0, reverse=True)
        total_ratio = round((df["_holiday"].sum() / n_hol) / ((~df["_holiday"]).sum() / n_norm), 2)

        # (2) Spike weeks: district + crime type weeks far above their own average.
        valid = df[df["district"].ne("") & df["_category"].ne("Other / unclassified")]
        n_weeks = max(1, len(pd.date_range(start, end, freq="W-SUN")))
        weekly = valid.groupby(["district", "_category", pd.Grouper(key="date_posted", freq="W-SUN")]).size()
        spikes = []
        for (dist, cat, week), cnt in weekly.items():
            avg = weekly.loc[(dist, cat)].sum() / n_weeks
            if cnt >= 3 and cnt >= 5 * avg:
                wk_start = week - pd.Timedelta(days=6)
                rows = valid[(valid["district"] == dist) & (valid["_category"] == cat) &
                             (valid["date_posted"] >= wk_start) & (valid["date_posted"] <= week)]
                hol_names = sorted({hol[d] for d in pd.date_range(wk_start, week) if d in hol})
                spikes.append({"week_of": wk_start.strftime("%Y-%m-%d"), "district": str(dist), "category": str(cat),
                               "reports": int(cnt), "usual_per_week": round(float(avg), 2),
                               "times_usual": round(float(cnt / avg), 1),
                               "holiday": ", ".join(hol_names) or None,
                               "examples": [{"title": r.title_en, "url": r.url} for r in rows.head(3).itertuples()]})
        spikes.sort(key=lambda x: (x["reports"], x["times_usual"]), reverse=True)
        return {"tool": "holiday_spikes", "district_filter": district, "category_filter": category,
                "coverage": f"{start:%Y-%m} to {end:%Y-%m}", "holiday_days": n_hol,
                "overall_holiday_ratio": total_ratio, "holiday_effect": effect,
                "spike_weeks": spikes[:5], "spike_weeks_total": len(spikes),
                "spike_weeks_on_holidays": sum(1 for s in spikes if s["holiday"]),
                "note": "Holiday days include 2 extra days for publication lag. Spike weeks are weeks with at least "
                        "3 reports and at least 5x that district's usual weekly level for that crime type. "
                        "Example reports show what was in the week; they suggest, but do not prove, a cause."}

    def crime_mix(self, district: str | None = None, start_date: str | None = None,
                  end_date: str | None = None) -> dict[str, Any]:
        """How the mix of crime types in each district differs from the citywide mix.
        Raw totals are dominated by Mitte (the city centre), so shares are fairer to compare."""
        df = self._filtered(start_date=start_date, end_date=end_date)
        valid = df[df["district"].ne("") & df["_category"].ne("Other / unclassified")]
        if valid.empty:
            return {"tool": "crime_mix", "districts": [], "note": "No reports with a district and crime type."}
        city = valid["_category"].value_counts(normalize=True)
        table = valid.groupby(["district", "_category"]).size().unstack(fill_value=0)
        wanted = self._official_district(district)
        rows = []
        for dist, counts in table.iterrows():
            if wanted and dist.lower() != wanted.lower():
                continue
            total = int(counts.sum())
            shares = counts / total
            top = shares.sort_values(ascending=False).head(3)
            ratio = (shares / city).where(counts >= 5).dropna().sort_values(ascending=False)
            row = {"district": dist, "reports": total, "small_sample": total < 30,
                   "top_types": [{"category": c, "share_percent": round(float(v) * 100, 1)} for c, v in top.items()],
                   "most_overrepresented": ({"category": ratio.index[0], "times_citywide_share": round(float(ratio.iloc[0]), 2)}
                                            if len(ratio) else None)}
            if wanted:
                row["all_types"] = [{"category": c, "reports": int(counts[c]), "share_percent": round(float(shares[c]) * 100, 1),
                                     "citywide_share_percent": round(float(city[c]) * 100, 1)}
                                    for c in shares.sort_values(ascending=False).index if counts[c] > 0]
            rows.append(row)
        rows.sort(key=lambda r: r["reports"], reverse=True)
        return {"tool": "crime_mix", "district_filter": wanted,
                "citywide_shares": [{"category": c, "share_percent": round(float(v) * 100, 1)} for c, v in city.items()],
                "districts": rows,
                "note": "Shares of each district's reports (only reports with a district and a crime type). "
                        "'times_citywide_share' > 1 means that type is more common there than across the city. "
                        "Districts with fewer than 30 reports are marked small_sample."}

    # ---------- semantic search (the "retrieval" in RAG) ----------
    embedder = None  # set by the agent: a function text -> list[float] that matches the stored vectors

    def _vector_matrix(self) -> np.ndarray:
        """Unit-length report vectors. Uses our own vectors if CUSTOM_EMBEDDINGS_PATH points to a file
        made by build_embeddings.py, otherwise the dataset's stored title + description vectors."""
        if getattr(self, "_vectors", None) is not None:
            return self._vectors
        df = self.load()
        def unit(m):
            m = np.asarray(m, dtype="float32")
            return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)
        custom = os.getenv("CUSTOM_EMBEDDINGS_PATH", "").strip()
        if custom and Path(custom).exists():
            emb = pd.read_parquet(custom)
            lookup = dict(zip(emb["url"], emb["vector"]))
            dim = len(emb["vector"].iloc[0])
            mat = unit(np.vstack([np.asarray(lookup.get(u, np.zeros(dim))) for u in df["url"]]))
        else:
            desc = unit(np.vstack(df["desc_en_embeddings768"].to_numpy()))
            title = unit(np.vstack(df["title_en_embeddings768"].to_numpy()))
            mat = unit(0.6 * desc + 0.4 * title)
        self._vectors = mat
        return mat

    def semantic_search(self, query: str, district: str | None = None, category: str | None = None,
                        start_date: str | None = None, end_date: str | None = None, limit: int = 5) -> dict[str, Any]:
        """Find reports by meaning (embeddings), not just matching words."""
        if self.embedder is None:
            result = self.search_reports(query=query, district=district, limit=limit)
            result["note"] = "Semantic search is unavailable (no embedding model configured); keyword search was used instead."
            return result
        df = self._filtered(district=district, category=category, start_date=start_date, end_date=end_date)
        if df.empty:
            return {"tool": "semantic_search", "query": query, "reports": [], "note": "No reports match the filters."}
        q = np.asarray(self.embedder(query), dtype="float32")
        q = q / max(float(np.linalg.norm(q)), 1e-9)
        positions = self.load().index.get_indexer(df.index)
        scores = self._vector_matrix()[positions] @ q
        order = np.argsort(-scores)[: max(1, min(int(limit), 10))]
        reports = []
        for i in order:
            row = df.iloc[i]
            r = self._report_row(row)
            r["excerpt"] = r["excerpt"][:300] + ("…" if len(r["excerpt"]) > 300 else "")
            r["similarity"] = round(float(scores[i]), 3)
            reports.append(r)
        return {"tool": "semantic_search", "query": query, "reports": reports,
                "note": "Ranked by similarity of meaning. Similar reports are not necessarily the same crime type; "
                        "use counting tools for numbers."}

    def read_reports(self, urls: list[str]) -> dict[str, Any]:
        """Return longer excerpts of specific reports (max 5), e.g. to explain what drove a spike."""
        df = self.load()
        urls = list(urls or [])[:5]
        rows = df[df["url"].isin(urls)]
        out = []
        for _, row in rows.iterrows():
            r = self._report_row(row)
            r["excerpt"] = row["description_en"][:1200] + ("…" if len(row["description_en"]) > 1200 else "")
            out.append(r)
        return {"tool": "read_reports", "reports": out,
                "note": "Report text can be graphic: summarise and paraphrase, do not quote at length."}

    TOOLS = ["profile", "search_reports", "semantic_search", "read_reports", "count_by_district",
             "category_distribution", "district_by_category", "crime_mix", "trend", "elderly_mentions",
             "spike_analysis", "holiday_spikes"]

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Allowlisted tool dispatcher: no arbitrary code, SQL, or external retrieval."""
        import inspect
        if tool_name not in self.TOOLS:
            return {"error": f"Tool '{tool_name}' is not available. Available tools: {', '.join(self.TOOLS)}."}
        fn = getattr(self, tool_name)
        params = inspect.signature(fn).parameters
        clean = {k: v for k, v in (args or {}).items() if k in params and v not in (None, "", [])}
        unknown = sorted(set(args or {}) - set(params))
        try:
            result = fn(**clean)
        except Exception as exc:  # report the problem to the agent instead of crashing
            return {"error": f"{tool_name} failed: {exc}"}
        if unknown:
            result["ignored_arguments"] = unknown
        return result
