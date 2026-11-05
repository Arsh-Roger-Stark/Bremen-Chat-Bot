"""A bounded tool-using agent. Optional LLM interprets the question; data tools remain local-only."""
from __future__ import annotations
import json, os, re
from typing import Any
from data_layer import CrimeData, best_category

SYSTEM_RULES = """You are the Bremen Crime Dataset Assistant. Use ONLY the tool results supplied from the user's local Bremen police-report dataset. Never use outside knowledge, web search, assumptions, or invented statistics. If the tools do not contain enough evidence, say so. Distinguish publication date from incident date. Crime categories are heuristic labels, not verified source labels. Elderly-person matches are candidates requiring contextual verification. Explain that a count is a count of reports, not necessarily all crimes or a crime rate. Cite source URLs from tool output for report-level claims."""

class CrimeAgent:
    def __init__(self, data: CrimeData):
        self.data = data
        self.client = None
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=key)
            except Exception:
                self.client = None

    @staticmethod
    def _extract_district(question: str, known_districts: list[str]) -> str | None:
        q = question.lower()
        # Whole words only, so "mostly" does not match the district "Ost".
        matches = [d for d in known_districts
                   if d and re.search(r"(?<!\w)" + re.escape(d.lower()) + r"(?!\w)", q)]
        return max(matches, key=len) if matches else None

    @staticmethod
    def _extract_category(question: str) -> str | None:
        # Same keyword rules as the reports, so "firearm" means Weapons, not Fire.
        return best_category(question)

    def _plan(self, question: str) -> tuple[str, dict[str, Any]]:
        """Safe intent router: all execution is restricted to approved local-data tools."""
        q = question.lower()
        df = self.data.load()
        districts = sorted(df.loc[df["district"].ne(""), "district"].unique().tolist())
        district = self._extract_district(question, districts)
        category = self._extract_category(question)

        if any(w in q for w in ["dataset profile", "data profile", "how many records", "how many rows", "data quality"]):
            return "profile", {}
        if any(w in q for w in ["elderly", "older people", "senior citizen", "old people", "pensioner"]):
            return "elderly_mentions", {"district": district, "limit": 12}
        if any(w in q for w in ["last week", "latest week", "this week", "last month", "latest month"]):
            interval = "month" if "month" in q else "week"
            return "spike_analysis", {"district": district, "category": category, "interval": interval}
        if any(w in q for w in ["spike", "spikes", "anomal", "holiday", "holidays", "christmas", "easter",
                                "new year", "short-term", "short term", "unusual", "outlier"]):
            return "holiday_spikes", {"district": district, "category": category}
        if any(w in q for w in ["trend", "over time", "season", "monthly", "weekly", "increase", "rising", "change", "frequency"]):
            interval = "week" if any(w in q for w in ["week", "weekly", "short-term", "short term"]) else "month"
            return "trend", {"district": district, "category": category, "interval": interval}
        if ("each crime type" in q or "for each crime" in q or "highest volume" in q or
            "crime composition" in q or "citywide composition" in q):
            return "district_by_category", {}
        if any(w in q for w in ["crime types", "types of crime", "crime categories", "categories", "how many", "count", "highest", "most", "rank", "distribution", "composition", "breakdown", "which districts"]):
            if any(w in q for w in ["district", "neighborhood", "area", "where"]):
                return "count_by_district", {"category": category, "limit": 20}
            return "category_distribution", {"district": district}
        # General factual requests are handled as local report search only.
        return "search_reports", {"query": question, "district": district, "limit": 5}

    def _format_local(self, tool_name: str, result: dict[str, Any]) -> str:
        if "error" in result: return result["error"]
        if tool_name == "profile":
            return (f"Dataset profile: {result['rows']:,} rows; {result['districts']} distinct non-empty districts; "
                    f"publication dates {result['date_min']} to {result['date_max']}. "
                    f"Missing dates: {result['missing_dates']}; missing districts: {result['missing_districts']}; "
                    f"missing URLs: {result['missing_urls']}. {result['categories_note']}")
        if tool_name == "search_reports":
            if not result["reports"]: return "I couldn't find matching reports using the supplied title and description text. Try a different keyword or district. I cannot answer from outside this dataset."
            lines = [f"**{result['count']}** matching reports. Top {len(result['reports'])}:\n"]
            for r in result["reports"]:
                lines.append(f"- [{r['title'] or 'Untitled report'}]({r['url']}) — {r['date_posted'] or 'no date'}, {r['district'] or 'no district'}")
            return "\n".join(lines)
        if tool_name in ("count_by_district", "category_distribution"):
            rows = result.get("results", [])
            if not rows: return "No matching records were found for those filters in the dataset."
            what = result.get("category_filter") or result.get("district_filter") or "all"
            show = rows[:5] if tool_name == "count_by_district" else rows  # all crime types; top 5 districts
            lines = [f"**{result.get('matched_reports', result.get('total_reports', 0))}** reports ({what.lower()}):\n"]
            for r in show:
                if "district" in r: lines.append(f"- {r['district']}: {r['reports']}")
                else: lines.append(f"- {r['category']}: {r['reports']} ({r['share_percent']}%)")
            return "\n".join(lines)
        if tool_name == "trend":
            rows = result.get("results", [])
            if not rows: return "No dated records matched those filters."
            lines = []
            seasonal = result.get("seasonal_ranking", [])
            if seasonal:
                hi, lo = seasonal[:3], seasonal[-1]
                lines.append("**Seasonal pattern** (average reports per month):")
                lines.append(f"- Busiest: {', '.join(f'{s['month']} ({s['avg_reports']})' for s in hi)}")
                lines.append(f"- Quietest: {lo['month']} ({lo['avg_reports']})")
                spikes = result.get("spike_months", [])
                lines.append("\n**Spike months:** " + (", ".join(f"{s['period']} ({s['reports']})" for s in spikes) if spikes else "none stand out."))
            else:
                lines.append("_Too few reports for a reliable seasonal pattern._")
            weekly = result.get("interval") == "week"
            lines.append("\n**Last 6 weeks:**" if weekly else "\n**Last 6 months:**")
            lines.extend([f"- {r['period'] if weekly else r['period'][:7]}: {r['reports']}" for r in rows[-6:]])
            if result.get("coverage"):
                lines.append(f"\n_Based on {result['coverage']} (full months only)._")
            return "\n".join(lines)
        if tool_name == "district_by_category":
            lines = ["**Top district for each crime type:**\n"]
            for row in result.get("leaders", []):
                if row["category"] == "Other / unclassified": continue
                leaders = " and ".join(f"{x['district']}" for x in row.get("top_districts", []))
                n = row["top_districts"][0]["reports"] if row.get("top_districts") else 0
                lines.append(f"- {row['category']}: **{leaders}** ({n})")
            top3 = [r for r in result.get("composition", []) if r["category"] != "Other / unclassified"][:3]
            lines.append("\n**Citywide, most common:** " + ", ".join(f"{r['category']} ({r['share_percent']}%)" for r in top3))
            return "\n".join(lines)
        if tool_name == "holiday_spikes":
            if not result.get("holiday_effect") and not result.get("spike_weeks"):
                return result.get("note", "Not enough data.")
            r = result["overall_holiday_ratio"]
            word = "more reports than" if r > 1.1 else ("fewer reports than" if r < 0.9 else "about as many reports as")
            lines = [f"**Holidays:** {word} normal days ({r}× the normal daily level)."]
            up = [e for e in result["holiday_effect"] if e["ratio"] and e["ratio"] >= 1.2]
            if up:
                lines.append("- Higher on holidays: " + ", ".join(f"{e['category']} ({e['ratio']}×)" for e in up[:3]))
            else:
                lines.append("- No crime type rises clearly on holidays.")
            if r < 0.9:
                lines.append("- Likely reason: fewer press releases on holidays, not less crime.")
            n = result['spike_weeks_total']
            lines.append(f"\n**Short spikes by district** ({n} unusual week{'s' if n != 1 else ''}, "
                         f"{result['spike_weeks_on_holidays']} on holidays). Biggest:")
            for s in result["spike_weeks"][:3]:
                hol = f", {s['holiday']}" if s["holiday"] else ""
                ex = s["examples"][0] if s["examples"] else None
                lines.append(f"- {s['district']}, {s['category']}: **{s['reports']}** reports, week of {s['week_of']}{hol} "
                             f"(usual {s['usual_per_week']}/week)" + (f" — e.g. [{ex['title']}]({ex['url']})" if ex else ""))
            lines.append("\n_Example reports hint at what drove a spike; they don't prove a cause._")
            return "\n".join(lines)
        if tool_name == "spike_analysis":
            if not result.get("results") and not result.get("latest_period"):
                return result.get("note", "Not enough data to compare periods.")
            latest, previous = result["latest_period"], result["previous_period"]
            change = result.get("change_percent")
            change_text = f"{change}%" if isinstance(change, (int, float)) else ("from zero in the prior period" if change == "new_from_zero" else "not calculable")
            return (f"Latest observed {result['interval']} publication period ({latest['period']}): {latest['reports']} reports. "
                    f"Previous period ({previous['period']}): {previous['reports']} reports. "
                    f"Change: {result['change_reports']:+d} reports ({change_text}).\n\n" + result.get("note", ""))
        if tool_name == "elderly_mentions":
            if not result["reports"]: return "No candidate reports matched the elderly-person text patterns. This does not prove that no such incidents exist; wording may differ."
            cats = [c for c in result.get("candidate_category_counts", []) if c["category"] != "Other / unclassified"]
            top_d = result.get("top_type_districts", [])
            lines = [f"**{result['candidate_count']}** reports mention an older person (65+ or words like 'elderly')."]
            if cats:
                lines.append(f"- Most common crime type: **{cats[0]['category']}** ({cats[0]['reports']} reports)")
            if top_d:
                tied = [d["district"] for d in top_d if d["reports"] == top_d[0]["reports"]]
                lines.append(f"- Top district for {result['top_type'].lower()}: **{' and '.join(tied)}** ({top_d[0]['reports']} reports each)"
                             if len(tied) > 1 else
                             f"- Top district for {result['top_type'].lower()}: **{tied[0]}** ({top_d[0]['reports']} reports)")
            lines.append(f"\nExamples ({result['top_type'].lower() if result.get('top_type') else 'all'}):")
            for r in result["reports"][:3]:
                lines.append(f"- [{r['title']}]({r['url']}) — {r['date_posted']}, {r['district'] or 'no district'}")
            lines.append("\n_Text matches only — the older person may not be the victim._")
            return "\n".join(lines)
        return json.dumps(result, ensure_ascii=False, indent=2, default=str)

    def ask(self, question: str) -> dict[str, Any]:
        question = question.strip()
        if not question:
            return {"answer": "Please ask a question about the supplied Bremen police-report dataset.", "tool": None, "data": None}
        try:
            tool_name, args = self._plan(question)
            result = self.data.execute(tool_name, args)
            answer = self._format_local(tool_name, result)
            # Optional LLM may improve wording only from deterministic tool output; no web/tools are enabled.
            if self.client and tool_name != "search_reports":
                try:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        temperature=0,
                        messages=[
                            {"role": "system", "content": SYSTEM_RULES + "\nYou may only rewrite the answer based on the JSON tool result. Do not add facts."},
                            {"role": "user", "content": f"Question: {question}\nTool name: {tool_name}\nTool result JSON: {json.dumps(result, ensure_ascii=False, default=str)}\nDraft grounded answer: {answer}"},
                        ],
                    )
                    candidate = response.choices[0].message.content
                    if candidate and len(candidate) < 12000:
                        answer = candidate
                except Exception:
                    pass  # Deterministic local answer is the safe fallback.
            return {"answer": answer, "tool": tool_name, "data": result}
        except Exception as exc:
            return {"answer": f"I couldn't answer that from the local dataset because a data operation failed: {exc}. Please check the dataset path and dependencies.", "tool": None, "data": None}