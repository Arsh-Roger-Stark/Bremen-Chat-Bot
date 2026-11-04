"""A bounded tool-using agent. Optional LLM interprets the question; data tools remain local-only."""
from __future__ import annotations
import json, os, re
from typing import Any
from data_layer import CrimeData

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
        q = question.lower()
        aliases = {
            "Theft / burglary": ["theft", "stolen", "burglary", "robbery", "shoplifting"],
            "Fraud / scams": ["fraud", "scam", "fraudster", "bogus"],
            "Assault / violence": ["assault", "violence", "attack", "attacked"],
            "Vandalism / property damage": ["vandalism", "vandal", "graffiti"],
            "Traffic / road incidents": ["traffic", "road accident", "collision", "crash"],
            "Fire / arson": ["arson", "fire", "incendiary"],
            "Drugs": ["drug", "cocaine", "cannabis"],
            "Weapons": ["weapon", "firearm", "gun", "knife"],
        }
        for category, words in aliases.items():
            if any(w in q for w in words): return category
        return None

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
        if any(w in q for w in ["spike", "spikes", "anomal", "holiday", "holidays", "short-term", "short term"]):
            interval = "week" if any(w in q for w in ["week", "weekly", "short-term", "short term", "holiday", "holidays"]) else "month"
            return "spike_analysis", {"district": district, "category": category, "interval": interval}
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
        return "search_reports", {"query": question, "district": district, "limit": 8}

    def _format_local(self, tool_name: str, result: dict[str, Any]) -> str:
        if "error" in result: return result["error"]
        if tool_name == "profile":
            return (f"Dataset profile: {result['rows']:,} rows; {result['districts']} distinct non-empty districts; "
                    f"publication dates {result['date_min']} to {result['date_max']}. "
                    f"Missing dates: {result['missing_dates']}; missing districts: {result['missing_districts']}; "
                    f"missing URLs: {result['missing_urls']}. {result['categories_note']}")
        if tool_name == "search_reports":
            if not result["reports"]: return "I couldn't find matching reports using the supplied title and description text. Try a different keyword or district. I cannot answer from outside this dataset."
            lines = [f"Found {result['count']} matching report(s) in the dataset. Here are the strongest matches:"]
            for i, r in enumerate(result["reports"], 1):
                lines.append(f"\n{i}. **{r['title'] or 'Untitled report'}** — {r['date_posted'] or 'date unavailable'}; district: {r['district'] or 'not recorded'}; heuristic category: {r['category']}.\n   {r['excerpt']}\n   Source: {r['url'] or 'URL unavailable'}")
            return "\n".join(lines)
        if tool_name in ("count_by_district", "category_distribution"):
            rows = result.get("results", [])
            if not rows: return "No matching records were found for those filters in the dataset."
            lines = [f"Matched reports: {result.get('matched_reports', result.get('total_reports', 0))}. Results are based only on the local dataset."]
            for r in rows:
                if "district" in r: lines.append(f"- {r['district']}: {r['reports']} reports")
                else: lines.append(f"- {r['category']}: {r['reports']} reports ({r['share_percent']}%)")
            if "date_semantics" in result: lines.append(result["date_semantics"])
            if "category_method" in result: lines.append(result["category_method"])
            return "\n".join(lines)
        if tool_name == "trend":
            rows = result.get("results", [])
            if not rows: return "No dated records matched those filters."
            lines = ["Report counts by publication period (not necessarily incident date):"]
            lines.extend([f"- {r['period']}: {r['reports']} reports" for r in rows])
            return "\n".join(lines)
        if tool_name == "district_by_category":
            lines = [f"Category/district comparison across {result.get('total_reports', 0):,} dataset reports.",
                     "Top district(s) for each heuristic category:"]
            for row in result.get("leaders", []):
                leaders = ", ".join(f"{x['district']} ({x['reports']})" for x in row.get("top_districts", []))
                lines.append(f"- {row['category']}: {leaders or 'no district recorded'}")
            lines.append("Citywide category composition:")
            for row in result.get("composition", []):
                lines.append(f"- {row['category']}: {row['reports']} reports ({row['share_percent']}%)")
            lines.append(result.get("category_method", "Category labels are heuristic, not source-provided."))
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
            skip = {"Multiple / mixed categories", "Other / unclassified"}
            cats = [c for c in result.get("candidate_category_counts", []) if c["category"] not in skip]
            dists = result.get("candidate_district_counts", [])
            lines = [f"**{result['candidate_count']}** reports mention an older person (65+ or words like 'elderly')."]
            if cats:
                lines.append(f"- Most common crime type: **{cats[0]['category']}** ({cats[0]['reports']} reports)")
            if dists:
                lines.append(f"- District with most: **{dists[0]['district']}** ({dists[0]['reports']} reports)")
            lines.append("\nExamples:")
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