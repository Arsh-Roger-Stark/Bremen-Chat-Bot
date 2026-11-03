# Bremen Crime Chat Bot — local-data AI agent

A small Streamlit chatbot built specifically around the supplied `bremen_crime_data_2026.parquet` dataset. The ZIP includes that dataset under `data/`, so the default setup does not require you to find or copy it separately.

## What it does

- Loads the supplied Parquet dataset and profiles row count, date coverage, districts, and missing fields.
- Searches English titles and descriptions locally.
- Counts reports by district and summarizes heuristic crime categories.
- Compares publication-date trends by week/month.
- Compares the latest observed period with the previous period as a simple spike-screening heuristic.
- Finds candidate reports mentioning elderly people and groups candidates by district/category for further review.
- Displays source URLs and a trace of which local tool was used.
- Optionally uses an OpenAI model to improve wording from local tool output only. It has no web-search tool. Without an API key, deterministic local responses work.

## Run on Windows

1. Extract the ZIP.
2. Install Python 3.10 or newer if needed.
3. Double-click `run_windows.bat`, or open a terminal in this folder and run:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Run on macOS/Linux

```bash
chmod +x run_mac_linux.sh
./run_mac_linux.sh
```

The app opens in your browser, usually at `http://localhost:8501`.

## Optional LLM wording

Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. The API is only used to rewrite an answer based on a local tool result; no web/search tools are enabled. If the API call fails, the app falls back to a deterministic answer. Never commit `.env` or API keys. The app does not require an API key to run.

## Data-only boundary

The agent has an allowlisted set of local functions. It does not execute arbitrary SQL or code and has no internet search tool. Questions outside the supplied data should be answered by saying the data is insufficient or by returning matching local reports.

## Available tools

- `profile`: row count, date coverage, district count, missing date/district/URL counts.
- `search_reports`: keyword search in supplied English titles and descriptions.
- `count_by_district`: count reports by district, optionally filtered by heuristic category.
- `category_distribution`: category counts and shares, optionally filtered by district.
- `district_by_category`: top district(s) for each heuristic category plus citywide composition.
- `trend`: weekly/monthly counts using `date_posted`.
- `spike_analysis`: compare the latest observed publication period with the previous period.
- `elderly_mentions`: candidate text matches with candidate category/district counts and source reports.

## Important limitations

1. `date_posted` is the publication date, not necessarily the incident date.
2. No ready-made crime-category field is documented. Categories are transparent keyword heuristics, not validated labels. Ambiguous reports may be classified as mixed or unclassified.
3. Elderly-related results are text-match candidates, not proof the older person was a victim. The source report must be checked.
4. Spike analysis is a simple two-period comparison, not a validated anomaly detector and not evidence of a holiday effect or cause.
5. Counts are records in this dataset, not official crime rates or a complete census of crime in Bremen.
6. The supplied 768-dimensional embeddings are not yet used for semantic retrieval; this first version uses local keyword search.

## Tests

```bash
pip install -r requirements.txt
python -m pytest -q
```

## Suggested next step

Run the app, inspect the dataset profile, then review a sample of category and elderly-person matches before using results in journalism or formal reporting.
