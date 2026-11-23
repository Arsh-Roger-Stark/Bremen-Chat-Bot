# Bremen Crime Watch: an agentic RAG chatbot for Bremen police reports

Course project for *Digital Transformation of Organizations* (Project 1: Agentic AI Chatbot).
Journalists ask questions in plain English; an AI agent (Google Gemini) decides which analysis
tools to run on the Bremen police press releases, then writes a short answer that uses only the
tools' results, with example reports and caveats.

## How it works

```
question ──► Gemini agent ──► chooses one or more tools ──► tools read the dataset
                ▲                                               │
                └──────────── tool results (numbers, reports) ◄─┘
                │
                ▼
     answer: summary · key numbers · example reports · caveats
```

- **Agent** (`agent.py`, `llm.py`): Gemini with function calling. It can call several tools per
  question (e.g. one per district when comparing), fills in districts, crime types, keywords and
  dates, and declines questions the dataset cannot answer. Without an API key, or if Gemini is
  unavailable, a rule-based router answers instead (fallback mode).
- **Retrieval** (`data_layer.py`): semantic search over the report embeddings (the "R" in RAG),
  plus keyword search and reading full reports.
- **Analysis tools** (`data_layer.py`): crime types, district counts, crime mix per district,
  trends with seasonality and a stated definition of "rising", holiday and short-term spikes,
  reports involving older people.
- **Districts** (`districts.py`): the source field has 273 different spellings, neighbourhoods and
  places; they are mapped to Bremen's 23 official Stadtteile.
- **Number check**: every number in an answer is compared with the tool results; numbers not
  found are shown as a warning in the app.

## Setup

1. Install Python 3.10 or newer.
2. Download `bremen_crime_data_2026.parquet` from the course Teams channel
   (General → Datasets → Bremen Crime Data) and put it in a folder called `data/` here.
   The dataset is not stored on GitHub.
3. Copy `.env.example` to `.env` and add your Gemini API key from https://aistudio.google.com.
4. Install and run:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

### Semantic search (one-time)

```bash
python check_embeddings.py     # finds which model made the dataset's embeddings
```

If it finds a match, copy the printed lines into `.env`. If not, run `python build_embeddings.py`
to create our own vectors (resumable if the free quota runs out), then add the printed lines.

## Tests

```bash
python -m pytest -q
```

## The five questions from the brief (slide 11)

1. Crime types and their distribution across districts.
2. Changes over time per district, and seasonal spikes.
3. Short-term spikes (e.g. holidays) and what drives them.
4. The district with the most reports for each crime type, and how the crime mix varies.
5. The crime type that most often involves elderly people, and where.

## Limitations

1. The data are police **press releases**, not all crimes: more reports does not necessarily mean more crime.
2. `date_posted` is the publication date, not necessarily the incident date. The data cover July 2020 to
   August 2026 (almost nothing before July 2020).
3. Crime types are keyword-based labels, not official categories.
4. "Elderly" results are reports that **mention** someone aged 65+ or "elderly"; that person may not be the victim.
5. About 14% of reports have no usable district (missing, several districts, outside Bremen, or motorway).
6. Many district/type/month combinations have very small counts; the agent flags these.
7. The Gemini free tier has a daily request limit (resets at 9:00 German time); each question uses 2–4 requests.
