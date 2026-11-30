import os
import streamlit as st
from dotenv import load_dotenv
from data_layer import CrimeData, DataUnavailableError
from agent import CrimeAgent

load_dotenv(override=True)
st.set_page_config(page_title="Bremen Crime Watch", page_icon="🔎", layout="wide")
st.title("🔎 Bremen Crime Watch")
st.caption("Ask a question about crime in Bremen. Answers come only from Bremen police press releases (2020–2026).")


@st.cache_resource
def get_agent(path: str):
    return CrimeAgent(CrimeData(path))


path = os.getenv("CRIME_DATA_PATH", "./data/bremen_crime_data_2026.parquet")
agent = get_agent(path)

with st.sidebar:
    if agent.llm is not None:
        st.success(f"Agent mode: {agent.llm.model}")
        if getattr(agent.llm, "exhausted", None):
            st.caption("Used up today: " + ", ".join(agent.llm.exhausted))
        if not getattr(agent.llm, "embedding_model", None):
            st.caption("Semantic search off (no EMBEDDING_MODEL in .env); keyword search is used instead.")
    else:
        st.warning("Fallback mode: add GEMINI_API_KEY to .env for the AI agent.")
    st.info("Counts are press releases, not all crimes. Dates are publication dates. "
            "Crime types are keyword-based labels. Check the source reports before publishing.")
    st.markdown("**Questions from the brief**")
    questions = [
        "What types of crime are reported, and how are they spread across the districts?",
        "How have burglary reports in Neustadt changed over time? Are there seasonal spikes?",
        "Do some crime types spike in certain districts around holidays, and what drives that?",
        "Which district has the most reports for each crime type, and how does the crime mix differ across the city?",
        "Which crime type most often involves elderly people, and in which district?",
    ]
    extra = [
        "Are bike thefts rising in Neustadt?",
        "Compare robbery reports in Vegesack and Gröpelingen in 2025.",
        "Show me reports about phone scams targeting older people.",
    ]
    for q in questions:
        if st.button(q, use_container_width=True):
            st.session_state["pending_question"] = q
    st.markdown("**More examples**")
    for q in extra:
        if st.button(q, use_container_width=True):
            st.session_state["pending_question"] = q
    if st.button("Dataset profile"):
        try:
            st.json(agent.data.profile())
        except DataUnavailableError as e:
            st.error(str(e))

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content":
                                  "Ask me about crime types, districts, trends, spikes, or crimes involving older people in Bremen."}]
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about crime in Bremen…")
if not question and st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Checking the police reports…"):
            try:
                result = agent.ask(question)
            except DataUnavailableError as e:
                result = {"answer": f"Unable to load the dataset: {e}", "trace": [], "mode": None}
        st.markdown(result["answer"])
        if result.get("unverified_numbers"):
            st.warning("Number check: these numbers were not found in any tool result: "
                       + ", ".join(result["unverified_numbers"]))
        with st.expander(f"How this was answered ({result.get('mode') or 'n/a'} mode, "
                         f"{len(result.get('trace', []))} tool call(s))"):
            for i, step in enumerate(result.get("trace", []), 1):
                st.markdown(f"**{i}. `{step['tool']}`** with `{step['args']}`")
                st.json(step["result"], expanded=False)
        st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
