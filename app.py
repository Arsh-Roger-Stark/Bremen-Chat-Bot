from pathlib import Path
import os
import streamlit as st
from dotenv import load_dotenv
from data_layer import CrimeData, DataUnavailableError
from agent import CrimeAgent

load_dotenv()
st.set_page_config(page_title="Bremen Crime Chat Bot", page_icon="🔎", layout="wide")
st.title("🔎 Bremen Crime Chat Bot")
st.caption("A bounded research assistant that answers only from the supplied Bremen police-report dataset.")
st.info("Data-only mode: no web search is available. Categories are heuristic labels; report dates are publication dates. Always verify source reports before publication.")

@st.cache_resource
def get_agent(path: str):
    return CrimeAgent(CrimeData(path))

path = os.getenv("CRIME_DATA_PATH", "./data/bremen_crime_data_2026.parquet")
with st.sidebar:
    st.header("Dataset")
    st.write(f"Configured path: `{path}`")
    st.write("Tools: local report search, category breakdown, district counts, publication-date trends, elderly-mention candidates.")
    if st.button("Show dataset profile"):
        try:
            st.json(get_agent(path).data.profile())
        except DataUnavailableError as e:
            st.error(str(e))
    st.markdown("**Try asking**")
    for q in ["Show me reports about burglary", "Which districts have the most theft reports?", "Show monthly report trends", "Find reports mentioning elderly people"]:
        if st.button(q, use_container_width=True):
            st.session_state["pending_question"] = q

if "messages" not in st.session_state:
    st.session_state.messages = [{"role":"assistant", "content":"Ask me about reports, districts, crime categories, publication-date trends, or reports mentioning elderly people. I will only use the local dataset."}]
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about the supplied Bremen dataset…")
if not question and st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")
if question:
    st.session_state.messages.append({"role":"user", "content":question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Checking the local dataset…"):
            try:
                result = get_agent(path).ask(question)
                st.markdown(result["answer"])
                with st.expander("Agent trace (which local tool was used)"):
                    st.write({"tool": result.get("tool")})
                    if result.get("data") is not None:
                        st.json(result["data"])
                st.session_state.messages.append({"role":"assistant", "content":result["answer"]})
            except Exception as e:
                msg = f"Unable to use the dataset: {e}"
                st.error(msg)
                st.session_state.messages.append({"role":"assistant", "content":msg})
