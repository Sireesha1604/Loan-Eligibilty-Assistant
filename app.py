"""Streamlit frontend for the Intelligent Loan Eligibility Assistant.

Tabs:
- Assistant (Chat): LangChain agent with tools + conversation memory (Level 3/4)
- Eligibility Checker: structured form -> rule engine (Feature 2/3)
- Policy Q&A: direct RAG queries (Feature 1)
"""
import os
import shutil
from pathlib import Path

import streamlit as st

import config
from src.agent import build_agent
from src.eligibility import Applicant, check_eligibility
from src.rag import answer_policy_question, build_vectorstore, load_vectorstore

st.set_page_config(
    page_title="Loan Eligibility Assistant",
    page_icon="🏦",
    layout="wide",
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def ensure_index(rebuild: bool = False):
    if rebuild or load_vectorstore() is None:
        with st.spinner("Building policy knowledge base (embeddings)..."):
            build_vectorstore()


def reset_agent():
    st.session_state.pop("agent", None)
    st.session_state.pop("chat", None)


def get_agent():
    if "agent" not in st.session_state:
        ensure_index()
        st.session_state.agent = build_agent()
    return st.session_state.agent


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("🏦 Configuration")
    st.caption("LLM (OpenAI-compatible gateway)")
    st.code(config.LLM_MODEL, language=None)

    key_ok = bool(config.OPENAI_API_KEY)
    st.write("API key:", "✅ set" if key_ok else "❌ missing")

    index_ready = load_vectorstore() is not None
    st.write("Policy index:", "✅ ready" if index_ready else "⚠️ not built")

    st.divider()
    st.subheader("Knowledge Base")

    uploaded = st.file_uploader(
        "Upload policy documents (PDF/TXT/MD)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded:
        os.makedirs(config.POLICY_DIR, exist_ok=True)
        for f in uploaded:
            dest = Path(config.POLICY_DIR) / f.name
            with open(dest, "wb") as out:
                out.write(f.getbuffer())
        st.success(f"Saved {len(uploaded)} file(s) to policy folder.")

    if st.button("🔁 Rebuild policy index", use_container_width=True):
        try:
            ensure_index(rebuild=True)
            reset_agent()
            st.success("Policy index rebuilt.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Failed to build index: {e}")

    if st.button("🧹 Clear chat memory", use_container_width=True):
        reset_agent()
        st.success("Conversation memory cleared.")

    st.divider()
    st.caption("Business rules")
    st.write(
        f"- Age ≥ {config.RULES['min_age']}\n"
        f"- Salary ≥ {config.RULES['min_salary']:,}\n"
        f"- Credit score ≥ {config.RULES['min_credit_score']}\n"
        f"- Loan ≤ {config.RULES['loan_to_salary_multiple']} × monthly salary"
    )


st.title("Intelligent Loan Eligibility Assistant")
st.caption(
    "RAG policy Q&A · rule-based eligibility · personalized recommendations · "
    "conversational agent with memory"
)

tab_chat, tab_check, tab_policy = st.tabs(
    ["💬 Assistant", "✅ Eligibility Checker", "📚 Policy Q&A"]
)


# --------------------------------------------------------------------------
# Tab 1: Conversational agent (Level 3 + 4)
# --------------------------------------------------------------------------
with tab_chat:
    st.subheader("Chat with the assistant")
    st.caption(
        "Ask about policies, request an eligibility check, or ask why a loan "
        "was rejected. The assistant remembers details you share."
    )

    if "chat" not in st.session_state:
        st.session_state.chat = []

    for role, msg in st.session_state.chat:
        with st.chat_message(role):
            st.markdown(msg)

    prompt = st.chat_input(
        "e.g. Is a customer with salary 50000 and credit score 720 eligible for a 400000 loan?"
    )
    if prompt:
        if not key_ok:
            st.error("OPENAI_API_KEY is missing. Add it to your .env file.")
        else:
            st.session_state.chat.append(("user", prompt))
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        agent = get_agent()
                        result = agent.invoke({"input": prompt})
                        answer = result["output"]
                    except Exception as e:  # noqa: BLE001
                        answer = f"⚠️ Error: {e}"
                    st.markdown(answer)
            st.session_state.chat.append(("assistant", answer))


# --------------------------------------------------------------------------
# Tab 2: Structured eligibility checker (Feature 2 + 3)
# --------------------------------------------------------------------------
with tab_check:
    st.subheader("Check loan eligibility")
    with st.form("eligibility_form"):
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input("Name", value="John")
            age = st.number_input("Age", min_value=0, max_value=100, value=30)
            credit_score = st.number_input(
                "Credit score", min_value=300, max_value=900, value=750
            )
        with c2:
            salary = st.number_input(
                "Monthly salary", min_value=0, value=60000, step=1000
            )
            loan_amount = st.number_input(
                "Requested loan amount", min_value=0, value=500000, step=10000
            )
        submitted = st.form_submit_button("Check eligibility", use_container_width=True)

    if submitted:
        decision = check_eligibility(
            Applicant(
                name=name,
                age=int(age),
                salary=float(salary),
                loan_amount=float(loan_amount),
                credit_score=int(credit_score),
            )
        )
        if decision.eligible:
            st.success(f"✅ Eligible — {name}")
        else:
            st.error(f"❌ Currently not eligible — {name}")

        st.markdown("**Reason:**")
        for check in decision.checks:
            icon = "✅" if check.passed else "❌"
            st.markdown(f"- {icon} {check.detail}")

        if decision.recommendations:
            st.markdown("**Recommendation:**")
            for i, rec in enumerate(decision.recommendations, 1):
                st.markdown(f"{i}. {rec}")

        with st.expander("Raw decision (JSON)"):
            st.json(decision.to_dict())


# --------------------------------------------------------------------------
# Tab 3: Direct policy RAG (Feature 1)
# --------------------------------------------------------------------------
with tab_policy:
    st.subheader("Ask about loan policies")
    samples = [
        "What is the minimum salary required for a personal loan?",
        "What credit score is needed for a home loan?",
        "What documents are required?",
        "How much down payment is required for a home loan?",
    ]
    st.caption("Sample questions: " + " · ".join(f"`{s}`" for s in samples))

    q = st.text_input("Your policy question", value=samples[0])
    if st.button("Get answer", use_container_width=True):
        if not key_ok:
            st.error("OPENAI_API_KEY is missing. Add it to your .env file.")
        else:
            try:
                ensure_index()
                with st.spinner("Searching policy documents..."):
                    st.markdown(answer_policy_question(q))
            except Exception as e:  # noqa: BLE001
                st.error(f"Error: {e}")
