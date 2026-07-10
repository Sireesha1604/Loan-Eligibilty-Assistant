# 🏦 Intelligent Loan Eligibility Assistant

An AI-powered assistant built with **LangChain** + **Streamlit** that answers
loan-policy questions, checks eligibility against bank rules, explains
approvals/rejections, and gives personalized next-step recommendations.

This implements the full BFSI case study across all levels:

| Feature | Description | LangChain components |
|---|---|---|
| **1. Loan Policy Q&A (RAG)** | Answer questions from uploaded policy documents | Document Loader, Text Splitter, Embeddings, FAISS Vector Store, RetrievalQA |
| **2. Eligibility Checker** | Rule engine over age / salary / credit score / loan amount | PromptTemplate + LLM chain |
| **3. Recommendations** | Actionable steps when not eligible | PromptTemplate |
| **Level 3. Agent** | One assistant that routes to the right tool | Tools + Tool-Calling Agent |
| **Level 4. Memory** | Remembers applicant details across turns | ConversationBufferMemory |

## Architecture

```
                 User
                  │
          LangChain Agent  (tool-calling + memory)
                  │
      ┌───────────┴───────────┐
Eligibility Tool          Policy RAG Tool
      │                        │
 Rule Engine             FAISS Vector DB
      │                        │
 Loan Decision           Policy Documents
```

## Tech Stack
- **LLM:** Claude (via an OpenAI-compatible gateway, using `ChatOpenAI` + `base_url`)
- **Framework:** LangChain
- **Vector DB:** FAISS
- **Embeddings:** HuggingFace `all-MiniLM-L6-v2` (runs locally, no API key)
- **Frontend:** Streamlit
- **Backend:** Python

## Setup

1. **Create a virtual environment & install dependencies**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment**
   ```powershell
   copy .env.example .env
   ```
   Then edit `.env` and set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `LLM_MODEL`.
   (A working `.env` has already been generated for you.)

3. **Run the app**
   ```powershell
   streamlit run app.py
   ```
   The policy index is built automatically on first use. On the very first run,
   the embedding model (~90 MB) is downloaded once.

## Project Structure
```
loan-eligibility-assistant/
├── app.py                 # Streamlit UI (3 tabs)
├── config.py              # Env-driven config + business rules
├── requirements.txt
├── .env / .env.example
├── data/policies/         # Bank policy documents (RAG knowledge base)
│   ├── personal_loan_policy.md
│   ├── home_loan_policy.md
│   ├── credit_score_guidelines.md
│   └── required_documents.md
├── src/
│   ├── llm.py             # LLM + embeddings factory
│   ├── rag.py             # Feature 1: loader→splitter→FAISS→RetrievalQA
│   ├── eligibility.py     # Feature 2/3: rule engine + recommendations
│   ├── tools.py           # LangChain tools (policy_qa, check_loan_eligibility)
│   └── agent.py           # Level 3/4: tool-calling agent + memory
└── tests/
    └── test_eligibility.py
```

## Business Rules
| Rule | Criteria |
|---|---|
| Age | ≥ 21 |
| Salary (annual) | ≥ 30,000 |
| Credit score | ≥ 700 |
| Loan amount | ≤ 10 × monthly salary |

## Sample Questions to Test
- *What is the minimum salary required for a personal loan?*
- *Is a customer with salary 50000 and credit score 720 eligible for a 400000 loan?*
- *Why was the loan rejected?* (after a check — uses memory)
- *What documents are required?*
- *How can the applicant improve eligibility?*

## Run the offline tests (no API key needed)
```powershell
python tests/test_eligibility.py
```
