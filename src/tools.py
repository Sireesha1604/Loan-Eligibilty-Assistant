"""LangChain tools exposed to the agent.

- `policy_qa` -> Feature 1 RAG retrieval
- `check_loan_eligibility` -> Feature 2 rule engine + Feature 3 recommendations

The eligibility tool combines the deterministic rule engine with a
PromptTemplate + LLM chain that turns the raw decision into a friendly,
well-formatted explanation (satisfying the "PromptTemplate + LLMChain"
requirement).
"""
from typing import Optional

from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from src.eligibility import Applicant, check_eligibility
from src.llm import get_llm
from src.rag import get_retrieval_qa

# --- Feature 2/3: eligibility explanation chain (PromptTemplate + LLM) ---
EXPLAIN_PROMPT = PromptTemplate(
    input_variables=["decision_json"],
    template=(
        "You are a bank loan officer assistant. Based on the deterministic "
        "eligibility decision below (already computed by the rule engine), write "
        "a clear customer-facing explanation.\n\n"
        "Decision (JSON):\n{decision_json}\n\n"
        "Format your answer as:\n"
        "1. A verdict line: 'Eligible' or 'Currently not eligible.'\n"
        "2. A 'Reason:' section with one bullet per rule check.\n"
        "3. If not eligible, a 'Recommendation:' section with numbered steps.\n"
        "Do not invent numbers; use only what is in the decision."
    ),
)


def _explain_decision(decision_json: str) -> str:
    chain = EXPLAIN_PROMPT | get_llm() | StrOutputParser()
    return chain.invoke({"decision_json": decision_json})


class EligibilityArgs(BaseModel):
    name: str = Field(default="Applicant", description="Applicant's name")
    age: Optional[int] = Field(default=None, description="Age in years")
    salary: Optional[float] = Field(default=None, description="Monthly salary")
    loanAmount: Optional[float] = Field(default=None, description="Requested loan amount")
    creditScore: Optional[int] = Field(default=None, description="Credit score (300-900)")


def _check_loan_eligibility(
    name: str = "Applicant",
    age: Optional[int] = None,
    salary: Optional[float] = None,
    loanAmount: Optional[float] = None,
    creditScore: Optional[int] = None,
) -> str:
    """Run the rule engine and return a natural-language decision + reasons."""
    applicant = Applicant(
        name=name, age=age, salary=salary,
        loan_amount=loanAmount, credit_score=creditScore,
    )
    decision = check_eligibility(applicant)
    import json
    return _explain_decision(json.dumps(decision.to_dict(), indent=2))


def _policy_qa(question: str) -> str:
    """Answer a question about bank loan policies using RAG."""
    qa = get_retrieval_qa()
    result = qa.invoke({"query": question})
    return result["result"]


def build_tools() -> list[StructuredTool]:
    """Construct the tool list for the agent."""
    eligibility_tool = StructuredTool.from_function(
        func=_check_loan_eligibility,
        name="check_loan_eligibility",
        description=(
            "Check whether a customer is eligible for a loan and explain why. "
            "Use this whenever the user provides applicant details such as age, "
            "salary, loan amount, or credit score. Provide any known fields; "
            "missing fields can be left null."
        ),
        args_schema=EligibilityArgs,
    )
    policy_tool = StructuredTool.from_function(
        func=_policy_qa,
        name="policy_qa",
        description=(
            "Answer questions about bank loan products and policies (minimum "
            "salary, required credit score, required documents, interest rates, "
            "tenure, down payment, etc.). Input is the customer's question."
        ),
    )
    return [eligibility_tool, policy_tool]
