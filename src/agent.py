"""Level 3 + 4: LangChain agent with tools and conversation memory.

The agent routes each user turn to the right tool (policy RAG or the
eligibility checker) and remembers previous applicant details across turns.
"""
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.llm import get_llm
from src.tools import build_tools

SYSTEM_PROMPT = (
    "You are the Intelligent Loan Eligibility Assistant for a bank. "
    "You help customers with three things:\n"
    "1. Answering questions about loan products and policies (use the "
    "`policy_qa` tool).\n"
    "2. Checking loan eligibility from applicant details (use the "
    "`check_loan_eligibility` tool).\n"
    "3. Explaining approvals/rejections and giving next-step recommendations.\n\n"
    "Guidelines:\n"
    "- Remember applicant details the customer shared earlier in the "
    "conversation and reuse them; only ask for what is truly missing.\n"
    "- When the customer asks 'why was the loan rejected?' or 'how can I "
    "improve?', reuse the most recent eligibility result.\n"
    "- Be accurate: never invent policy numbers; rely on the tools.\n"
    "- Be concise, professional, and empathetic."
)


def build_agent(verbose: bool = False) -> AgentExecutor:
    """Create an AgentExecutor with tool-calling and buffer memory."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="output",
    )
    agent = create_tool_calling_agent(get_llm(), build_tools(), prompt)
    return AgentExecutor(
        agent=agent,
        tools=build_tools(),
        memory=memory,
        verbose=verbose,
        handle_parsing_errors=True,
        max_iterations=6,
    )
