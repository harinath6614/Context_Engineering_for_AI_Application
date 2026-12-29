from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


load_dotenv()


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


question = (
    "When does my subscription renew?"
)




# ==================================================
# APPROACH 1
# ONLY IMPROVE THE PROMPT
# ==================================================

prompt_engineering_prompt = (
    ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are an extremely accurate customer
support assistant.

Think carefully before answering.

Give the most precise answer possible.
"""
            ),
            (
                "human",
                "{question}"
            )
        ]
    )
)


prompt_chain = (
    prompt_engineering_prompt
    | llm
)


response1 = prompt_chain.invoke(
    {
        "question": question
    }
)


print("\nPROMPT ENGINEERING ONLY")
print("-" * 50)

print(
    response1.content
)




# ==================================================
# APPROACH 2
# ADD THE REQUIRED CONTEXT
# ==================================================

customer_context = """
CUSTOMER:

Customer ID: 101

Plan: AI Pro

Subscription Status: Active

Renewal Date: September 20
"""


context_engineering_prompt = (
    ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a customer support assistant.

Use the supplied customer information
to answer the question.
"""
            ),
            (
                "human",
                """
CUSTOMER INFORMATION:

{context}


QUESTION:

{question}
"""
            )
        ]
    )
)


context_chain = (
    context_engineering_prompt
    | llm
)


response2 = context_chain.invoke(
    {
        "context": customer_context,
        "question": question
    }
)


print("\nCONTEXT ENGINEERING")
print("-" * 50)

print(
    response2.content
)
