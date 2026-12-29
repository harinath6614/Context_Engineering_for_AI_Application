from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq


# --------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# CREATE THE LLM
# --------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)



# --------------------------------------------------
# EXAMPLE 1: WITHOUT USEFUL CONTEXT
# --------------------------------------------------

without_context_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful customer support assistant.
"""
        ),
        (
            "human",
            "{question}"
        )
    ]
)


without_context_chain = (
    without_context_prompt
    | llm
)



# --------------------------------------------------
# EXAMPLE 2: WITH CONTEXT
# --------------------------------------------------

with_context_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a customer support assistant.

Answer the customer's question using
the provided context.

If the answer is not available in the
context, clearly say that you do not know.
"""
        ),
        (
            "human",
            """
CONTEXT:

{context}


CUSTOMER QUESTION:

{question}
"""
        )
    ]
)


with_context_chain = (
    with_context_prompt
    | llm
)



# --------------------------------------------------
# CUSTOMER QUESTION
# --------------------------------------------------

question = "Can I return my laptop?"



# --------------------------------------------------
# USEFUL CONTEXT
# --------------------------------------------------

context = """
COMPANY RETURN POLICY:

Electronics can be returned within
30 days of purchase.

The product must not have physical damage.


CUSTOMER INFORMATION:

Customer type: Premium


ORDER INFORMATION:

Product: Laptop

Purchased: 10 days ago

Condition: Good
"""



# --------------------------------------------------
# WITHOUT CONTEXT
# --------------------------------------------------

response_without_context = (
    without_context_chain.invoke(
        {
            "question": question
        }
    )
)


print("\nWITHOUT CONTEXT")
print("-" * 50)

print(
    response_without_context.content
)




# --------------------------------------------------
# WITH CONTEXT
# --------------------------------------------------

response_with_context = (
    with_context_chain.invoke(
        {
            "context": context,
            "question": question
        }
    )
)


print("\nWITH CONTEXT")
print("-" * 50)

print(
    response_with_context.content
)