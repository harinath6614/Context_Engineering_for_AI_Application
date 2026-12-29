import re

from dotenv import load_dotenv

from langchain_core.prompts import (
    ChatPromptTemplate
)

from langchain_groq import ChatGroq


load_dotenv()


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# --------------------------------------------------
# KNOWLEDGE BASE
# --------------------------------------------------

knowledge_base = {

    "refund": """
Customers can request a refund
within 30 days after purchase.
""",

    "password": """
Users can reset their password from:

Settings
>
Security
>
Reset Password
""",

    "shipping": """
Standard shipping normally takes
3 to 5 business days.
""",

    "subscription": """
Subscriptions can be cancelled
from:

Account
>
Billing
>
Cancel Subscription
"""
}


# --------------------------------------------------
# TOKENIZER
# --------------------------------------------------

def tokenize(
    text: str
) -> set[str]:

    return set(
        re.findall(
            r"\b[a-zA-Z]+\b",
            text.lower()
        )
    )


# --------------------------------------------------
# JUST-IN-TIME RETRIEVAL
# --------------------------------------------------

def retrieve_context(
    question: str
) -> str:

    question_words = (
        tokenize(question)
    )


    best_topic = None

    best_score = 0


    for (
        topic,
        content
    ) in knowledge_base.items():

        searchable_text = (
            topic
            + " "
            + content
        )


        content_words = (
            tokenize(
                searchable_text
            )
        )


        score = len(
            question_words
            &
            content_words
        )


        if score > best_score:

            best_score = score

            best_topic = topic


    if best_topic is None:

        return (
            "No relevant context found."
        )


    return knowledge_base[
        best_topic
    ]


# --------------------------------------------------
# LANGCHAIN PROMPT
# --------------------------------------------------

prompt = (
    ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a customer support assistant.

Answer using only the supplied
context.
"""
            ),

            (
                "human",
                """
CONTEXT:

{context}


QUESTION:

{question}
"""
            )
        ]
    )
)


chain = (
    prompt
    | llm
)


# --------------------------------------------------
# TEST MULTIPLE QUESTIONS
# --------------------------------------------------

questions = [

    "How long do I have to request a refund?",

    "How can I reset my password?",

    "How many days does shipping take?",

    "How can I cancel my subscription?"
]


for question in questions:

    # Retrieve context only now,
    # when we actually need it.

    context = (
        retrieve_context(
            question
        )
    )


    response = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )


    print("\nQUESTION")
    print("-" * 50)

    print(
        question
    )


    print("\nJIT CONTEXT")

    print(
        context
    )


    print("\nANSWER")

    print(
        response.content
    )


    print(
        "=" * 70
    )