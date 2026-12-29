from typing import List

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
# TEST DATASET
# --------------------------------------------------

TEST_CASES = [

    {
        "question": (
            "How long is the return period?"
        ),

        "context": """
Products can be returned
within 30 days.
""",

        "expected_keywords": [
            "30 days"
        ]
    },

    {
        "question": (
            "How long does shipping take?"
        ),

        "context": """
Standard shipping normally takes
3 to 5 business days.
""",

        "expected_keywords": [
            "3",
            "5",
            "business days"
        ]
    },

    {
        "question": (
            "How can I reset my password?"
        ),

        "context": """
Users can reset their password from
Settings > Security > Reset Password.
""",

        "expected_keywords": [
            "Settings",
            "Security",
            "Reset Password"
        ]
    }
]


# --------------------------------------------------
# SIMPLE CONTEXT EVALUATION
# --------------------------------------------------

def evaluate_context(
    context: str,
    expected_keywords: List[str]
):

    context_lower = (
        context.lower()
    )


    found = []

    missing = []


    for keyword in expected_keywords:

        if (
            keyword.lower()
            in context_lower
        ):

            found.append(
                keyword
            )

        else:

            missing.append(
                keyword
            )


    if expected_keywords:

        score = (
            len(found)
            /
            len(expected_keywords)
        )

    else:

        score = 0


    return {
        "score": score,
        "found": found,
        "missing": missing
    }


# --------------------------------------------------
# LLM ANSWER PROMPT
# --------------------------------------------------

prompt = (
    ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
Answer the question using only
the supplied context.

If the answer is unavailable,
say that you do not know.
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
# RUN EVALUATION
# --------------------------------------------------

total_score = 0


for test_case in TEST_CASES:

    evaluation = (
        evaluate_context(
            test_case["context"],
            test_case[
                "expected_keywords"
            ]
        )
    )


    total_score += (
        evaluation["score"]
    )


    response = chain.invoke(
        {
            "context": (
                test_case["context"]
            ),

            "question": (
                test_case["question"]
            )
        }
    )


    print("\nQUESTION")
    print("-" * 50)

    print(
        test_case["question"]
    )


    print("\nCONTEXT SCORE")

    print(
        round(
            evaluation["score"],
            2
        )
    )


    print("\nFOUND")

    print(
        evaluation["found"]
    )


    print("\nMISSING")

    print(
        evaluation["missing"]
    )


    print("\nMODEL ANSWER")

    print(
        response.content
    )


    print(
        "=" * 70
    )


# --------------------------------------------------
# AVERAGE SCORE
# --------------------------------------------------

average_score = (
    total_score
    /
    len(TEST_CASES)
)


print(
    "\nAVERAGE CONTEXT QUALITY:",
    round(
        average_score,
        2
    )
)