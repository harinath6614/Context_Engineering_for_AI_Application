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
# LONG CONVERSATION
# --------------------------------------------------

conversation = """
User:
I want to purchase a car.

Assistant:
What type of car are you looking for?

User:
I prefer an SUV.

Assistant:
What is your approximate budget?

User:
Around 30 lakh.

Assistant:
Do you have any preferred brand?

User:
Toyota would be better.

Assistant:
What features matter to you?

User:
Good fuel economy.

User:
I also prefer a hybrid vehicle.

User:
Maintenance cost should be low.

User:
I want to keep the car
for several years.

User:
Reliability is very important to me.
"""




# --------------------------------------------------
# SUMMARIZATION PROMPT
# --------------------------------------------------

summary_prompt = (
    ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a memory compression assistant.

Summarize conversations while keeping
only information that may be useful
in future conversations.

Remove greetings, repetition,
and unnecessary dialogue.

Return a short paragraph.
"""
            ),

            (
                "human",
                """
CONVERSATION:

{conversation}
"""
            )
        ]
    )
)


summary_chain = (
    summary_prompt
    | llm
)



# --------------------------------------------------
# SUMMARIZE
# --------------------------------------------------

response = summary_chain.invoke(
    {
        "conversation": conversation
    }
)


compressed_context = (
    response.content
)




# --------------------------------------------------
# DISPLAY
# --------------------------------------------------

print("\nORIGINAL CONVERSATION")
print("-" * 50)

print(
    conversation
)


print("\nCOMPRESSED CONTEXT")
print("-" * 50)

print(
    compressed_context
)


print(
    "\nOriginal Words:",
    len(
        conversation.split()
    )
)


print(
    "Compressed Words:",
    len(
        compressed_context.split()
    )
)