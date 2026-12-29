from collections import deque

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
# CONVERSATION MANAGER
# --------------------------------------------------

class ConversationManager:

    def __init__(
        self,
        recent_limit: int = 4
    ):

        # Keep only recent messages
        self.recent_messages = deque(
            maxlen=recent_limit
        )


        # Store important facts
        self.memory = {}


    # ----------------------------------------------
    # ADD OR UPDATE MEMORY
    # ----------------------------------------------

    def update_memory(
        self,
        key: str,
        value: str
    ):

        # New value automatically
        # replaces stale value.

        self.memory[key] = value


    # ----------------------------------------------
    # ADD MESSAGE
    # ----------------------------------------------

    def add_message(
        self,
        role: str,
        content: str
    ):

        self.recent_messages.append(
            {
                "role": role,
                "content": content
            }
        )


    # ----------------------------------------------
    # BUILD CLEAN CONTEXT
    # ----------------------------------------------

    def build_context(
        self
    ) -> str:

        memory_text = "\n".join(
            f"{key}: {value}"
            for (
                key,
                value
            ) in self.memory.items()
        )


        conversation_text = "\n".join(
            (
                f"{message['role']}: "
                f"{message['content']}"
            )
            for message
            in self.recent_messages
        )


        return f"""
==============================
IMPORTANT MEMORY
==============================

{memory_text}


==============================
RECENT CONVERSATION
==============================

{conversation_text}
"""


# --------------------------------------------------
# CREATE MANAGER
# --------------------------------------------------

manager = ConversationManager(
    recent_limit=4
)


# --------------------------------------------------
# OLD USER PREFERENCE
# --------------------------------------------------

manager.update_memory(
    "preferred_language",
    "Java"
)


manager.add_message(
    "user",
    "I mainly work with Java."
)


manager.add_message(
    "assistant",
    "Understood."
)


# --------------------------------------------------
# USER CHANGES PREFERENCE
# --------------------------------------------------

manager.update_memory(
    "preferred_language",
    "Python"
)


manager.add_message(
    "user",
    (
        "I have switched to Python. "
        "It is now my preferred language."
    )
)


manager.add_message(
    "assistant",
    "Great, I will keep that in mind."
)


manager.add_message(
    "user",
    (
        "Which Python API framework "
        "should I learn?"
    )
)


# --------------------------------------------------
# BUILD CLEAN CONTEXT
# --------------------------------------------------

context = (
    manager.build_context()
)


print("\nFINAL CLEAN CONTEXT")
print("-" * 50)

print(
    context
)


# --------------------------------------------------
# LANGCHAIN PROMPT
# --------------------------------------------------

prompt = (
    ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are an AI Engineering mentor.

Use the user's current memory and
recent conversation to answer.
"""
            ),

            (
                "human",
                """
CONTEXT:

{context}


Answer the user's most recent question.
"""
            )
        ]
    )
)


chain = (
    prompt
    | llm
)


response = chain.invoke(
    {
        "context": context
    }
)


print("\nMODEL ANSWER")
print("-" * 50)

print(
    response.content
)
