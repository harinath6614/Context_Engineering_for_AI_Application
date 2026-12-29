# Context Engineering for AI Applications

A set of 10 small Python scripts that show how to build and manage the context you send to an LLM. Each script is a standalone example. It prints its input, the selected context, and the model's answer.

Most scripts use [LangChain](https://python.langchain.com/) and the [Groq](https://groq.com/) API (model `openai/gpt-oss-20b`).

## Contents

| File | Topic | What it shows |
| --- | --- | --- |
| `01_context_engineering.py` | Context vs. no context | The same question with and without useful context. |
| `02_prompt_vs_context.py` | Prompt vs. context | A stronger prompt alone compared with a simple prompt plus the needed context. |
| `03_context_window.py` | Context window | Limits a conversation to a word budget, keeping the newest messages first. No LLM is needed. |
| `04_context_selection.py` | Context selection | Picks only the context sources the question needs: user memory, order data, or policy. |
| `05_context_assembly.py` | Context assembly | Combines system instructions, user profile, memory, retrieved knowledge, and tool output. |
| `06_relevance_scoring.py` | Relevance scoring | Ranks documents by shared words with the question and sends the top matches. |
| `07_context_compression.py` | Context compression | Summarizes a long conversation to reduce its word count. |
| `08_jit_retrieval.py` | Just-in-time retrieval | Fetches the best matching topic from a knowledge base at question time. |
| `09_context_pollution.py` | Context pollution | Keeps recent messages in a bounded queue and replaces stale facts in memory. |
| `10_context_evaluation.py` | Context evaluation | Scores context against expected keywords and averages the result. |

## Requirements

- Python 3.10 or newer (`str | None` syntax is used in `04_context_selection.py`)
- A Groq API key (free tier available) for every script except `03_context_window.py`

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/harinath6614/Context_Engineering_for_AI_Application.git
   cd Context_Engineering_for_AI_Application
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and replace the placeholder with your key:

   ```bash
   cp .env.example .env
   ```

   ```env
   GROQ_API_KEY=your_api_key_here
   ```

   `.env` is listed in `.gitignore`, so the key is not committed.

## Run a script

```bash
python 01_context_engineering.py
```

Each script has its own hard-coded question and sample data near the bottom. Change them to try your own examples.

## Dependencies

See `requirements.txt`:

- `langchain`
- `langchain-core`
- `langchain-groq`
- `python-dotenv`

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE).
