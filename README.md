# Python Research Agent with LangChain

A small research-agent prototype built with LangChain. The agent receives a
question, decides whether it needs additional context, and can query Wikipedia
before producing an answer.

The current version is intentionally simple: it runs one predefined research
request from `app.py`, keeps the conversation state in memory, prints the final
answer to the terminal, and writes execution details to `logs/app.log`.

## Features

- LangChain agent with a configurable OpenAI-compatible API endpoint
- `search_wikipedia` tool for retrieving introductory Wikipedia extracts
- Russian and English response modes with matching Wikipedia sources
- In-memory conversation checkpointing with LangGraph
- Callback-based logging for user requests, model calls, tool calls, errors,
  and final answers
- Environment-based configuration via `.env`

## Tech Stack

- Python 3
- [LangChain](https://python.langchain.com/)
- [LangChain OpenAI](https://python.langchain.com/docs/integrations/chat/openai/)
- [LangGraph](https://langchain-ai.github.io/langgraph/) in-memory checkpointing
- [Requests](https://requests.readthedocs.io/) for Wikipedia API calls
- [python-dotenv](https://github.com/theskumar/python-dotenv) for local
  environment variables

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your_api_key
```

Optionally, set an OpenAI-compatible API endpoint:

```dotenv
OPENAI_BASE_URL=https://your-provider.example/v1
```

The default language is English. Set `APP_LANGUAGE` to use another supported
language:

```dotenv
APP_LANGUAGE=ru
```

## Running the Agent

Run the application from the project root:

```bash
python app.py
```

You can override the language from the command line:

```bash
python app.py --language ru
```

Supported language codes are `ru` and `en`. The command-line option takes
priority over `APP_LANGUAGE`.

The script sends the predefined request from `main()` to the agent and prints
the localized final answer. The system prompt, initial question, Wikipedia
endpoint, and tool messages use the selected language. Execution logs are
written to:

```text
logs/app.log
```

To try another request, update the matching `user_request` value in the
`LOCALIZATIONS` dictionary in `app.py`.

## Roadmap

1. **Interactive mode**  
   Add a terminal chat loop or a lightweight web interface so users can enter
   research questions without editing the source code.

2. **Structured log storage**  
   Store each run or session in a separate timestamped file, and consider a
   JSON Lines format for easier parsing and analysis.

3. **Token usage tracking**  
   Collect prompt, completion, and total token counts for each model call and
   print a per-request summary with optional cost estimates.

4. **Richer observability**  
   Include the selected model, tool name, tool arguments, execution duration,
   session ID, and request ID in structured log records.

5. **Persistent research sessions and broader sources**  
   Replace in-memory checkpointing with persistent storage and add more
   research tools, such as additional encyclopedias, documentation sources, or
   web search providers.
