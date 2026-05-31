import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

# --------------------
# Logging
# --------------------

LOG_PATH = Path(__file__).resolve().parent / "logs/app.log"


def configure_logging() -> logging.Logger:
    LOG_PATH.parent.mkdir(exist_ok=True)
    logger = logging.getLogger("py_search_agent")

    if not logger.handlers:
        handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

    return logger


logger = configure_logging()

SUPPORTED_LANGUAGES = ("ru", "en")
DEFAULT_LANGUAGE = "en"
current_language = DEFAULT_LANGUAGE

LOCALIZATIONS = {
    "ru": {
        "system_prompt": (
            "Ты аналитический исследователь. "
            "Отвечай на русском языке. "
            "Если информации недостаточно — используй Wikipedia."
        ),
        "user_request": "Расскажи историю искусственного интеллекта",
        "wikipedia_url": "https://ru.wikipedia.org/w/api.php",
        "page_not_found": "Страница не найдена. Попробуй уточнить запрос.",
        "description_missing": "Описание отсутствует.",
        "wikipedia_unavailable": "Wikipedia временно недоступна",
    },
    "en": {
        "system_prompt": (
            "You are an analytical researcher. "
            "Answer in English. "
            "Use Wikipedia when you need additional information."
        ),
        "user_request": "Tell me the history of artificial intelligence",
        "wikipedia_url": "https://en.wikipedia.org/w/api.php",
        "page_not_found": "Page not found. Try refining your query.",
        "description_missing": "Description is unavailable.",
        "wikipedia_unavailable": "Wikipedia is temporarily unavailable",
    },
}


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


class AgentLogHandler(BaseCallbackHandler):
    def on_chat_model_start(self, serialized, messages, **kwargs):
        payload = [
            [message.model_dump(mode="json") for message in batch]
            for batch in messages
        ]
        logger.info("LLM request: %s", to_json(payload))

    def on_llm_end(self, response, **kwargs):
        payload = [
            [
                generation.message.model_dump(mode="json")
                if hasattr(generation, "message")
                else generation.text
                for generation in batch
            ]
            for batch in response.generations
        ]
        logger.info("LLM response: %s", to_json(payload))

    def on_llm_error(self, error, **kwargs):
        logger.error(
            "LLM error: %s",
            error,
            exc_info=(type(error), error, error.__traceback__)
        )

    def on_tool_start(self, serialized, input_str, **kwargs):
        logger.info("Tool request: name=%s input=%s", serialized.get("name"), input_str)

    def on_tool_end(self, output, **kwargs):
        logger.info("Tool response: %s", output)

    def on_tool_error(self, error, **kwargs):
        logger.error(
            "Tool error: %s",
            error,
            exc_info=(type(error), error, error.__traceback__)
        )


# --------------------
# Tool
# --------------------

@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for background information."""
    localization = LOCALIZATIONS[current_language]

    try:
        response = requests.get(
            localization["wikipedia_url"],
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": 1,
                "prop": "extracts",
                "exintro": True,
                "explaintext": True,
                "redirects": 1,
                "format": "json",
                "formatversion": 2
            },
            headers={
                "User-Agent": "py-search-agent/1.0"
            },
            timeout=10
        )
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", [])

        if not pages:
            return localization["page_not_found"]

        page = pages[0]
        return f"{page['title']}\n\n{page.get('extract', localization['description_missing'])}"
    except (requests.RequestException, ValueError) as error:
        return f"{localization['wikipedia_unavailable']}: {error}"


tools = [search_wikipedia]

# --------------------
# Model
# --------------------

load_dotenv()


def build_agent(language: str):
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if not openai_api_key:
        raise RuntimeError("Переменная окружения OPENAI_API_KEY не задана")

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=openai_api_key,
        base_url=os.getenv("OPENAI_BASE_URL")
    )

    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=LOCALIZATIONS[language]["system_prompt"],
        checkpointer=InMemorySaver()
    )

# --------------------
# Run
# --------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LangChain research agent.")
    default_language = os.getenv("APP_LANGUAGE", DEFAULT_LANGUAGE)

    if default_language not in SUPPORTED_LANGUAGES:
        parser.error(
            f"APP_LANGUAGE must be one of: {', '.join(SUPPORTED_LANGUAGES)}"
        )

    parser.add_argument(
        "--language",
        choices=SUPPORTED_LANGUAGES,
        default=default_language,
        help="response language (default: APP_LANGUAGE or en)"
    )
    return parser.parse_args()


def main():
    global current_language

    args = parse_args()
    current_language = args.language
    agent = build_agent(current_language)
    user_request = LOCALIZATIONS[current_language]["user_request"]
    logger.info("Language: %s", current_language)
    logger.info("User request: %s", user_request)
    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": user_request
                }
            ]
        },
        config={
            "configurable": {
                "thread_id": "session1"
            },
            "callbacks": [AgentLogHandler()]
        }
    )

    answer = response["messages"][-1].content
    logger.info("Final answer: %s", answer)
    print(answer)


if __name__ == "__main__":
    main()
