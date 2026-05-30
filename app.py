import os

import requests
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

# --------------------
# Tool
# --------------------

@tool
def search_wikipedia(query: str) -> str:
    """Найди справочную информацию в Wikipedia."""
    try:
        response = requests.get(
            "https://ru.wikipedia.org/w/api.php",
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
            return "Страница не найдена. Попробуй уточнить запрос."

        page = pages[0]
        return f"{page['title']}\n\n{page.get('extract', 'Описание отсутствует.')}"
    except (requests.RequestException, ValueError) as error:
        return f"Wikipedia временно недоступна: {error}"


tools = [search_wikipedia]

# --------------------
# Model
# --------------------

load_dotenv()


def build_agent():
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
        system_prompt=(
            "Ты аналитический исследователь. "
            "Если информации недостаточно — используй Wikipedia."
        ),
        checkpointer=InMemorySaver()
    )

# --------------------
# Run
# --------------------

def main():
    agent = build_agent()
    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Расскажи историю искусственного интеллекта"
                }
            ]
        },
        config={
            "configurable": {
                "thread_id": "session1"
            }
        }
    )

    print(response["messages"][-1].content)


if __name__ == "__main__":
    main()
