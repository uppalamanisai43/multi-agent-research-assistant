from typing import TypedDict, List, Dict
import time

import streamlit as st
from groq import RateLimitError, NotFoundError, BadRequestError
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from tavily import TavilyClient


class ResearchState(TypedDict):
    topic: str
    depth: str
    plan: str
    queries: List[str]
    sources: List[Dict[str, str]]
    critic_feedback: str
    decision: str
    iteration_count: int
    report: str
    events: List[str]


# Groq retires models regularly (groq/compound-mini shut down 09/21/26 and
# qwen/qwen3.6-27b on 09/14/26), so try several models in order and let an
# optional GROQ_MODEL secret override the first choice.
# Current list: https://console.groq.com/docs/deprecations
DEFAULT_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def _model_list() -> List[str]:
    models = list(DEFAULT_MODELS)
    custom = st.secrets.get("GROQ_MODEL", "")
    if custom:
        models = [custom] + [m for m in models if m != custom]
    return models


_llm_cache = {}


def get_llm(model: str, max_tokens: int) -> ChatGroq:
    key = (model, max_tokens)
    if key not in _llm_cache:
        kwargs = {}
        if model.startswith("openai/gpt-oss"):
            # Reasoning tokens count toward max_tokens; keep them small so the
            # visible answer is not cut off or left empty.
            kwargs["reasoning_effort"] = "low"
        _llm_cache[key] = ChatGroq(
            model=model,
            api_key=st.secrets["GROQ_API_KEY"],
            max_tokens=max_tokens,
            temperature=0.3,
            max_retries=0,
            **kwargs
        )
    return _llm_cache[key]


tavily = TavilyClient(
    api_key=st.secrets["TAVILY_API_KEY"]
)


def remove_thinking(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def ask_llm(prompt: str, max_tokens: int = 1500) -> str:
    last_error = None

    for model in _model_list():
        llm = get_llm(model, max_tokens)

        for attempt in range(3):
            try:
                text = remove_thinking(llm.invoke(prompt).content or "")
                if text:
                    return text
                last_error = RuntimeError(f"{model} returned an empty reply.")
                break
            except RateLimitError as error:
                last_error = error
                if attempt < 2:
                    time.sleep(8 * (attempt + 1))
            except (NotFoundError, BadRequestError) as error:
                # Model retired or parameter not supported: try the next model.
                last_error = error
                break

    raise RuntimeError(
        "No Groq model could answer. Check the model names at "
        "https://console.groq.com/docs/deprecations"
    ) from last_error


def planner(state: ResearchState):
    feedback = state.get("critic_feedback", "")

    prompt = f"""
You are a research planner.

Topic: {state["topic"]}
Research depth: {state["depth"]}
Critic feedback: {feedback or "No previous feedback."}

Create a short research plan and exactly three web-search queries.

For Quick, use direct broad queries.
For Standard, cover benefits, risks, and evidence.
For Deep, use detailed queries covering evidence, limitations, and policy context.

If critic feedback exists, target the missing information.

Use exactly this format:

PLAN:
<plan>

QUERIES:
- <query 1>
- <query 2>
- <query 3>
"""

    response = ask_llm(prompt)

    if "QUERIES:" in response:
        plan_part, query_part = response.split("QUERIES:", 1)
    else:
        plan_part, query_part = response, ""

    queries = [
        line.lstrip("- ").strip()
        for line in query_part.splitlines()
        if line.strip().startswith("-")
    ]

    return {
        "plan": plan_part.replace("PLAN:", "").strip(),
        "queries": queries[:3] or [state["topic"]],
        "events": state.get("events", []) + [
            "Planner created the research plan."
        ]
    }


def researcher(state: ResearchState):
    collected_sources = []

    for query in state["queries"]:
        try:
            response = tavily.search(
                query=query,
                search_depth="basic",
                max_results=2
            )
        except Exception:
            continue

        for item in response.get("results", []):
            collected_sources.append({
                "title": item.get("title", "Untitled source"),
                "url": item.get("url", ""),
                "content": item.get("content", "")
            })

    unique_sources = []
    seen_urls = set()

    for source in collected_sources:
        if source["url"] and source["url"] not in seen_urls:
            unique_sources.append(source)
            seen_urls.add(source["url"])

    sources = unique_sources[:5]

    return {
        "sources": sources,
        "events": state["events"] + [
            f"Researcher collected {len(sources)} sources."
        ]
    }


def critic(state: ResearchState):
    source_text = "\n\n".join(
        f"Title: {source['title']}\n"
        f"URL: {source['url']}\n"
        f"Snippet: {source['content'][:250]}"
        for source in state["sources"]
    )

    prompt = f"""
You are a research critic.

Topic: {state["topic"]}
Research plan: {state["plan"]}

Review these sources. Use APPROVE if they are sufficient for a short factual
report; otherwise use RESEARCH_MORE.

Reply in exactly this format:

DECISION: APPROVE or RESEARCH_MORE
FEEDBACK: <brief feedback>

Sources:
{source_text}
"""

    response = ask_llm(prompt)
    decision = "RESEARCH_MORE" if "RESEARCH_MORE" in response else "APPROVE"

    return {
        "decision": decision,
        "critic_feedback": response.split("FEEDBACK:", 1)[-1].strip(),
        "iteration_count": state["iteration_count"] + 1,
        "events": state["events"] + [f"Critic decision: {decision}"]
    }


def writer(state: ResearchState):
    source_text = "\n\n".join(
        f"[{index}] {source['title']}\n"
        f"URL: {source['url']}\n"
        f"Content: {source['content'][:350]}"
        for index, source in enumerate(state["sources"], start=1)
    )

    prompt = f"""
You are a careful research report writer.

Topic: {state["topic"]}
Research depth: {state["depth"]}
Research plan: {state["plan"]}
Critic feedback: {state["critic_feedback"]}

Write a concise Markdown report with:

# Title
## Executive Summary
## Key Findings
## Limitations
## Sources

Rules:
- Use only the sources given below.
- Never invent facts or URLs.
- Cite claims in the report as [1], [2], and so on.
- Under ## Sources, use exactly this format:

- [1] Source title — https://example.com

- Never put citation labels such as [1] or 【1】 inside a URL.
- Do not show reasoning or think tags.
- For finance-related topics, include this statement under Limitations:
  "Educational research only — not financial advice."

Sources:
{source_text}
"""

    return {
        "report": ask_llm(prompt, max_tokens=3000),
        "events": state["events"] + ["Writer generated the final report."]
    }


def choose_next_step(state: ResearchState):
    if (
        state["decision"] == "RESEARCH_MORE"
        and state["iteration_count"] < 3
    ):
        return "planner"
    return "writer"


graph = StateGraph(ResearchState)

graph.add_node("planner", planner)
graph.add_node("researcher", researcher)
graph.add_node("critic", critic)
graph.add_node("writer", writer)

graph.set_entry_point("planner")
graph.add_edge("planner", "researcher")
graph.add_edge("researcher", "critic")

graph.add_conditional_edges(
    "critic",
    choose_next_step,
    {"planner": "planner", "writer": "writer"}
)

graph.add_edge("writer", END)

research_app = graph.compile()
