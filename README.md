# 🔎 Multi-Agent Research Assistant

An AI research tool where **four specialised agents work together as a team**. You type a topic, and they plan the research, search the live web, check the quality of what they found, and write a cited report you can download.

Built with **LangGraph, Streamlit, Groq, Tavily and Python**.

> **Live demo:** add your Streamlit app link here
> **Source code:** https://github.com/uppalamanisai43/multi-agent-research-assistant

---

## Table of Contents

1. [What this project does](#what-this-project-does)
2. [Features](#features)
3. [How it works](#how-it-works)
4. [Meet the four agents](#meet-the-four-agents)
5. [Research depth modes](#research-depth-modes)
6. [Tech stack](#tech-stack)
7. [Project structure](#project-structure)
8. [Getting started (run it on your computer)](#getting-started-run-it-on-your-computer)
9. [Deploying on Streamlit Community Cloud](#deploying-on-streamlit-community-cloud)
10. [How to use the app](#how-to-use-the-app)
11. [Example output](#example-output)
12. [Configuration](#configuration)
13. [Troubleshooting](#troubleshooting)
14. [Limitations](#limitations)
15. [Future improvements](#future-improvements)
16. [Disclaimer](#disclaimer)

---

## What this project does

Searching the web and writing a summary by hand takes a long time. A single AI prompt is quick, but it can make up facts and rarely shows where information came from.

This project fixes both problems with a **multi-agent workflow**. Instead of asking one AI to do everything, the work is split between four agents. Each has one clear job:

- one **plans** what to search for,
- one **searches** the real web,
- one **reviews** whether the sources are good enough,
- one **writes** the final report, using only those sources.

If the reviewer decides the sources are not good enough, the process loops back and searches again (up to 3 times). The final report has numbered citations like `[1]`, `[2]` that link to real web pages.

---

## Features

| Feature | Description |
|---|---|
| 🤖 **4-agent pipeline** | Planner, Researcher, Critic and Writer, connected with LangGraph |
| 🔁 **Feedback loop** | The Critic can send the work back for more research, capped at **3 iterations** |
| 🌐 **Live web search** | Uses the Tavily search API, so information is current, not just what the AI remembers |
| 📚 **Source-attributed reports** | Every claim is cited as `[1]`, `[2]` and the Sources section lists each URL |
| ⚡ **Quick, Standard and Deep modes** | Choose how detailed the research should be |
| 📡 **Live agent status** | Watch each agent finish its step in real time |
| ⬇️ **Download report** | Save the report as a Markdown (`.md`) file |
| ⏱️ **Rate-limit handling** | If Groq says "too many requests", the app waits and retries automatically |
| 🔄 **Model fallback** | If one Groq model is retired, the app tries the next one |
| ⚠️ **Finance disclaimer** | A clear notice that reports are educational, not financial advice |

---

## How it works

```mermaid
flowchart LR
    U([👤 You enter a topic]) --> P[🧭 Planner]
    P --> R[🌐 Researcher]
    R --> C{🧐 Critic}
    C -- "RESEARCH_MORE\n(max 3 loops)" --> P
    C -- "APPROVE" --> W[✍️ Writer]
    W --> O([📄 Cited Markdown report])
```

In plain words:

1. You type a topic and pick a depth.
2. The **Planner** writes a short plan and three search queries.
3. The **Researcher** runs those queries on the web and collects sources.
4. The **Critic** reads the sources and decides:
   - **APPROVE**: there is enough information, move on.
   - **RESEARCH_MORE**: something important is missing, so go back to the Planner with feedback about what to look for.
5. After approval (or after 3 loops), the **Writer** produces the final report using only the collected sources.

### The shared "state"

All four agents read from and write to one shared notebook called the **state**. LangGraph passes it from agent to agent. It holds:

| Field | Meaning |
|---|---|
| `topic` | What you asked about |
| `depth` | Quick, Standard or Deep |
| `plan` | The Planner's research plan |
| `queries` | The three search queries |
| `sources` | Web results collected (title, URL, text snippet) |
| `critic_feedback` | What the Critic thinks is missing |
| `decision` | `APPROVE` or `RESEARCH_MORE` |
| `iteration_count` | How many Critic reviews have happened (used for the 3-loop cap) |
| `report` | The final Markdown report |
| `events` | Progress messages shown live in the app |

---

## Meet the four agents

### 1. 🧭 Planner
**Job:** decide what to search for.
It receives the topic, the depth and any feedback from the Critic. It returns a short plan and exactly three search queries. On a second or third loop, it uses the Critic's feedback to aim the new queries at whatever was missing.

### 2. 🌐 Researcher
**Job:** gather evidence from the web.
It sends each query to Tavily, collects the titles, URLs and text snippets, removes duplicate links, and keeps the best set of sources. This agent does not use the AI model. It only does the searching.

### 3. 🧐 Critic
**Job:** quality control.
It reads the sources and answers in a fixed format: `DECISION: APPROVE` or `DECISION: RESEARCH_MORE`, plus short feedback. This is what makes the system "agentic". It can notice a gap and make the team try again.

### 4. ✍️ Writer
**Job:** write the report.
It gets the topic, plan, feedback and sources, and writes a Markdown report with these sections: **Title, Executive Summary, Key Findings, Limitations, Sources**. It is told to use only the provided sources, never invent facts or links, and cite everything as `[1]`, `[2]` and so on.

---

## Research depth modes

| Mode | Best for | What the Planner is told to do |
|---|---|---|
| **Quick** | A fast overview | Use direct, broad queries |
| **Standard** *(default)* | Balanced research | Cover benefits, risks and evidence |
| **Deep** | Thorough work | Use detailed queries on evidence, limitations and policy context |

---

## Tech stack

| Tool | Role in the project |
|---|---|
| **Python 3.10+** | Main programming language |
| **LangGraph** | Connects the agents into a workflow with a loop and a decision point |
| **LangChain Groq** | Lets the code talk to Groq's language models |
| **Groq** | Very fast LLM inference (the "brain" of the Planner, Critic and Writer) |
| **Tavily** | Web search API built for AI apps (the Researcher's tool) |
| **Streamlit** | The web interface, plus free hosting on Streamlit Community Cloud |

---

## Project structure

```
multi-agent-research-assistant/
├── app.py             # Streamlit user interface
├── graph.py           # The 4 agents and the LangGraph workflow
├── requirements.txt   # Python packages to install
└── README.md          # This file
```

**`app.py`** draws the page: title, depth selector, topic box, Generate button, live status panel, the report and the download button. It calls the workflow and streams progress as each agent finishes.

**`graph.py`** is the core of the project. It defines the shared state, the four agent functions, the rule for looping back, and the compiled LangGraph workflow (`research_app`).

---

## Getting started (run it on your computer)

### Step 1: Get your free API keys

You need two keys. Both have free tiers.

| Service | Where to get it | What it is used for |
|---|---|---|
| **Groq** | https://console.groq.com → *API Keys* | The language model |
| **Tavily** | https://tavily.com → sign up → *API Keys* | Web search |

### Step 2: Download the project

```bash
git clone https://github.com/uppalamanisai43/multi-agent-research-assistant.git
cd multi-agent-research-assistant
```

### Step 3: Create a virtual environment (recommended)

```bash
python -m venv venv

# Mac / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### Step 4: Install the packages

```bash
pip install -r requirements.txt
```

### Step 5: Add your keys

Create a folder named `.streamlit` and, inside it, a file named `secrets.toml`:

```
multi-agent-research-assistant/
└── .streamlit/
    └── secrets.toml
```

Put this inside `secrets.toml`, using your real keys:

```toml
GROQ_API_KEY = "paste-your-groq-key-here"
TAVILY_API_KEY = "paste-your-tavily-key-here"
```

> 🔒 **Never upload `secrets.toml` to GitHub.** It holds your private keys. Add `.streamlit/secrets.toml` to a `.gitignore` file so it is never committed.

### Step 6: Run the app

```bash
streamlit run app.py
```

Your browser opens at `http://localhost:8501`.

---

## Deploying on Streamlit Community Cloud

You can host the app for free:

1. Push your code to a **public GitHub repository**.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose your repository and branch, and set the main file to `app.py`.
4. Open **Advanced settings → Secrets** and paste:
   ```toml
   GROQ_API_KEY = "your-groq-key"
   TAVILY_API_KEY = "your-tavily-key"
   ```
5. Click **Deploy**. In a minute or two you get a public link.

To update the app later, just push changes to GitHub. Streamlit redeploys automatically. If it ever looks stuck, open the app's **⋮ menu → Reboot app**.

---

## How to use the app

1. **Choose a research depth**: Quick, Standard or Deep.
2. **Type a topic** in the text box, for example:
   *"Benefits and risks of artificial intelligence in education"*
3. Click **Generate Report**.
4. Watch the status panel as each agent completes:
   - ✅ Planner created the research plan.
   - ✅ Researcher collected N sources.
   - ✅ Critic decision: APPROVE
   - ✅ Writer generated the final report.
5. Read the report on the page.
6. Click **Download Markdown Report** to save it as `research_report.md`.

**Tips for better results**
- Be specific. *"Impact of AI tutors on high-school math scores"* works better than *"AI"*.
- Use **Deep** for complex or controversial topics.
- Always open the cited links to verify important facts.

---

## Example output

For the topic *"Benefits and risks of artificial intelligence in education"*, the app produces a report shaped like this:

```markdown
# Benefits and Risks of Artificial Intelligence in Education

## Executive Summary
A short overview of the main benefits and risks...

## Key Findings
### Primary Benefits
- **Personalized Learning:** Adaptive tools tailor lessons to each student [1][2]
- **Administrative Efficiency:** Automation reduces teacher workload [1][3]
### Critical Risks
- **Data Privacy:** AI systems need access to sensitive student data [4]

## Limitations
What the sources do not cover...

## Sources
- [1] Source title — https://example.com/article-1
- [2] Source title — https://example.com/article-2
```

---

## Configuration

| Setting | Where | What it does |
|---|---|---|
| `GROQ_API_KEY` | secrets | Your Groq key (required) |
| `TAVILY_API_KEY` | secrets | Your Tavily key (required) |
| `GROQ_MODEL` | secrets *(optional)* | Model to try first, for example `openai/gpt-oss-120b` |
| `max_results` | `researcher()` in `graph.py` | Results fetched per query |
| `iteration_count < 3` | `choose_next_step()` in `graph.py` | Maximum research loops |
| `max_tokens` | `ask_llm()` in `graph.py` | Maximum length of each model reply |

Groq retires models from time to time. The current list of available and retired models is at https://console.groq.com/docs/deprecations.

---

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| `model_decommissioned` or *model not found* | Groq retired the model your code uses | Change the model name in `graph.py` to a current one from the deprecations page, or set `GROQ_MODEL` in secrets |
| `KeyError: 'GROQ_API_KEY'` or similar | Secrets are missing | Add both keys to `.streamlit/secrets.toml` (local) or **Settings → Secrets** (cloud) |
| `RateLimitError` / "too many requests" | Free-tier limits | Wait a minute and retry. The app already retries automatically; use Quick mode to use fewer tokens |
| Report is cut off mid-sentence | `max_tokens` is too low for the writer | Increase `max_tokens` in `graph.py` |
| Empty or very short report | Reasoning models can spend the token limit on thinking | Raise `max_tokens`, or use a non-reasoning model |
| `ModuleNotFoundError` | Packages not installed | Run `pip install -r requirements.txt` |
| App worked before and now fails | A model, package or API changed | Check the model list first, then update packages with `pip install -U -r requirements.txt` |
| Tavily returns no results | Invalid key or monthly quota used | Check your key and usage on the Tavily dashboard |

---

## Limitations

- **Quality depends on the web results.** Short search snippets are used, not full articles, so detail is limited.
- **AI can still make mistakes.** The Writer is told to use only the sources, but you should verify important claims.
- **The Critic is itself an AI**, so it can approve weak sources or ask for more research unnecessarily.
- **Free-tier limits** from Groq and Tavily can slow or block heavy use.
- **English-focused.** Other languages are not tested.

---

## Future improvements

- Read the full text of each web page, not only the snippet
- Add a source-credibility score (news, academic, blog)
- Export reports to PDF and Word
- Let users choose the model from the interface
- Keep a history of past reports
- Add automated tests

---

## Disclaimer

This tool is for **educational research only**. It is **not financial, legal or medical advice**, and nothing it produces is a recommendation to buy, sell or invest. AI-generated content can contain errors, so always check the cited sources.

---

## Author

GitHub: [@uppalamanisai43](https://github.com/uppalamanisai43)
