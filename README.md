# 🔎 AI Research Assistant Agent

A single AI agent that answers any research question by **searching the web, reading pages, taking notes, and writing a structured report with numbered, cited sources**. It follows the **ReAct pattern** (Thought → Action → Observation) and has a Gradio web interface.

Portfolio project for my Generative AI course (Project Idea #4: *AI Research Assistant Agent*).

🌐 **Live demo:** [PASTE-YOUR-HUGGING-FACE-SPACE-LINK-HERE](PASTE-YOUR-HUGGING-FACE-SPACE-LINK-HERE)
📓 **Colab notebook:** [PASTE-YOUR-COLAB-LINK-HERE](PASTE-YOUR-COLAB-LINK-HERE)

## ✨ Features

- **ReAct agent loop** with three tools: `search`, `read_page`, `finish`
- **Free tools only**: `ddgs` for web search, `requests` + BeautifulSoup for reading pages, Gemini free tier for the LLM
- **Page notes**: every page the agent reads is summarised into short notes, and pages that don't help are rejected as *NOT RELEVANT*
- **Structured report**: Summary, Key Findings, Details, Limitations and a Sources list with titles and URLs
- **Grounded citations**: the report may only use the collected notes and cites them as [1], [2]…; the Sources list is built in Python from the pages actually read, so links cannot be invented
- **Safety and error handling**: max-steps limit (adjustable slider), no repeated searches or page reads, only URLs from search results are accepted, invalid JSON replies are retried, broken pages and rate limits are handled
- **Gradio interface** with live progress and a collapsible "Agent steps" panel that shows the agent's reasoning

## 🧠 How it works

```
Question
   │
   ▼
┌─────────────── ReAct loop (max steps limit) ───────────────┐
│  Thought → Action: search | read_page | finish             │
│     ▲                         │                            │
│     └────── Observation ◀─────┘                            │
│   (read_page → Gemini writes notes → saved as source [n])  │
└────────────────────────────────────────────────────────────┘
   │
   ▼
Report writer (Gemini, uses only the notes) + Sources list (Python)
   │
   ▼
Gradio interface (report + reasoning steps)
```

### Prompt engineering techniques used

Role prompting · tool descriptions · JSON-structured output (Gemini JSON mode) · explicit rules and constraints · few-shot example · grounding with citations · fixed report template · low temperature

## 🛠️ Tech stack

| Part | Tool |
|---|---|
| LLM | Google Gemini via `google-genai` |
| Web search | `ddgs` (DuckDuckGo, free) |
| Page reading | `requests`, `beautifulsoup4` |
| Interface | `gradio` |
| Environment | Google Colab, Hugging Face Spaces |

## ▶️ Run it in Google Colab

1. Open the notebook in Google Colab.
2. Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
3. In Colab, open the 🔑 **Secrets** panel, add your key, and turn on **Notebook access**.
4. Run the cells from top to bottom. The last cell prints a temporary `gradio.live` link.

## 🚀 Deploy on Hugging Face Spaces

1. Create a new Space with the **Gradio** SDK.
2. Upload `app.py` and `requirements.txt`.
3. In *Settings → Variables and secrets*, add a secret named `GEMINI_API_KEY`.
4. The Space builds and gives you a permanent link.

## 📁 Project structure

```
├── AI_Research_Assistant_Agent.ipynb   # full notebook, cell by cell, with explanations
├── app.py                              # same agent as a single file, for deployment
├── requirements.txt                    # libraries for deployment
└── README.md
```

## ⚠️ Limitations

- Free-tier Gemini and search rate limits can slow or interrupt long runs
- Some websites block automated reading, and the agent skips them
- Only the first part of each page is read, to keep prompts short
- The agent uses web pages, not full academic databases, so important claims should be checked against the original sources

## 🔮 Future work

- Use embeddings to pick the most relevant chunks of each page (RAG)
- Add an academic paper search tool (arXiv / Semantic Scholar)
- Add a "Download report" button

## 👩‍🔬 Author

**Faraih Un Nisa** · BSc Chemistry, NED University
[LinkedIn](https://www.linkedin.com/in/faraih-un-nisa-2b82523a0)
