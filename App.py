"""AI Research Assistant Agent
A single ReAct agent (Thought -> Action -> Observation) that searches the web, reads pages,
takes notes, and writes a structured report with cited sources. Interface: Gradio.
Deployment version for Hugging Face Spaces (Colab notebook has the same logic).
"""

import os, re, json, time
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from google import genai
from google.genai import types
import gradio as gr

# ---- Gemini setup: the key comes from the Space secret GEMINI_API_KEY (never written in code) ----
API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing. Add it in Space Settings -> Variables and secrets.")
client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"   # change if this model name is retired



# ---------------- Tools ----------------
def web_search(query, max_results=5):
    """Returns (list_of_results, text_for_the_agent)."""
    try:
        raw = DDGS().text(query, max_results=max_results)
    except Exception as e:
        return [], f"Search failed ({e}). Wait a moment or try a different query."
    results = [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")}
               for r in raw if r.get("href", "").startswith("http")]   # skip relative redirect links
    if not results:
        return [], "No results. Try a different query."
    text = "\n".join(f"- {r['title']}\n  URL: {r['url']}\n  Snippet: {r['snippet']}" for r in results)
    return results, text


def read_page(url, max_chars=4000):
    """Downloads a web page and returns its clean text (shortened)."""
    headers = {"User-Agent": "Mozilla/5.0 (student research assistant project)"}
    try:
        r = requests.get(url, headers=headers, timeout=15)
        r.raise_for_status()
    except Exception as e:
        return f"ERROR: could not read page ({e})"
    if "html" not in r.headers.get("Content-Type", ""):
        return "ERROR: page is not HTML (maybe a PDF). Choose another result."
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())
    return text[:max_chars] if text else "ERROR: page had no readable text."


# ---------------- Prompts ----------------
AGENT_SYSTEM_PROMPT = """You are ResearchBot, a careful research assistant who answers questions by investigating the web.

You work in a ReAct loop. At every step you THINK about what you know and what is still missing,
choose exactly ONE ACTION, and then receive an OBSERVATION with the result.

## Tools
1. search    - input: a short web search query (3-8 words). Returns titles, URLs and snippets.
2. read_page - input: ONE exact URL copied from earlier search results. Returns notes from that page.
3. finish    - input: one sentence saying why you have enough information. A report is then written from your notes.

## Rules
- Reply with ONLY one JSON object and nothing else:
  {"thought": "...", "action": "search" or "read_page" or "finish", "action_input": "..."}
- Always start with search.
- Read at least 2 pages from different, reliable sources before you finish
  (prefer universities, government sites, journals, known organizations, official documentation).
- Only read URLs that appeared in an observation. Never invent or edit URLs.
- If a page fails or is not relevant, pick a different result. Do not retry the same URL.
- Never repeat a search query. If results are poor, rephrase it.
- If the question has several parts, make sure your sources cover every part.
- Keep each thought short (1-3 sentences).

## Example of correct replies
Question: What are the health effects of microplastics?
{"thought": "I need an overview from reliable sources first.", "action": "search", "action_input": "microplastics human health effects review"}
{"thought": "The WHO result looks authoritative, I will read it.", "action": "read_page", "action_input": "<a URL copied from the search results>"}
{"thought": "I have notes from 3 reliable sources covering exposure and effects.", "action": "finish", "action_input": "Enough evidence collected."}
"""

NOTES_PROMPT = """You are taking research notes.

Research question: {question}

Page text (between the lines):
-----
{text}
-----

Write 3-6 short bullet points with the facts from this page that help answer the question.
Keep numbers, names and dates exactly as written. Do not add anything that is not in the page.
If the page does not help answer the question, reply with exactly: NOT RELEVANT"""

REPORT_PROMPT = """You are an expert research report writer.
Write a clear report in Markdown that answers the question, using ONLY the numbered notes below.

Question: {question}

Notes:
{notes}

Use exactly this structure:
# <a clear title>
## Summary
3-4 sentences that directly answer the question.
## Key Findings
4-6 bullet points. End each bullet with its source number(s), like [1] or [2][3].
## Details
2-3 short paragraphs that explain the findings, with citations like [1].
## Limitations
What the sources did not cover, or where they disagree.

Rules:
- Every factual claim needs a citation number from the notes.
- Do not use facts that are not in the notes. If the notes are not enough, say so.
- Do NOT write a Sources section (it is added automatically).
- Write simply, for a university student."""


# ---------------- Agent ----------------
def call_llm(prompt, system=None, json_mode=False, temperature=0.2, retries=3):
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        response_mime_type="application/json" if json_mode else "text/plain",
    )
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(model=MODEL, contents=prompt, config=config)
            return resp.text or ""
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"Gemini error ({e}), retrying...")
            time.sleep(10 * (attempt + 1))   # helps with free-tier rate limits


def parse_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return None


def write_report(question, sources):
    if not sources:
        return ("## No report\nThe agent could not collect usable sources. "
                "Try rephrasing the question or increasing the max steps.")
    notes = "\n\n".join(f"[{i}] {s['title']}\n{s['notes']}" for i, s in enumerate(sources, 1))
    body = call_llm(REPORT_PROMPT.format(question=question, notes=notes), temperature=0.3)
    refs = "\n".join(f"{i}. [{s['title']}]({s['url']})" for i, s in enumerate(sources, 1))
    return body.strip() + "\n\n## Sources\n" + refs


def agent_events(question, max_steps=8):
    """Yields ("log", text) for every step, then ("report", markdown)."""
    history, sources = [], []
    seen_urls = {}                     # url -> title (from search results)
    used_queries, read_urls = set(), set()

    for step in range(1, max_steps + 1):
        steps_text = "\n\n".join(history) if history else "(none yet)"
        prompt = (f"Question: {question}\n\nSteps so far:\n{steps_text}\n\n"
                  f"You have {max_steps - step + 1} step(s) left. Reply with your next step as JSON only.")
        if step == max_steps:
            prompt += " This is your LAST step, so the action must be finish."

        decision = parse_json(call_llm(prompt, system=AGENT_SYSTEM_PROMPT, json_mode=True))
        if not decision or "action" not in decision:
            history.append(f"Step {step}: your reply was not valid JSON. Use the required format.")
            yield "log", f"**Step {step}** ⚠️ invalid reply, retrying"
            continue

        thought = decision.get("thought", "")
        action = str(decision.get("action", "")).strip().lower()
        arg = str(decision.get("action_input", "")).strip()
        yield "log", f"**Step {step}**\n\n🤔 *{thought}*\n\n➡️ `{action}`: {arg}"

        if action == "finish":
            if len(sources) < 2 and step < max_steps:
                obs = "You have fewer than 2 useful sources. Read another page before you finish."
            else:
                break

        elif action == "search":
            if arg.lower() in used_queries:
                obs = "You already used this query. Rephrase it or read a page."
            else:
                used_queries.add(arg.lower())
                results, obs = web_search(arg)
                for r in results:
                    seen_urls[r["url"]] = r["title"]

        elif action == "read_page":
            if arg in read_urls:
                obs = "You already read this page. Choose another."
            elif arg not in seen_urls:
                obs = "This URL was not in the search results. Copy a URL exactly from the results."
            else:
                read_urls.add(arg)
                page = read_page(arg)
                if page.startswith("ERROR"):
                    obs = page
                else:
                    notes = call_llm(NOTES_PROMPT.format(question=question, text=page))
                    if notes.strip().upper().startswith("NOT RELEVANT"):
                        obs = "This page was not relevant. Choose another source."
                    else:
                        sources.append({"title": seen_urls[arg], "url": arg, "notes": notes.strip()})
                        obs = f"Saved as source [{len(sources)}]. Notes:\n{notes.strip()}"
        else:
            obs = f"Unknown action '{action}'. Use search, read_page or finish."

        history.append(f"Step {step}\nThought: {thought}\nAction: {action}({arg})\nObservation: {obs}")
        yield "log", f"👀 {obs[:400]}{'...' if len(obs) > 400 else ''}"

    yield "log", f"📝 Writing the report from {len(sources)} source(s)..."
    yield "report", write_report(question, sources)


# ---------------- Interface ----------------
def research_ui(question, max_steps):
    """Bridge between the interface and the agent. 'yield' lets the screen update at every step."""
    if not question or not question.strip():
        yield "⚠️ Please type a research question.", ""
        return
    status = "⏳ Researching... open **Agent steps** below to watch it think."
    trace = ""
    yield status, trace
    try:
        for kind, text in agent_events(question.strip(), int(max_steps)):
            if kind == "log":
                trace += text + "\n\n---\n\n"
                yield status, trace
            else:
                yield text, trace
    except Exception as e:
        yield f"❌ **Something went wrong:** {e}\n\nWait a minute and try again.", trace


with gr.Blocks(title="AI Research Assistant") as demo:
    gr.Markdown("# 🔎 AI Research Assistant Agent\n"
                "Ask a question. The agent searches the web, reads pages, and writes a report with sources.")

    with gr.Row():
        question_box = gr.Textbox(label="Your research question", lines=2, scale=4,
                                  placeholder="e.g. How do natural dyes work as pH indicators?")
        steps_slider = gr.Slider(3, 12, value=8, step=1, label="Max agent steps", scale=1)

    run_button = gr.Button("🚀 Start research", variant="primary")

    gr.Examples(
        examples=["How do natural dyes work as pH indicators?",
                  "What is retrieval-augmented generation and why does it reduce hallucinations?",
                  "What are the latest methods to remove dyes from industrial wastewater?"],
        inputs=question_box,
    )

    report_box = gr.Markdown("Your report will appear here.")

    with gr.Accordion("🧠 Agent steps (Thought → Action → Observation)", open=False):
        trace_box = gr.Markdown()

    run_button.click(research_ui, inputs=[question_box, steps_slider], outputs=[report_box, trace_box])
    question_box.submit(research_ui, inputs=[question_box, steps_slider], outputs=[report_box, trace_box])

demo.queue().launch()
