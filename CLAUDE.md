# ResearchPilot — Project Context for Claude Code

## What This Project Does
ResearchPilot is an autonomous research agent. Given a natural-language question, it:
1. Searches the web for relevant sources
2. Reads and summarizes page content
3. Loops until it has enough information (max 5 iterations)
4. Produces a structured Markdown report

## Stack
- **Python 3.11+**
- **Anthropic Claude API** — the reasoning brain (`claude-sonnet-4-6`)
- **LangGraph** — orchestrates the agent loop as a `StateGraph`
- **Tavily** — web search API
- **Rich** — terminal output and Markdown rendering
- **python-dotenv** — loads secrets from `.env`

## Project Layout
```
research-pilot/
├── agent/
│   ├── core.py       # LangGraph StateGraph — nodes and edges
│   ├── tools.py      # Tool implementations: web_search, fetch_page, summarize_text
│   └── state.py      # ResearchState TypedDict
├── utils/
│   └── logger.py     # Rich-based logger
├── tests/
│   └── test_agent.py
├── outputs/          # Saved report .md files
├── main.py           # CLI entry point
├── requirements.txt
└── .env              # Never commit this
```

## Architecture Rules
- `agent/state.py` — all shared state lives here as a `TypedDict`; never mutate state outside a node
- `agent/tools.py` — every tool returns a plain `str`; no side effects beyond API calls
- `agent/core.py` — the only place that builds or modifies the `StateGraph`
- API keys are always read from environment variables via `os.getenv()`; never hardcoded
- Tool definitions for Anthropic tool-use (name, description, input_schema) live at the bottom of `tools.py` as `TOOLS: list[dict]`

## Agent Loop (LangGraph nodes)
```
START → decide_node → tool_node → decide_node → ... → report_node → END
                    ↘ report_node (if no tool call or iteration >= 4)
```
- `decide_node` — calls Claude with tool_choice="auto"; returns updated messages
- `tool_node` — executes the tool Claude requested; appends tool_result to messages; increments iteration
- `report_node` — final Claude call that writes the Markdown report into `state.final_report`

## Week 4 Additions — Streamlit UI + Deployment

### Entry points
- `app.py` — Streamlit UI (never import `main.py` here)
- `main.py` — CLI entry point

### Streamlit rules
- All heavy resources (`ResearchMemory`, `QuestionPlanner`) wrapped in `@st.cache_resource`
- Agent pipeline runs in `threading.Thread` to avoid blocking Streamlit's event loop
- All UI state lives in `st.session_state`, never global variables
- HF Spaces deployment config is in the YAML frontmatter of `README.md`

### Deployment
- HF Spaces: `git push space main` (set `ANTHROPIC_API_KEY` + `TAVILY_API_KEY` as Space secrets)
- `Makefile` shortcuts: `make run`, `make test`, `make install`, `make deploy`
- `packages.txt` for HF system deps (empty unless chromadb needs native libs)

## Week 3 Additions — Parallel Planning + Evaluation

### New files
- `agent/planner.py` — `QuestionPlanner.decompose()` breaks a question into 3-5 sub-questions via Claude; falls back to `[question]` on bad JSON
- `agent/parallel.py` — `ParallelResearcher` runs sub-agents concurrently with `asyncio.gather` + semaphore(3); wraps blocking `app.invoke` in `run_in_executor`
- `agent/reporter.py` — `ResearchReport` Pydantic model (validated, `extra="ignore"`); `ReportBuilder` builds + saves `.md` and `.json` to `outputs/reports/`
- `evaluation/metrics.py` — `EvalResult` dataclass
- `evaluation/scorer.py` — `ReportScorer` LLM-as-judge; scores relevance/completeness/source_quality/clarity 1-5; `passed = overall >= 3.5`

### Full pipeline in main.py
1. `QuestionPlanner.decompose` → confirm plan with user
2. `ParallelResearcher.research_all_sync` → runs sub-agents concurrently
3. `ReportBuilder.build` → Pydantic-validated structured report
4. `ReportBuilder.save` → saves `.md` + `.json` to `outputs/reports/`
5. `ReportScorer.score` + `print_scorecard` → quality gate

### Reports saved as both formats
- `outputs/reports/{slug}_{timestamp}.md`
- `outputs/reports/{slug}_{timestamp}.json`

## Week 2 Additions — MCP + RAG Memory

### New folders
- `memory/` — ChromaDB vector store logic
  - `embedder.py` — singleton SentenceTransformer (`all-MiniLM-L6-v2`, runs locally, no API cost)
  - `store.py` — `ResearchMemory` class: `save_research`, `retrieve_relevant`, `get_stats`
- `mcp/` — MCP server and client
  - `server.py` — FastMCP server (`research-memory-server`) exposing `search_memory`, `save_to_memory`, `memory_stats`
  - `client.py` — `MCPToolLoader` using `langchain_mcp_adapters`
- `chroma_db/` — auto-created by ChromaDB at runtime (gitignored)

### Agent loop change
```
START → memory_check_node → decide_node → (tool_use?)
                                          ├─ yes → tool_node → decide_node
                                          └─ no  → report_node → END
```
- `memory_check_node` runs first every time — checks ChromaDB before any web call
- `tool_node` auto-saves every web result to ChromaDB after summarizing
- `ResearchState` now has `used_memory: bool` and `memory_context: str`

### MCP config
`.mcp.json` at project root lets Claude Code itself call the memory server:
> "search my research memory for anything about diffusion models"

### Embeddings
- Model: `all-MiniLM-L6-v2` via `sentence-transformers`
- Cosine distance threshold: `< 0.8` for a result to be considered relevant
- No API cost — runs entirely locally

## Key Conventions
- Max iterations: **5** (enforced in `decide_node` and graph edges)
- Tool outputs are appended to `state.messages` as `{"role": "tool", ...}` blocks
- `state.summaries` accumulates per-source summaries for the final report context
- The CLI in `main.py` streams node transitions so the user sees progress in real time
- Reports are saved to `outputs/<slug>.md` where slug is the question lowercased + spaces replaced by `_`
