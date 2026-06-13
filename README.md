---
title: ResearchPilot
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.35.0
app_file: app.py
pinned: false
license: mit
---

# 🔬 ResearchPilot — Autonomous AI Research Agent

> An agentic AI system that decomposes research questions into sub-tasks,
> searches the web in parallel, builds structured reports, and evaluates
> its own output quality — powered by Claude API, LangGraph, MCP, and ChromaDB.

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red.svg)

---

## ✨ Features

- 🧠 **Question decomposition** — breaks complex questions into 3-5 focused sub-questions via Claude
- ⚡ **Parallel research** — all sub-questions researched concurrently via `asyncio.gather`
- 🗄️ **Long-term memory** — ChromaDB RAG stores past research, avoids redundant web searches
- 🔌 **Custom MCP server** — exposes research memory as a Model Context Protocol tool server
- ⚖️ **LLM-as-judge evaluation** — automatically scores report quality across 4 dimensions
- 📄 **Structured reports** — Pydantic-validated output saved as both Markdown and JSON
- 🖥️ **Streamlit UI** — clean interface with live progress, radar chart, and download button

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U([👤 User]) -->|Research Question| A[Streamlit UI]
    A --> B[Question Planner\nClaude API]
    B -->|3-5 Sub-questions| C[Parallel Researcher\nasyncio.gather]

    C --> D1[Sub-Agent 1]
    C --> D2[Sub-Agent 2]
    C --> D3[Sub-Agent N]

    D1 & D2 & D3 --> E{Memory\nCheck}
    E -->|Cache Hit| F[(ChromaDB\nVector Store)]
    E -->|Cache Miss| G[Web Search\nTavily API]

    G -->|Results| H[Summarizer\nClaude Haiku]
    H --> F
    F --> I[Report Builder\nPydantic Schema]
    I --> J[LLM Judge\nEvaluator]
    J -->|Score + Feedback| A
    I -->|Markdown Report| A

    K[MCP Server\nresearch-memory] <-->|stdio| D1 & D2 & D3
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| LLM | Claude claude-sonnet-4-6 (Anthropic) |
| Agent framework | LangGraph |
| Tool protocol | MCP (Model Context Protocol) |
| Vector store | ChromaDB + sentence-transformers |
| Web search | Tavily API |
| Evaluation | LLM-as-judge (Claude) |
| UI | Streamlit |
| Report schema | Pydantic v2 |

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/research-pilot
cd research-pilot

# 2. Install
pip install -r requirements.txt

# 3. Configure
cp .env.example .env
# Edit .env and add your API keys

# 4. Run
streamlit run app.py
```

### API Keys needed

| Key | Where to get |
|---|---|
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) |
| `TAVILY_API_KEY` | [tavily.com](https://tavily.com) |

---

## 📁 Project Structure

```
research-pilot/
├── agent/
│   ├── core.py          # LangGraph StateGraph — agent loop
│   ├── planner.py       # Decomposes question into sub-questions
│   ├── parallel.py      # Runs sub-agents concurrently (asyncio)
│   ├── reporter.py      # Pydantic report schema + builder
│   ├── state.py         # ResearchState TypedDict
│   └── tools.py         # web_search, fetch_page, memory tools
├── evaluation/
│   ├── scorer.py        # LLM-as-judge quality evaluator
│   └── metrics.py       # EvalResult dataclass
├── memory/
│   ├── store.py         # ChromaDB operations
│   └── embedder.py      # sentence-transformers singleton
├── mcp/
│   ├── server.py        # Custom FastMCP server
│   └── client.py        # MCP client (langchain_mcp_adapters)
├── tests/               # pytest test suite (20+ tests)
├── outputs/reports/     # Saved .md and .json reports
├── app.py               # Streamlit UI entry point
├── main.py              # CLI entry point
├── .mcp.json            # MCP server config for Claude Code
└── CLAUDE.md            # Project context for Claude Code sessions
```

---

## 🔌 MCP Server

ResearchPilot ships with a custom MCP server that exposes research memory as tools:

```bash
# Run the server directly
python mcp/server.py
```

**Exposed tools:**

| Tool | Description |
|---|---|
| `search_memory(query)` | Search past research sessions by semantic similarity |
| `save_to_memory(question, summary, url)` | Persist a finding to ChromaDB |
| `memory_stats()` | Get document count and collection info |

**Connect from Claude Code** — the `.mcp.json` at project root wires it up automatically:

```json
{
  "mcpServers": {
    "research-memory": {
      "command": "python",
      "args": ["mcp/server.py"],
      "cwd": "."
    }
  }
}
```

---

## 📊 Example Output

After running a query on *"What are the latest breakthroughs in diffusion language models?"*:

```
Research Plan — 4 sub-questions:
  1. What is a diffusion language model and how does it differ from autoregressive models?
  2. What are the most recent diffusion LLM papers published in 2025-2026?
  3. What benchmarks do diffusion LLMs achieve vs GPT/Claude?
  4. What are the main limitations and open problems in diffusion LLMs?

[Researching in parallel...]  ████████████ 4/4

Evaluation Scorecard:
  Relevance       4/5
  Completeness    4/5
  Source Quality  3/5
  Clarity         5/5
  OVERALL         4.0  ✅ PASSED
```

---

## 🗺️ Roadmap

- [ ] Arxiv MCP server integration (search academic papers directly)
- [ ] PDF upload and ingestion into ChromaDB
- [ ] Multi-agent debate mode (two agents argue opposing views)
- [ ] LangSmith tracing dashboard
- [ ] Export to Word / PDF

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.
