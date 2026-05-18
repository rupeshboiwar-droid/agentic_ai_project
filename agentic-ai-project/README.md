# 🤖 Agentic AI — Data Science Agent

A production-grade **agentic AI** project in Python. Claude (via Anthropic API)
autonomously decides which tools to call, executes them, interprets results,
and loops until it has a complete answer — no explicit orchestration code needed.

---

## 📐 Architecture

```
User Task  ──►  Claude (claude-sonnet-4)
                     │
          ┌──────────▼──────────┐
          │   Agentic Loop      │  ◄── src/agent.py
          │  (tool_use / text)  │
          └──────────┬──────────┘
                     │ calls
        ┌────────────┴────────────────────┐
        │            Tools                │  ◄── src/tools.py
        │  load_dataset  describe         │
        │  visualize     train_model      │
        │  predict                        │
        └─────────────────────────────────┘
                     │ uses
        ┌────────────▼────────────────────┐
        │       sklearn datasets          │  ◄── online (auto-download)
        │  iris | wine | breast_cancer    │
        │  digits                         │
        └─────────────────────────────────┘
```

---

## ⚙️ Setup

### 1. Clone & enter the project

```bash
git clone <your-repo-url>
cd agentic-ai-project
```

### 2. Create a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your API key

```bash
cp .env.example .env
# Edit .env and paste your Anthropic API key
```

Get a free key at https://console.anthropic.com

---

## 🚀 Run

### Interactive menu

```bash
python main.py
```

### Pick a numbered example

```bash
python main.py --example 4
```

### Custom task

```bash
python main.py --task "Load the wine dataset, describe it, and train a random forest."
```

---

## 🛠️ VS Code

1. Open the folder: `File → Open Folder`
2. Select your Python interpreter: `Ctrl+Shift+P → Python: Select Interpreter → venv`
3. Run / Debug: press **F5** (uses `.vscode/launch.json`)
4. Run tests: `Ctrl+Shift+P → Python: Run All Tests`

---

## 🧪 Tests

```bash
pytest tests/ -v
```

All 14 tests cover every tool in isolation without requiring an API key.

---

## 📊 Example Tasks

| # | Task |
|---|------|
| 1 | Load iris → statistical summary |
| 2 | Load iris → correlation heatmap (`data/plot.png`) |
| 3 | Load wine → random forest → top 3 features |
| 4 | Full pipeline: load → describe → pairplot → train → predict a flower |
| 5 | Compare random forest vs logistic regression on breast_cancer |

---

## 🗂️ Project Structure

```
agentic-ai-project/
├── src/
│   ├── __init__.py
│   ├── agent.py        # Agentic loop (Claude + tool-use)
│   └── tools.py        # 5 tools + JSON schemas for Claude
├── tests/
│   ├── __init__.py
│   └── test_agent.py   # 14 unit tests (no API key needed)
├── data/               # plot.png saved here after visualize
├── .vscode/
│   ├── launch.json     # F5 run configs
│   └── settings.json   # Python + formatter settings
├── main.py             # Entry point + task menu
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 📦 Key Libraries

| Library | Purpose |
|---------|---------|
| `anthropic` | Claude API + tool-use |
| `scikit-learn` | Datasets, classifiers, metrics |
| `pandas` / `numpy` | Data wrangling |
| `matplotlib` / `seaborn` | Visualisation |
| `rich` | Beautiful terminal output |
| `python-dotenv` | `.env` key management |
| `pytest` | Unit testing |

---

## 🔑 Environment Variables

| Variable | Description |
|----------|-------------|
| `ANTHROPIC_API_KEY` | Your Anthropic API key (required) |

---

## 💡 Extending the Agent

Add a new tool in three steps:

1. **Write the function** in `src/tools.py`
2. **Add it to `TOOL_REGISTRY`** (name → function)
3. **Add its JSON schema** to `TOOL_SCHEMAS`

Claude will automatically discover and use it.
