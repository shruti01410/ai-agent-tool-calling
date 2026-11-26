# Task 2: AI Agent with Tool Calling

A modular chatbot that dynamically decides whether to answer directly or invoke tools (Safe Calculator, Open-Meteo Weather, Wikipedia Search), sequences multi-step tool calls, and synthesizes clear, polite responses.

Built with **Python**, **Streamlit**, and **Groq API** (OpenAI-compatible tool calling format).

---

## 🤖 Model Choice, Rationale & Free-Tier Limits

This project uses **`openai/gpt-oss-120b`** (with dynamic fallbacks to `llama-3.3-70b-versatile` and `qwen/qwen3.8-27b`) hosted on Groq.

- **Why this model?**
  1. **Reliable Tool Calling:** Emits well-formed JSON tool calls matching the parameter schemas instead of attempting to generate raw text responses.
  2. **Smart Routing:** Accurately recognizes conversational greetings ("Hi") and general conceptual queries ("What is machine learning?") to answer directly without unnecessary tool calls.
  3. **Multi-Step Sequencing:** Successfully handles sequential workflows (e.g., calling weather first, then calculating a Fahrenheit conversion).
  4. **Context Retention:** Maintains multi-turn conversational memory so follow-up queries like *"What about Chennai?"* retain the weather context.
- **Free-Tier Limits & Graceful Handling:**
  - Groq provides generous free-tier rate limits (up to 250,000 tokens/minute and 1,000 requests/minute depending on tier).
  - If a rate limit is reached or the network fails, the agent catches the exception and returns a friendly error message rather than crashing.

---

## 🏗️ Architecture & Decision Logic

The agent operates an autonomous **ReAct tool-orchestration loop** (bounded by a 5-iteration limit):

```mermaid
flowchart TD
    A([User Message]) --> B[Streamlit Chat UI]
    B --> C[Append to Multi-turn Memory\nst.session_state]
    C --> D[Groq LLM with Tool Schemas\nopenai/gpt-oss-120b]
    D --> E{Tool Call Requested?}
    
    E -- No: Direct Answer --> F[Format & Synthesize Response]
    E -- Yes: Tool Routing --> G[Validate & Parse Arguments]
    
    G --> H{Tool Selector}
    H -->|calculate| I[Safe AST Math Parser]
    H -->|get_weather| J[Open-Meteo Geocoding & Forecast API]
    H -->|search_wikipedia| K[Wikipedia Search & Summary API]
    
    I --> L[Format Tool Result as JSON]
    J --> L
    K --> L
    
    L --> M[Append Result to Conversation Context]
    M --> D
    
    F --> N[Display in Chat UI & Show Tool Inspector]
    N --> O([Awaiting Next Turn])
```

---

## 🛠️ Tool Registry & Parameter Schemas

All 3 tools are completely free to query and require no external API keys.

| Tool Name | Purpose | Parameters | Schema Type | Example Argument |
|---|---|---|---|---|
| `calculate` | Evaluates arithmetic and math expressions safely via AST. | `expression: string` | String (Required) | `{"expression": "(20.3 * 9/5) + 32"}` |
| `get_weather` | Fetches live weather and temperatures worldwide via Open-Meteo. | `city: string` | String (Required) | `{"city": "Bengaluru"}` |
| `search_wikipedia` | Searches Wikipedia for factual encyclopedic summaries. | `query: string` | String (Required) | `{"query": "Sundar Pichai"}` |

### Formal JSON Schemas (passed to Groq API)
```json
[
  {
    "type": "function",
    "function": {
      "name": "calculate",
      "description": "Safely evaluate a mathematical expression. Use ONLY when user asks to calculate, compute, convert numbers, or solve math. Do NOT use for general text queries.",
      "parameters": {
        "type": "object",
        "properties": {
          "expression": {
            "type": "string",
            "description": "The mathematical expression to evaluate, e.g. '0.18 * 4250', '(100 + 20) / 4', 'sqrt(144)', or '2 ** 10'."
          }
        },
        "required": ["expression"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Get real-time live weather and temperature forecast for any city worldwide. Use when user asks about weather, temperature, humidity, or conditions in a location, including conversational follow-ups about another city (e.g., 'What about Mumbai?', 'How about Tokyo?').",
      "parameters": {
        "type": "object",
        "properties": {
          "city": {
            "type": "string",
            "description": "City name, e.g. 'Bengaluru', 'Delhi', 'London', 'Tokyo'."
          }
        },
        "required": ["city"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "search_wikipedia",
      "description": "Search Wikipedia for concise encyclopedic summaries about people, history, places, technologies, or notable concepts. Use when looking up specific factual entities.",
      "parameters": {
        "type": "object",
        "properties": {
          "query": {
            "type": "string",
            "description": "Topic, person, concept or entity to search on Wikipedia, e.g. 'Sundar Pichai'."
          }
        },
        "required": ["query"]
      }
    }
  }
]
```

---

## 🛡️ Security: Why AST Parsing Instead of `eval()`?

### The Vulnerability of `eval()`
Using `eval(expr)` is a critical Remote Code Execution (RCE) hazard. An adversarial prompt or injection could execute arbitrary system commands:
```python
# DANGEROUS: Allows arbitrary code execution
eval("__import__('os').system('rm -rf /')")
```

### The AST Implementation (`tools/calculator.py`)
Our calculator parses expressions into an Abstract Syntax Tree using Python's built-in `ast` module:
1. **Node Whitelisting:** Only `ast.BinOp`, `ast.UnaryOp`, `ast.Constant`, and whitelisted functions (`sqrt`, `abs`, `round`, `sin`, `cos`, `log`) are evaluated.
2. **Deny-By-Default:** Function calls, imports, attribute lookups (`__class__`, `__subclasses__`), and variable assignments raise a descriptive error without executing.
3. **DoS Protection:** Exponents greater than 1,000 are rejected immediately to prevent CPU/memory exhaustion attacks (e.g. `2 ** 999999999`).

---

## 🧪 Evaluation Test Prompts

| # | Prompt | What it proves | Expected Behavior | Tools Used |
|:---:|---|---|---|:---:|
| 1 | `Hi, how are you?` | No forced tools | Normal conversational reply. **No** Tool Inspector expander. | None |
| 2 | `What is machine learning?` | General knowledge goes direct | Direct conceptual explanation with **no** tool call. | None |
| 3 | `Weather in Bengaluru?` | Second tool works | Fetches real-time temperature & conditions from Open-Meteo. | `get_weather` |
| 4 | `What about Chennai?` | **Chat memory** | Understands Chennai refers to weather from context. | `get_weather` |
| 5 | `Who is Sundar Pichai?` | Search tool | Factual encyclopedic summary from Wikipedia. | `search_wikipedia` |
| 6 | `Weather in Delhi, and convert that temperature to Fahrenheit` | **Multiple tools in sequence** | Step 1: `get_weather`, Step 2: `calculate` conversion. | `get_weather` → `calculate` |
| 7 | `Weather in Xyzqwerty` | Error handling | Polite "city not found", no crashes or tracebacks. | `get_weather` (Handled) |
| 8 | `Calculate 10/0` | Bad input | Polite "division by zero is undefined", no traceback. | `calculate` (Handled) |
| 9 | `What's 2**999999999?` | Safe calculator | Rejected safely by AST DoS guard without freezing. | `calculate` (Handled) |

---

## 📂 Modular File Structure

```
task2-agent/
├── app.py              # Streamlit chat interface with Tool Inspector & memory
├── agent.py            # ReAct reasoning loop, Groq tool schemas, & smart routing
├── tools/
│   ├── __init__.py     # Package exports
│   ├── calculator.py   # Safe AST mathematical evaluator (zero eval())
│   ├── weather.py      # Open-Meteo geocoding & live forecast client
│   └── search.py       # Wikipedia search & summary client
├── requirements.txt    # Project dependencies
├── .env.example        # Environment variable template
└── README.md           # Architecture, documentation, and evaluation guide
```

---

## 🚀 Local Run Steps

### 1. Clone & Enter Directory
```bash
git clone <your-repo-url>
cd task2-agent
```

### 2. Set Up Virtual Environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Add your Groq API key (free at [console.groq.com/keys](https://console.groq.com/keys)):
```env
GROQ_API_KEY=gsk_your_key_here
```

### 5. Launch the Streamlit App
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🌐 Deploy to Streamlit Community Cloud

1. Push your repository to GitHub.
2. Sign in to [share.streamlit.io](https://share.streamlit.io).
3. Select your repository, branch (`main`), and main file path (`app.py`).
4. In **Advanced Settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
5. Click **Deploy**. Test the live link in an incognito window.
