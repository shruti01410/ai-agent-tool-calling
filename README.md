# AI Agent with Tool Calling

A chatbot that decides for itself when it needs a tool. It can **do math**, **check live weather** and **search Wikipedia**, and it can chain tools together, for example getting the weather and then converting it to Fahrenheit. For simple questions it just answers directly.

**Live app:** https://ai-agent-tool-calling-xax9pz9munbfvslqcqrzay.streamlit.app/

![The agent fetching Bengaluru's weather and converting it to Fahrenheit using two tools](docs/screenshot.png)

## How it works

```mermaid
flowchart LR
    A[User message] --> B[Groq LLM + tool list]
    B -->|answers directly| E[Reply]
    B -->|asks for a tool| C[Run the tool]
    C -->|result goes back| B
```

1. Your message is added to the chat history, so follow-ups like *"What about Chennai?"* work.
2. The history and the three tool descriptions are sent to the LLM.
3. The LLM either **answers directly** or **asks for a tool**, with arguments as JSON.
4. The app runs the tool and returns the result to the LLM, which can then call another tool or write the final answer.
5. This repeats at most **5 times** per message, so it can never loop forever.

Every reply that used tools has a **Tool Inspector** showing which tools ran, with what inputs, and what they returned.

## Tools

All three are free and need no extra API keys.

| Tool | What it does | Input |
|---|---|---|
| `calculate` | Solves math safely: `+ - * / **`, `sqrt`, `abs`, `round`, `sin`, `cos`, `log` | `expression` (string, required), e.g. `"(23.1 * 9/5) + 32"` |
| `get_weather` | Live weather for any city (Open-Meteo geocoding, then forecast) | `city` (string, required), e.g. `"Bengaluru"` |
| `search_wikipedia` | Short factual summary from Wikipedia | `query` (string, required), e.g. `"Sundar Pichai"` |

<details>
<summary>Exact JSON schema sent to the model (calculate shown; the others follow the same shape)</summary>

```json
{
  "type": "function",
  "function": {
    "name": "calculate",
    "description": "Safely evaluate a mathematical expression. Use ONLY when user asks to calculate, compute, convert numbers, or solve math.",
    "parameters": {
      "type": "object",
      "properties": {
        "expression": { "type": "string", "description": "e.g. '0.18 * 4250', 'sqrt(144)', '2 ** 10'" }
      },
      "required": ["expression"]
    }
  }
}
```
`get_weather` takes `{"city": string}` and `search_wikipedia` takes `{"query": string}`, both required. All schemas are in `TOOL_SCHEMAS` in `agent.py`.
</details>

### Why the calculator doesn't use `eval()`

`eval()` runs any Python code, so a prompt like `__import__('os').system(...)` could take over the server. Instead, the calculator parses the expression into a syntax tree and allows only numbers, math operators and a short list of functions. Anything else is rejected. Exponents over 1,000 are also blocked, so `2**999999999` can't freeze the app.

## Try these prompts

| Prompt | What happens |
|---|---|
| `Hi, how are you?` | Answers directly, no tools |
| `What is machine learning?` | Answers directly, no tools |
| `Weather in Bengaluru?` | `get_weather` |
| `What about Chennai?` | `get_weather`; remembers you were asking about weather |
| `Who is Sundar Pichai?` | `search_wikipedia` |
| `Weather in Delhi, and convert it to Fahrenheit` | `get_weather` → `calculate` |
| `Weather in Xyzqwerty` | Politely says the city wasn't found |
| `Calculate 10/0` | Politely explains division by zero |

These prompts are also one-click buttons in the app's sidebar.

## Run it locally

You need Python 3.10+ and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/shruti01410/ai-agent-tool-calling.git
cd ai-agent-tool-calling

python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env
# open .env and paste your GROQ_API_KEY

streamlit run app.py
```

**Deploying on Streamlit Cloud:** main file `app.py`, with `GROQ_API_KEY = "gsk_..."` under **Secrets**. The server key stays on the server. The sidebar key box is optional and starts empty.

## Model

The default is **`openai/gpt-oss-120b`** on Groq. It reliably returns well-formed tool calls and knows when *not* to call a tool. The sidebar has a model picker that lists the recommended tool-calling models available to your key (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `llama-3.3-70b-versatile`). If Groq hits a rate limit or a network call fails, you see a friendly message instead of a crash.

## Project structure

```
app.py               Streamlit chat UI, sidebar, Tool Inspector
agent.py             Reasoning loop (LLM ↔ tools, max 5 rounds) and tool schemas
tools/calculator.py  Safe AST calculator
tools/weather.py     Open-Meteo weather
tools/search.py      Wikipedia search
.env.example         Template for your API key
```

## Tech stack

Python · Streamlit · Groq API (OpenAI-compatible tool calling) · Open-Meteo API · Wikipedia API · Python `ast`
