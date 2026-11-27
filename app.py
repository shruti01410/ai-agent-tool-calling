"""
Streamlit Chat Application for Task 2: AI Agent with Tool Calling.
Provides a clean multi-turn chat UI, session memory, transparent tool inspection,
and easy sample testing.
"""

import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from agent import SYSTEM_PROMPT, TOOL_SCHEMAS, run_agent_turn

# Load environment variables
load_dotenv()

# Streamlit Page Setup
st.set_page_config(
    page_title="Task 2: AI Agent with Tool Calling",
    page_icon="🤖",
    layout="wide",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #6c757d;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .tool-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        background-color: #e9ecef;
        margin-right: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar Configuration
with st.sidebar:
    st.title("⚙️ Agent Settings")

    # The server key (env var / Streamlit secret) is never put into the widget,
    # so it is never sent to the browser. Users may optionally paste their own key.
    api_key_env = os.getenv("GROQ_API_KEY", "")
    user_key = st.text_input(
        "Groq API Key (optional)",
        value="",
        type="password",
        help="Leave empty to use the app's built-in key, or paste your own from https://console.groq.com/keys",
    )
    api_key = user_key.strip() or api_key_env

    # Prioritize models with known tool-calling support
    recommended_models = [
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
    ]
    model_options = list(recommended_models)
    if api_key:
        try:
            temp_client = Groq(api_key=api_key)
            available = [
                m.id for m in temp_client.models.list().data 
                if not m.id.startswith("whisper") 
                and "guard" not in m.id 
                and "orpheus" not in m.id
                and "allam" not in m.id
            ]
            # Put recommended available models first
            sorted_models = [m for m in recommended_models if m in available]
            other_models = [m for m in available if m not in recommended_models]
            if sorted_models or other_models:
                model_options = sorted_models + other_models
        except Exception:
            pass

    model_choice = st.selectbox(
        "LLM Model",
        options=model_options,
        index=0,
        help="Fast, production-grade open-source models hosted on Groq with function calling support.",
    )

    st.markdown("---")
    st.subheader("🛠️ Active Registered Tools")

    for tool in TOOL_SCHEMAS:
        func_info = tool["function"]
        with st.expander(f"📌 `{func_info['name']}`"):
            st.caption(func_info["description"])
            st.code(
                f"Parameters: {list(func_info['parameters']['properties'].keys())}",
                language="python",
            )

    st.markdown("---")
    st.subheader("💡 Evaluation Test Prompts")
    sample_prompts = [
        ("1. 💬 Greeting (No Tool)", "Hi, how are you?"),
        ("2. 📚 General Q (No Tool)", "What is machine learning?"),
        ("3. 🌦️ Weather (Bengaluru)", "Weather in Bengaluru?"),
        ("4. 🧠 Memory (Chennai)", "What about Chennai?"),
        ("5. 🔍 Wikipedia Search", "Who is Sundar Pichai?"),
        ("6. 🔀 Multi-Tool (Weather + Calc)", "Weather in Delhi, and convert that temperature to Fahrenheit"),
        ("7. ⚠️ Missing City", "Weather in Xyzqwerty"),
        ("8. 🚫 Division by Zero", "Calculate 10/0"),
        ("9. 🛡️ Exponent DoS Guard", "What's 2**999999999?"),
    ]

    for label, prompt_text in sample_prompts:
        if st.button(label, use_container_width=True):
            st.session_state["queued_prompt"] = prompt_text

    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.conversation_history = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        st.rerun()

# Main Header
st.markdown('<div class="main-header">🤖 AI Agent with Tool Calling</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Chat agent that can calculate, check live weather, and search Wikipedia.</div>',
    unsafe_allow_html=True,
)

# Initialize Session State Memory
if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

# Display Existing Chat Messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "tools_used" in msg and msg["tools_used"]:
            with st.expander(f"🔧 Tool Inspector ({len(msg['tools_used'])} executed)", expanded=False):
                for idx, t in enumerate(msg["tools_used"], 1):
                    st.markdown(f"**Step {idx}: `{t['tool']}`**")
                    st.json({"Input": t["input"], "Output": t["output"]})

# Determine Input (either from chat box or queued quick test prompt)
prompt_input = st.chat_input("Ask a question, request a calculation, or check the weather...")
if "queued_prompt" in st.session_state and st.session_state["queued_prompt"]:
    prompt_input = st.session_state.pop("queued_prompt")

# Process User Query
if prompt_input:
    # Check for API Key
    if not api_key:
        st.error(
            "🔑 **Groq API Key Required:** Please enter your Groq API key in the sidebar or "
            "set `GROQ_API_KEY` in your `.env` file. You can generate a free key at [console.groq.com](https://console.groq.com/keys)."
        )
        st.stop()

    # 1. Render User Message
    st.session_state.messages.append({"role": "user", "content": prompt_input})
    with st.chat_message("user"):
        st.markdown(prompt_input)

    # 2. Append User Message to conversation history
    st.session_state.conversation_history.append({"role": "user", "content": prompt_input})

    # 3. Initialize Groq Client & Run Agent Reasoning Loop
    try:
        client = Groq(api_key=api_key)
    except Exception as e:
        st.error(f"Failed to initialize Groq client: {str(e)}")
        st.stop()

    with st.chat_message("assistant"):
        with st.spinner("Agent reasoning & routing..."):
            agent_result = run_agent_turn(
                messages=st.session_state.conversation_history,
                client=client,
                model=model_choice,
            )

        response_text = agent_result["response"]
        tools_used = agent_result["tools_used"]

        # Display Response
        st.markdown(response_text)

        # Bonus: Show transparent tool execution details if tools were called
        if tools_used:
            with st.expander(f"🔧 Tool Inspector ({len(tools_used)} executed)", expanded=True):
                for idx, t in enumerate(tools_used, 1):
                    st.markdown(f"**Step {idx}: `{t['tool']}`**")
                    st.json({"Input": t["input"], "Output": t["output"]})

    # 4. Save Assistant Output to Session State for Memory
    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text,
        "tools_used": tools_used,
    })
    st.session_state.conversation_history.append({
        "role": "assistant",
        "content": response_text,
    })
