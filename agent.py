"""
AI Agent Reasoning Loop with Tool Calling & Orchestration.
Supports Groq API (OpenAI-compatible schema), multi-turn memory, multi-tool chaining,
and polite response synthesis.
"""

import json
from typing import Any, Callable, Dict, Generator, List, Tuple
from groq import Groq

from tools.calculator import calculate
from tools.weather import get_weather
from tools.search import search_wikipedia

# Registry mapping tool names to callable Python functions
TOOL_REGISTRY: Dict[str, Callable] = {
    "calculate": calculate,
    "get_weather": get_weather,
    "search_wikipedia": search_wikipedia,
}

# Formal OpenAI/Groq Tool Schemas
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Safely evaluate a mathematical expression. "
                "Use ONLY when user asks to calculate, compute, convert numbers, or solve math. "
                "Do NOT use for general text queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": (
                            "The mathematical expression to evaluate, "
                            "e.g. '0.18 * 4250', '(100 + 20) / 4', 'sqrt(144)', or '2 ** 10'."
                        ),
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Get real-time live weather and temperature forecast for any city worldwide. "
                "Use when user asks about weather, temperature, humidity, or conditions in a location, "
                "including conversational follow-ups about another city (e.g., 'What about Mumbai?', 'How about Tokyo?')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'Bengaluru', 'Delhi', 'London', 'Tokyo'.",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": (
                "Search Wikipedia for concise encyclopedic summaries about people, history, places, "
                "technologies, or notable concepts. Use when looking up specific factual entities."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Topic, person, concept or entity to search on Wikipedia, e.g. 'Sundar Pichai'.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]

# System prompt emphasizing intelligent routing, no unnecessary tool calls, and friendly synthesis
SYSTEM_PROMPT = """You are an intelligent, helpful AI assistant equipped with real-time tools.

ROUTING & TOOL USAGE RULES:
1. GREETINGS & GENERAL KNOWLEDGE (DIRECT ANSWER):
   - For greetings ('Hi', 'Hello', 'Good morning', 'How are you?') and general conceptual questions ('What is machine learning?', 'Explain Python'), answer DIRECTLY and conversationally. DO NOT invoke any tool.

2. TOOL CALLING CRITERIA:
   - Mathematical operations, expressions, or percentages (e.g. 'What is 18% of 4,250?', 'Calculate 10/0', 'What is 2**999999999?'): Call the `calculate` tool.
   - Current live weather, temperature, or city forecast—including follow-up queries about another city (e.g. 'What about Chennai?') and unrecognized locations (e.g. 'Weather in Xyzqwerty'): Call the `get_weather` tool.
   - Biographical, historical, or factual encyclopedic lookups (e.g. 'Who is Sundar Pichai?'): Call the `search_wikipedia` tool.

3. MULTI-TOOL SEQUENCING:
   - If a prompt has multiple steps (e.g. 'Weather in Delhi, and convert that temperature to Fahrenheit'), call `get_weather` first to get the Celsius temperature, then call `calculate` with the conversion formula `(C * 9/5) + 32` before presenting the final answer.

4. RESPONSE SYNTHESIS & ERROR HANDLING:
   - When a tool returns an error (e.g. division by zero, city not found, exponent too large), synthesize a friendly, polite explanation without crashing or dumping raw tracebacks.
"""


def execute_tool(tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, Any]:
    """Safely executes a registered tool and catches any unexpected runtime error."""
    func = TOOL_REGISTRY.get(tool_name)
    if not func:
        return {
            "status": "error",
            "error": f"Tool '{tool_name}' is not recognized or available.",
        }

    try:
        return func(**tool_args)
    except TypeError as e:
        return {
            "status": "error",
            "error": f"Invalid arguments passed to '{tool_name}': {str(e)}",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Execution error in tool '{tool_name}': {str(e)}",
        }


def run_agent_turn(
    messages: List[Dict[str, Any]],
    client: Groq,
    model: str = "openai/gpt-oss-120b",
    max_loops: int = 5,
) -> Dict[str, Any]:
    """
    Runs the agent reasoning loop for a single conversation turn.

    Args:
        messages: Full chat history including system prompt and user/assistant messages.
        client: Authenticated Groq client instance.
        model: Model identifier on Groq (default: 'llama-3.3-70b-versatile').
        max_loops: Guard to prevent infinite tool calling loops.

    Returns:
        Dict containing:
            - 'response': Final friendly synthesized text answer.
            - 'tools_used': List of dicts describing tools called, inputs, and results.
            - 'loop_count': Total iterations executed in this turn.
    """
    working_messages = list(messages)
    tools_used: List[Dict[str, Any]] = []

    for loop_idx in range(max_loops):
        try:
            chat_completion = client.chat.completions.create(
                model=model,
                messages=working_messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.2,
            )
        except Exception as e:
            return {
                "response": f"⚠️ An error occurred while communicating with the AI model: {str(e)}",
                "tools_used": tools_used,
                "loop_count": loop_idx + 1,
            }

        choice = chat_completion.choices[0]
        assistant_message = choice.message

        # Case 1: LLM wants to execute one or more tools
        if assistant_message.tool_calls:
            # Append the assistant message with tool_calls structure to history
            working_messages.append(assistant_message)

            for tool_call in assistant_message.tool_calls:
                tool_name = tool_call.function.name
                tool_id = tool_call.id

                # Safely parse JSON arguments
                try:
                    raw_args = tool_call.function.arguments
                    tool_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    tool_args = {}

                # Execute tool
                tool_result = execute_tool(tool_name, tool_args)

                # Record execution details for UI visualization
                tools_used.append({
                    "tool": tool_name,
                    "input": tool_args,
                    "output": tool_result,
                })

                # Append tool result to conversation history for the next loop iteration
                working_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_id,
                    "name": tool_name,
                    "content": json.dumps(tool_result),
                })

            # Continue loop so LLM can process tool outputs or call another tool
            continue

        # Case 2: LLM returned a direct conversational response (No tools requested)
        final_answer = assistant_message.content or "I have processed your request."
        return {
            "response": final_answer,
            "tools_used": tools_used,
            "loop_count": loop_idx + 1,
        }

    # If maximum loops exceeded
    return {
        "response": (
            "I performed several steps trying to answer your request, "
            "but reached the maximum allowed reasoning steps (5 loops). "
            "Please try rephrasing or narrowing your question."
        ),
        "tools_used": tools_used,
        "loop_count": max_loops,
    }
