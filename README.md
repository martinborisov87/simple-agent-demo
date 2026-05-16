# Agent Demos

Standalone scripts that demonstrate, from first principles, what an
AI agent actually is and why session / context management matters so much.

Both demos talk to **Gemini 2.5 Pro on Vertex AI** directly through
`google-genai` — no ADK, no LangChain, no LlamaIndex. Just an LLM, a loop,
and three file-editing tools. The point is to see what a framework hides.

## What you are looking at

```
demos/
├── src/                          ← the workspace the agent edits
│   └── calculator.py             ← starts with add() and subtract()
├── demo1_bare_agent.py           ← LLM + loop + tools, NO history
├── demo2_with_history.py         ← same agent, history persists across turns
└── README.md                     ← this file
```

Both demos have the same three tools, scoped to `./src/`:

```python
def list_files(directory: str = ".") -> str: ...
def read_file(path: str) -> str: ...
def write_file(path: str, content: str) -> str: ...
```

Both demos log every single thing that goes back and forth with the LLM:

- 📤 the request being sent (system instruction, tool list, conversation)
- 📥 the raw JSON response from Gemini (function calls, finish reason, etc.)
- 🛠 every tool execution (arguments + result)
- 🤖 the final agent reply to the user

Watch the terminal, not the source code — the runtime output is the
teaching material.

## Demo 1 — Bare Agent (no history)

**What it shows:** An "agent" is just a `while True` loop wrapped around an
LLM call, with tool calls dispatched as part of the loop. There is nothing
magical about it.

```
loop:
    response = llm(messages, tools)
    if response is plain text:
        return response
    for fn_call in response.function_calls:
        result = execute(fn_call)
        messages += [model turn, tool result]
```

**What to try:** Ask it to extend the calculator. For example:

```
You: Add a multiply function to the calculator
You: Add a divide function that handles division by zero
You: Add a power function
```

**What to notice:** Every single turn the agent does the same dance —
`list_files → read_file → write_file`. But that's just the visible symptom.

The deeper point is that without history the agent has **no context at all**.
It does not know:

- what you asked in the previous turn
- what it already did
- what the file looked like a moment ago
- that there ever was a previous turn

Each turn is a brand-new agent meeting you for the first time. The
`list_files → read_file` calls are not really "rediscovery" — they are
discovery. To this agent, the workspace might as well not have existed
two seconds ago.

**Try this** to feel the lack of context viscerally:

```
Turn 1: Add a multiply function to the calculator
Turn 2: now shorten the docstrings
```

Turn 2 falls apart. The agent has no idea what "now" means, what "the
docstrings" refers to, or that turn 1 ever happened. It has to start
from `list_files` again, then guess from the file what you might mean.

That's the real cost of having no session: the conversation does not
exist at all.

## Demo 2 — Same Agent, With History

**What changes:** Exactly one thing. The `messages` list now persists across
user turns instead of starting fresh:

```diff
- messages = []                  # fresh every turn
+ history = []                   # persists for the life of the process
```

That's it. Same tools, same system instruction, same loop.

**What to try:** Run the same sequence of requests as in demo 1. Compare.

**What to notice:**

1. **The agent gets smarter at reusing what it knows.** From turn 2 onwards
   it skips `list_files` (it already saw the file layout in history). It
   may also skip `read_file` if it trusts what it last wrote. The terminal
   prints a "✨ Notice" hint when this happens.

2. **The conversation balloons.** Look at the message count in the
   `📤 SENDING TO LLM` header. It climbs every turn:

   ```
   Turn 1, step 1: 1 message
   Turn 1, step 4: 7 messages
   Turn 2, step 1: 9 messages
   Turn 3, step 1: 17 messages
   ...
   ```

   In a long-running session this hits the model's token limit. You will
   eventually have to summarise, truncate, or otherwise manage the history
   yourself.

3. **History dies with the process.** Hit `Ctrl+C` or type `quit` and the
   agent gets a hard summary of the problems with rolling your own session
   layer:

   - history grows unbounded
   - tool turns must be tracked manually
   - no persistence — the agent forgets everything when the process exits
   - multi-agent coordination becomes a nightmare
   - safety, validation, callbacks: every call site is on the hook

This is the exact problem space that frameworks like Google ADK exist to
solve. The next slides in the presentation show how.

## Running the demos

From the `ai-service` root, with Vertex AI credentials configured:

```bash
# Bare agent, fresh state every turn
python local/agent_presentation/demos/demo1_bare_agent.py

# Same agent with persistent history
python local/agent_presentation/demos/demo2_with_history.py
```

REPL commands inside either demo:

| Command   | Effect                                                |
| --------- | ----------------------------------------------------- |
| `show`    | Print the current `src/calculator.py`                 |
| `reset`   | Restore `calculator.py` to the initial 2-function state (demo 2 also clears history) |
| `history` | Print one line per message in the conversation history (demo 2 only) |
| `quit`    | Exit                                                  |

Both demos reset the workspace on startup, so you can stop and restart at
any point without worrying about leftover state.

## The two takeaways

1. **An agent is not magic.** It is a loop, an LLM, and a set of tools.
   You can write one in ~200 lines of Python.

2. **Context / session IS the agent.** With no history there is no
   conversation, no memory, no awareness of anything that happened before.
   The "agent" is really just an LLM call with a tool list — it discovers
   the world from scratch every turn because, to it, there is no prior
   world. With history the agent finally has continuity, but the
   conversation grows without bound and every call site has to manage it.
   That's why production agent systems put session management at the
   center of their design.
