#!/usr/bin/env python3
"""
Demo 2: Coding Agent with HISTORY — still no framework.

Same tools, same agent loop as demo1. The only difference is that
`history` persists across user turns. The agent now remembers what
it has already read and written, so from turn 2 onwards it can
skip the list_files / read_file steps and go straight to write_file.

    Turn 1: list_files → read_file → write_file
    Turn 2: write_file                ← agent reused memory
    Turn 3: write_file                ← still no re-discovery

The trade-off: the conversation grows every turn. Watch the message
count climb in the log header. In a long session you will hit token
limits, and you have to track tool turns manually in the list.

Run:
    python local/agent_presentation/demos/demo2_with_history.py

Commands inside the REPL:
    show     — print the current calculator.py
    reset    — reset calculator.py AND clear conversation history
    history  — print a one-line summary per message in the history
    quit     — exit and see the "problems with rolling your own" summary
"""

import inspect
import json
import textwrap
from pathlib import Path

import google.genai as genai
from google.genai import types

MODEL = "gemini-2.5-pro"
WORKSPACE = Path(__file__).parent / "src"
W = 78

INITIAL_CALCULATOR = '''def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


def subtract(a: float, b: float) -> float:
    """Subtract b from a."""
    return a - b
'''

# ── ANSI colours ────────────────────────────────────────────────────────────

C = {
    "reset":   "\033[0m",
    "bold":    "\033[1m",
    "dim":     "\033[2m",
    "red":     "\033[91m",
    "green":   "\033[92m",
    "yellow":  "\033[93m",
    "blue":    "\033[94m",
    "magenta": "\033[95m",
    "cyan":    "\033[96m",
}


def col(text: str, *styles: str) -> str:
    return "".join(C[s] for s in styles) + text + C["reset"]


def box(title: str, color: str = "blue") -> None:
    line = "═" * W
    print()
    print(col(line, color))
    print(col(f"  {title}", color, "bold"))
    print(col(line, color))


def truncate(text: str, limit: int = 400) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n... ({len(text) - limit} more chars)"


# ── Tools ───────────────────────────────────────────────────────────────────

def _safe_path(path: str) -> Path:
    norm = path.lstrip("./").lstrip("/")
    full = (WORKSPACE / norm).resolve()
    if not str(full).startswith(str(WORKSPACE.resolve())):
        raise ValueError(f"Path escapes workspace: {path}")
    return full


def list_files(directory: str = ".") -> str:
    """List the names of files and folders in a workspace directory.

    Args:
        directory: Path relative to the workspace root. Use '.' for the root.

    Returns:
        Names of entries in the directory, one per line.
    """
    target = _safe_path(directory)
    if not target.exists():
        return f"Error: directory not found: {directory}"
    if target.is_file():
        return f"Error: not a directory: {directory}"
    items = sorted(p.name for p in target.iterdir())
    return "\n".join(items) if items else "(empty)"


def read_file(path: str) -> str:
    """Read the full contents of a file from the workspace.

    Args:
        path: File path relative to the workspace root.

    Returns:
        The file's text content.
    """
    target = _safe_path(path)
    if not target.exists():
        return f"Error: file not found: {path}"
    if not target.is_file():
        return f"Error: not a file: {path}"
    return target.read_text()


def write_file(path: str, content: str) -> str:
    """Write or overwrite a file in the workspace.

    This REPLACES the entire file — pass the full new content, not a diff.
    Creates parent directories if they do not exist.

    Args:
        path: File path relative to the workspace root.
        content: The full new contents of the file.

    Returns:
        Confirmation of the bytes written.
    """
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return f"Wrote {len(content)} chars to {path}"


TOOLS_IMPL = {
    "list_files": list_files,
    "read_file":  read_file,
    "write_file": write_file,
}

FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(
        name="list_files",
        description="List files in a directory of the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Directory path relative to workspace root. Use '.' for root.",
                }
            },
            "required": ["directory"],
        },
    ),
    types.FunctionDeclaration(
        name="read_file",
        description="Read the full contents of a file from the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to workspace root."}
            },
            "required": ["path"],
        },
    ),
    types.FunctionDeclaration(
        name="write_file",
        description="Write or overwrite a file in the workspace. Provide the FULL file content.",
        parameters={
            "type": "object",
            "properties": {
                "path":    {"type": "string", "description": "File path relative to workspace root."},
                "content": {"type": "string", "description": "Full new contents of the file."},
            },
            "required": ["path", "content"],
        },
    ),
]

VERTEX_TOOLS = [types.Tool(function_declarations=FUNCTION_DECLARATIONS)]


def _render_tool_doc(fn: callable) -> str:
    """Return a Python-style block for a tool: signature + docstring."""
    sig = inspect.signature(fn)
    doc = inspect.getdoc(fn) or ""
    body = textwrap.indent(f'"""{doc}"""', "    ") if doc else "    ..."
    return f"def {fn.__name__}{sig}:\n{body}"


TOOL_DOCS = "\n\n".join(_render_tool_doc(fn) for fn in TOOLS_IMPL.values())

SYSTEM_INSTRUCTION = f"""\
You are an expert Python coding agent. You specialise in extending and
refactoring small Python projects. You make minimal, focused edits and
preserve the existing code style (type hints, docstrings, naming).

You decide the right order of tool calls for each task — there is no fixed
workflow. Be pragmatic: read code before editing it, but skip steps when
you already have the information you need from earlier in the conversation.

Tools available:

{TOOL_DOCS}
"""

# ── Vertex client ───────────────────────────────────────────────────────────

client = genai.Client(vertexai=True)


# ── HISTORY (the key difference vs demo1) ───────────────────────────────────

history: list[types.Content] = []
turn_count = 0


# ── Logging ─────────────────────────────────────────────────────────────────

def log_user_input(text: str) -> None:
    box(f"💬 USER  (turn {turn_count})", "magenta")
    print(f"  {text}")


def log_llm_request(messages: list[types.Content], step: int) -> None:
    box(f"📤 SENDING TO LLM   (step {step}, {len(messages)} message(s))", "blue")
    print(f"  Model:  {col(MODEL, 'cyan', 'bold')}")
    print(f"  Tools:  {col(', '.join(TOOLS_IMPL.keys()), 'cyan')}")
    print()
    print(col("  System instruction:", "bold"))
    for line in SYSTEM_INSTRUCTION.splitlines():
        print(col(f"    {line}", "dim"))
    print()
    print(col("  Conversation:", "bold"))
    for i, msg in enumerate(messages, 1):
        log_message(i, msg)


def log_message(idx: int, content: types.Content) -> None:
    role = content.role or "?"
    role_color = "magenta" if role == "user" else "green"
    tag = col(f"[{idx}] {role:5}", role_color, "bold")

    for part in (content.parts or []):
        if part.text:
            text = truncate(part.text, 240)
            first, *rest = text.splitlines() or [""]
            print(f"    {tag} text: {first}")
            for line in rest:
                print(f"              {line}")
        elif part.function_call:
            args = dict(part.function_call.args) if part.function_call.args else {}
            args_str = truncate(json.dumps(args), 160)
            print(f"    {tag} call: {col(part.function_call.name, 'yellow')}({args_str})")
        elif part.function_response:
            resp = part.function_response.response or {}
            result = truncate(str(resp.get("result", "")), 160)
            print(f"    {tag} resp: {col(part.function_response.name, 'yellow')} → {result}")


def log_llm_response(candidate: types.Candidate) -> None:
    box("📥 LLM RESPONSE  (raw candidate JSON)", "green")
    raw = candidate.model_dump_json(indent=2, exclude_none=True)
    for line in raw.splitlines():
        print(f"  {line}")


def log_tool_execution(name: str, args: dict, result: str) -> None:
    box(f"🛠  TOOL EXECUTING: {name}", "yellow")
    print(col("  Arguments:", "bold"))
    for k, v in args.items():
        v_str = str(v)
        if "\n" in v_str and len(v_str) > 60:
            print(f"    {col(k, 'cyan')}:")
            for ln in v_str.splitlines():
                print(f"      {col('│', 'dim')} {ln}")
        else:
            print(f"    {col(k, 'cyan')}: {truncate(v_str, 200)}")
    print()
    print(col("  Result:", "bold"))
    out = truncate(result, 600)
    for line in out.splitlines():
        print(f"    {col('│', 'dim')} {line}")


def log_final_response(text: str, tool_calls: list[str]) -> None:
    box(f"🤖 AGENT RESPONSE  (turn {turn_count} complete)", "magenta")
    for line in (text or "(no text)").splitlines():
        print(f"  {line}")
    print()
    print(col(
        f"  Tools called this turn ({len(tool_calls)}): {', '.join(tool_calls) or 'none'}",
        "dim",
    ))
    print(col(f"  History size: {len(history)} messages", "dim"))
    if turn_count >= 2:
        discovery = sum(1 for t in tool_calls if t in ("list_files", "read_file"))
        if discovery == 0:
            print(col(
                "  ✨ Notice: agent went STRAIGHT to write_file.\n"
                "     Fully reused list & contents from earlier in the conversation.",
                "green", "dim",
            ))
        elif discovery == 1:
            print(col(
                "  ✨ Notice: agent only made 1 discovery call (vs 2 in demo1).\n"
                "     Partially reused history — skipped list_files.",
                "green", "dim",
            ))
        else:
            print(col(
                "  ℹ️  Agent re-discovered even though history was available.\n"
                "     (Gemini being cautious — try again, history is still cheaper.)",
                "yellow", "dim",
            ))


# ── Agent loop ──────────────────────────────────────────────────────────────

def run_tool(name: str, args: dict) -> str:
    fn = TOOLS_IMPL.get(name)
    if fn is None:
        return f"Unknown tool: {name}"
    try:
        return fn(**args)
    except Exception as e:
        return f"Error: {e}"


def agent_turn(user_text: str) -> None:
    """One user turn. History PERSISTS across turns."""
    global turn_count
    turn_count += 1

    log_user_input(user_text)

    history.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_text)])
    )

    tool_calls_this_turn: list[str] = []

    step = 0
    while True:
        step += 1
        log_llm_request(history, step)

        response = client.models.generate_content(
            model=MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=VERTEX_TOOLS,
                temperature=0.1,
            ),
        )

        candidate = response.candidates[0]
        log_llm_response(candidate)

        parts = candidate.content.parts if candidate.content else []
        function_calls = [p for p in parts if p.function_call is not None]
        text_parts = [p for p in parts if p.text]

        if not function_calls:
            final_text = "\n".join(p.text for p in text_parts).strip()
            history.append(candidate.content)
            log_final_response(final_text, tool_calls_this_turn)
            return

        history.append(candidate.content)

        function_response_parts: list[types.Part] = []
        for part in function_calls:
            fn_call = part.function_call
            args = dict(fn_call.args) if fn_call.args else {}
            result = run_tool(fn_call.name, args)
            tool_calls_this_turn.append(fn_call.name)
            log_tool_execution(fn_call.name, args, result)
            function_response_parts.append(
                types.Part.from_function_response(
                    name=fn_call.name,
                    response={"result": result},
                )
            )

        history.append(types.Content(role="user", parts=function_response_parts))


# ── Workspace helpers ───────────────────────────────────────────────────────

def reset_workspace() -> None:
    global turn_count
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    (WORKSPACE / "calculator.py").write_text(INITIAL_CALCULATOR)
    history.clear()
    turn_count = 0
    print(col("✓ Workspace reset. History cleared.", "green", "bold"))


def show_calculator() -> None:
    path = WORKSPACE / "calculator.py"
    if not path.exists():
        print(col("(calculator.py does not exist)", "red"))
        return
    box("📄 src/calculator.py  (current contents on disk)", "cyan")
    for i, line in enumerate(path.read_text().splitlines(), 1):
        print(f"  {i:3} | {line}")


def show_history() -> None:
    box(f"📚 HISTORY  ({len(history)} messages over {turn_count} turn(s))", "blue")
    if not history:
        print("  (empty)")
        return
    for i, msg in enumerate(history, 1):
        log_message(i, msg)


def print_problems_summary() -> None:
    print()
    print(col("═" * W, "yellow"))
    print(col("  Problems with rolling your own session management:", "yellow", "bold"))
    print(col("═" * W, "yellow"))
    print()
    print(f"  History grew to {col(str(len(history)), 'yellow', 'bold')} messages "
          f"across {col(str(turn_count), 'yellow', 'bold')} turn(s).")
    print()
    print(col("    ✗  History grows unbounded → hits token limits in long sessions", "yellow"))
    print(col("    ✗  Tool turns must be tracked manually in the list", "yellow"))
    print(col("    ✗  No persistence — dies with the process (this is the moment)", "yellow"))
    print(col("    ✗  Multi-agent: whose history? shared or copied? race conditions?", "yellow"))
    print(col("    ✗  Safety / output validation: bolt-on at every call site", "yellow"))
    print()
    print(col("  → This is exactly what ADK solves.", "green", "bold"))
    print(col("═" * W, "yellow"))


# ── REPL ────────────────────────────────────────────────────────────────────

def main() -> None:
    print(col("\n" + "═" * W, "magenta"))
    print(col("  DEMO 2: CODING AGENT WITH HISTORY — still no framework", "magenta", "bold"))
    print(col("═" * W, "magenta"))
    print()
    print(f"  Workspace:  {col(str(WORKSPACE), 'cyan')}")
    print(f"  Model:      {col(MODEL, 'cyan')}")
    print(f"  Tools:      {col('list_files, read_file, write_file', 'cyan')}")
    print()
    print("  Commands:  'show' · 'history' · 'reset' · 'quit'")
    print()
    print("  Run the SAME sequence of requests as demo1 and compare:")
    print("    1. Add a multiply function to the calculator")
    print("    2. Add a divide function that handles division by zero")
    print("    3. Add a power function")
    print()
    print("  Watch how turns 2+ skip list_files / read_file because the")
    print("  agent already saw them in conversation history.")
    print()

    reset_workspace()
    show_calculator()

    while True:
        try:
            user_input = input(col("\nYou: ", "magenta", "bold")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            print_problems_summary()
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print_problems_summary()
            break
        if user_input.lower() == "reset":
            reset_workspace()
            show_calculator()
            continue
        if user_input.lower() == "show":
            show_calculator()
            continue
        if user_input.lower() == "history":
            show_history()
            continue

        try:
            agent_turn(user_input)
            show_calculator()
        except Exception as e:
            print(col(f"\n❌ Error: {e}", "red"))


if __name__ == "__main__":
    main()
