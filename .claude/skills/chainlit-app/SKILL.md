---
name: chainlit-app
description: >
  Use this skill whenever developing, debugging, or extending a Chainlit chat application.
  Triggers for: "Chainlit", "chat UI", "cl.Message", "cl.Action", "starters", "on_message",
  "avatar", "chat start", "action callback", "chainlit app", any UI/chat interface task.
  Always read this skill before writing any Chainlit code — it covers Chainlit 2.x breaking
  changes, the separate Conda env requirement, and patterns proven to work with Ollama backends.
---

# Chainlit App Development

> **Archiviert:** Das Endprodukt ist die Gradio-App (`app_gradio.py`). Dieser Skill gilt nur für die Chainlit-Prototypen in `archive/` und den Vorstudien-Notebooks.

## Environment

- **Conda env:** `pa-chainlit` (NOT `pa` — opentelemetry conflict)
- **Run command:** `chainlit run app.py -w` (from project root, in `pa-chainlit` env)
- **Chainlit version:** 2.x (breaking changes vs 1.x — see below)

## File Structure

```
project/
├── app.py                  # Main Chainlit app
├── chainlit.md             # Welcome screen content
├── .chainlit/
│   └── config.toml         # App config (theme, auth, etc.)
└── public/
    └── avatars/
        └── <AuthorName>.png  # Avatar images (normalized name!)
```

## Minimal App Template

```python
import chainlit as cl
from langchain_ollama import ChatOllama
# ... other imports

# Initialize components at module level (not inside handlers)
llm = None
retriever = None

@cl.on_chat_start
async def on_chat_start():
    global llm, retriever
    # Setup LLM, retriever, chain
    llm = ChatOllama(model="qwen2.5:7b", base_url=get_ollama_base_url())
    # Store chain in user session
    cl.user_session.set("chain", build_rag_chain(llm, retriever))
    await cl.Message(content="Hello! How can I help you?").send()

@cl.on_message
async def on_message(message: cl.Message):
    chain = cl.user_session.get("chain")
    result = await chain.ainvoke(message.content)
    await cl.Message(content=result["answer"]).send()

@cl.on_chat_end
async def on_chat_end():
    # Clean up resources (e.g., close Qdrant client)
    client = cl.user_session.get("qdrant_client")
    if client:
        client.close()
```

## Chainlit 2.x Breaking Changes

| Feature | 1.x (old) | 2.x (current) |
|---------|-----------|----------------|
| Actions | `cl.Action(value=...)` | `cl.Action(payload={...})` |
| Starters | Works with action callbacks | `@cl.set_starters` **conflicts** with `@cl.action_callback` |
| Streaming | `.send()` | `.stream_token()` in loop |

### Actions (2.x correct syntax)
```python
# Creating an action
action = cl.Action(
    name="my_action",
    label="Click me",
    payload={"key": "value"},  # NOT value=
)

# Handling an action
@cl.action_callback("my_action")
async def handle_action(action: cl.Action):
    payload = action.payload  # dict
    await cl.Message(content=f"Got: {payload}").send()
```

### Starters — Important Constraint
```python
# WARNING: @cl.set_starters and @cl.action_callback cannot coexist.
# Choose one or the other. For chatbots with quick-start buttons, use starters.
# For interactive buttons mid-conversation, use actions only (no starters).

@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Shoe recommendation",
            message="I need a running shoe recommendation.",
            icon="👟",
        ),
    ]
```

## Avatars

Avatar filename must match the **normalized** author name:
- Author name: `"RunningBot"` → file: `public/avatars/RunningBot.png`
- Author name: `"Running Bot"` → file: `public/avatars/Running Bot.png`
- Spaces and capitalization are preserved — must match exactly

```python
# Setting author name in message
await cl.Message(
    content="Hello!",
    author="RunningBot",  # Must match avatar filename (without .png)
).send()
```

## Streaming with Ollama

```python
@cl.on_message
async def on_message(message: cl.Message):
    chain = cl.user_session.get("chain")
    response = cl.Message(content="", author="RunningBot")

    async for chunk in chain.astream(message.content):
        if "answer" in chunk:
            await response.stream_token(chunk["answer"])

    await response.send()
```

## User Session — State Management

```python
# Store anything in user session (persists for the conversation)
cl.user_session.set("profile", {"gender": "female", "terrain": "road"})
cl.user_session.set("question_count", 0)

# Retrieve
profile = cl.user_session.get("profile") or {}
count = cl.user_session.get("question_count") or 0
```

## config.toml (common settings)

```toml
[project]
enable_telemetry = false

[UI]
name = "RunningBot"
default_collapse_content = true
hide_cot = true

[UI.theme]
default = "dark"
```

## Common Errors

| Error | Cause | Fix |
|-------|-------|-----|
| `opentelemetry` ImportError | Wrong Conda env | `conda activate pa-chainlit` |
| Avatar not showing | Filename mismatch | Match author name exactly |
| Actions not firing | Using `value=` instead of `payload=` | Chainlit 2.x: use `payload={...}` |
| Starters + actions conflict | Both decorators active | Remove `@cl.set_starters` if using `@cl.action_callback` |
| Chain not found in session | Set in wrong scope | Always set in `@cl.on_chat_start` |
