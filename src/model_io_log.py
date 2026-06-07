"""
model_io_log.py

Structured logging of everything that goes INTO a model.

One JSON object per line in ``logs/model_io.jsonl`` — one record per request,
capturing exactly what the model is fed:

  - the consolidated system prompt and the conversation messages, and
  - embedded in those messages, the assistant ``tool_calls`` and the
    ``role:"tool"`` results that were fed back — i.e. search results and every
    other tool output, and
  - the tool *schema* the model may call, logged by name + count (the full
    schema is large and repeats every turn; set ``MODEL_IO_LOG_TOOLSCHEMA=1``
    to capture it verbatim).

Input only. The model's reply — final text, tool calls, and "thinking" — is
*output*, not input: ``_sanitize_llm_messages`` in llm_core.py forwards only
``{role, content, name, tool_call_id, tool_calls, function_call}`` and
``<think>`` blocks are stripped before re-send, so reasoning never re-enters the
model on a later turn. It is therefore deliberately out of scope here.

Auth headers and API keys are never logged — only ``provider``/``model``/``url``.

Toggle / tune via env:
  - ``MODEL_IO_LOG=0``            disable entirely (default: on)
  - ``MODEL_IO_LOG_MAXCHARS=N``  truncate any logged string to N chars
                                 (default 0 = no truncation; the full value
                                 still reaches the model)
  - ``MODEL_IO_LOG_TOOLSCHEMA=1`` log full tool JSON schemas, not just names
"""

import os
import json
import time
import uuid
import logging
import threading
from typing import Any, Dict, List, Optional

from src.constants import BASE_DIR

logger = logging.getLogger(__name__)

_LOG_PATH = os.path.join(BASE_DIR, "logs", "model_io.jsonl")
_LOCK = threading.Lock()


def is_enabled() -> bool:
    return os.environ.get("MODEL_IO_LOG", "1").strip().lower() not in ("0", "false", "no", "off")


def _max_chars() -> int:
    try:
        return int(os.environ.get("MODEL_IO_LOG_MAXCHARS", "0"))
    except ValueError:
        return 0


def _log_tool_schema() -> bool:
    return os.environ.get("MODEL_IO_LOG_TOOLSCHEMA", "0").strip().lower() in ("1", "true", "yes", "on")


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def _truncate(val: Any) -> Any:
    cap = _max_chars()
    if cap and isinstance(val, str) and len(val) > cap:
        return val[:cap] + f"…[+{len(val) - cap} chars]"
    return val


def _clean_messages(messages: Optional[List[Dict]]) -> List[Dict]:
    """Defensive, never-mutating copy of the outgoing messages, with optional
    per-field truncation. Tool calls / tool results pass through untouched so
    the record shows exactly what the model was fed."""
    out: List[Dict] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        c = dict(m)
        if isinstance(c.get("content"), str):
            c["content"] = _truncate(c["content"])
        out.append(c)
    return out


def _summarize_tools(tools: Optional[List[Dict]]) -> Any:
    if not tools:
        return None
    if _log_tool_schema():
        return tools
    names = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        names.append((fn or t or {}).get("name"))
    return names


def _write(record: Dict[str, Any]) -> None:
    if not is_enabled():
        return
    record.setdefault("ts", time.time())
    try:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with _LOCK:
            os.makedirs(os.path.dirname(_LOG_PATH), exist_ok=True)
            with open(_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:  # logging must never break a model call
        logger.debug("model_io_log write failed: %s", e)


def log_request(
    *,
    provider: Optional[str],
    model: Optional[str],
    url: Optional[str],
    messages: Optional[List[Dict]],
    tools: Optional[List[Dict]] = None,
    prompt_type: Optional[str] = None,
    stream: bool = False,
    request_id: Optional[str] = None,
) -> str:
    """Record one outgoing model request — everything that goes into the model.
    Returns a request_id (useful for correlating with app logs)."""
    rid = request_id or new_request_id()
    if not is_enabled():
        return rid
    _write({
        "kind": "request",
        "request_id": rid,
        "stream": bool(stream),
        "provider": provider,
        "model": model,
        "url": url,
        "prompt_type": prompt_type,
        "messages": _clean_messages(messages),
        "tools": _summarize_tools(tools),
        "tool_count": len(tools) if tools else 0,
    })
    return rid
