"""Smart task router for the Managed Omnigent demo.

Routes an incoming user message to a Databricks Model Serving endpoint based
on the kind of work it implies:

- Simple, well-scoped transformations (summarize, rewrite, translate, ...)
  go to the cheaper/faster model (``SIMPLE_ENDPOINT``).
- Complex, multi-step reasoning tasks (debug, design, analyze, ...) go to
  the stronger model (``COMPLEX_ENDPOINT``).
- When no keyword matches, message length is used as a rough proxy for
  complexity.

The returned strings are the exact serving-endpoint names on the
``fevm-classic-hweaver`` workspace, so the Omnigent sandbox can invoke them
directly. Verified READY / ``llm/v1/chat`` on 2026-07-22.

Import from the sandbox with::

    from router import route_task, call_task

    endpoint = route_task(user_message)   # -> a serving-endpoint name
    reply = call_task(user_message)       # -> route + invoke, returns text

Both target endpoints sit behind Databricks AI Gateway (usage tracking is
enabled on each), so every ``call_task`` invocation is metered/logged there.
"""

import os

# --- Serving-endpoint targets (fevm-classic-hweaver workspace) --------------
# NOTE: this workspace has no Kimi/Moonshot endpoint, so the "simple" route
# maps to the GLM open-weight model. Swap SIMPLE_ENDPOINT if a Kimi endpoint
# is provisioned before the demo.
SIMPLE_ENDPOINT = "databricks-glm-5-2"       # cheap/fast route
COMPLEX_ENDPOINT = "databricks-gpt-5-5-pro"  # strong-reasoning route

# API shape per endpoint. The endpoint metadata advertises ``llm/v1/chat`` for
# both, but databricks-gpt-5-5-pro only accepts the Responses API at runtime,
# so we track the real shape here rather than trusting the declared task.
#   "chat"      -> POST /serving-endpoints/{ep}/chat/completions
#   "responses" -> POST /serving-endpoints/{ep}/responses
ENDPOINT_API = {
    SIMPLE_ENDPOINT: "chat",
    COMPLEX_ENDPOINT: "responses",
}

SIMPLE_SIGNALS = [
    "summarize", "rewrite", "proofread", "translate",
    "extract", "classify", "format",
]
COMPLEX_SIGNALS = [
    "debug", "design", "architecture", "plan",
    "compare", "analyze", "investigate", "multi-step",
]

# Message length (chars) above which an unmatched message is treated as complex.
LENGTH_THRESHOLD = 300


def route_task(user_msg: str) -> str:
    """Return the target serving-endpoint name for a message."""
    msg = user_msg.lower()

    if any(x in msg for x in COMPLEX_SIGNALS):
        return COMPLEX_ENDPOINT
    if any(x in msg for x in SIMPLE_SIGNALS):
        return SIMPLE_ENDPOINT
    return COMPLEX_ENDPOINT if len(msg) > LENGTH_THRESHOLD else SIMPLE_ENDPOINT


def _client():
    """Build an OpenAI client pointed at the workspace's serving endpoints.

    Reuses the ambient Databricks config (``DATABRICKS_HOST``/``.databrickscfg``)
    for the host and the ``DATABRICKS_BEARER`` PAT for auth.
    """
    from databricks.sdk import WorkspaceClient
    from openai import OpenAI

    host = WorkspaceClient().config.host.rstrip("/")
    token = os.environ.get("DATABRICKS_BEARER") or os.environ.get("DATABRICKS_TOKEN")
    if not token:
        raise RuntimeError(
            "No Databricks token found in DATABRICKS_BEARER / DATABRICKS_TOKEN."
        )
    return OpenAI(base_url=f"{host}/serving-endpoints", api_key=token)


def call_task(user_msg: str, *, max_tokens: int = 800) -> str:
    """Route ``user_msg`` to an endpoint, invoke it, and return the reply text.

    Handles the two API shapes transparently (chat completions vs. the
    Responses API) so callers get a plain string back regardless of which
    endpoint the router picked. Both endpoints are reasoning models, so
    ``max_tokens`` defaults high enough that the visible answer is not starved
    by reasoning tokens.
    """
    ep = route_task(user_msg)
    client = _client()

    if ENDPOINT_API.get(ep) == "responses":
        resp = client.responses.create(
            model=ep, input=user_msg, max_output_tokens=max_tokens
        )
        return (resp.output_text or "").strip()

    resp = client.chat.completions.create(
        model=ep,
        messages=[{"role": "user", "content": user_msg}],
        max_tokens=max_tokens,
    )
    msg = resp.choices[0].message
    text = (msg.content or "").strip()
    if not text:  # reasoning models can leave content empty if the budget is tight
        text = (getattr(msg, "reasoning_content", "") or "").strip()
    return text
