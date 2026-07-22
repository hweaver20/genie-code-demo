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

    from router import route_task

    endpoint = route_task(user_message)   # -> a serving-endpoint name
"""

# --- Serving-endpoint targets (fevm-classic-hweaver workspace) --------------
# NOTE: this workspace has no Kimi/Moonshot endpoint, so the "simple" route
# maps to the GLM open-weight model. Swap SIMPLE_ENDPOINT if a Kimi endpoint
# is provisioned before the demo.
SIMPLE_ENDPOINT = "databricks-glm-5-2"       # cheap/fast route
COMPLEX_ENDPOINT = "databricks-gpt-5-5-pro"  # strong-reasoning route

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
