"""Live smoke test for the smart task router.

Exercises both routing decisions AND real endpoint invocations against the
fevm-classic-hweaver workspace, so it doubles as a connectivity check for the
AI Gateway endpoints. Requires a valid Databricks token in the environment
(DATABRICKS_BEARER / DATABRICKS_TOKEN).

Run with::

    python src/smoke_test_router.py

Exits non-zero if any case fails.
"""

import sys

from router import (
    COMPLEX_ENDPOINT,
    SIMPLE_ENDPOINT,
    call_task,
    route_task,
)

# (message, expected endpoint) — one case per routing branch.
CASES = [
    ("Summarize this article in one sentence.", SIMPLE_ENDPOINT),   # simple keyword
    ("Debug why my Spark job OOMs on a broadcast join.", COMPLEX_ENDPOINT),  # complex keyword
    ("hello there", SIMPLE_ENDPOINT),                               # short fallback
    ("tell me a bit about yourself " * 12, COMPLEX_ENDPOINT),       # long fallback
]


def main() -> int:
    failures = 0

    # 1. Routing decisions — pure logic, no network.
    print("== routing ==")
    for msg, expected in CASES:
        got = route_task(msg)
        ok = got == expected
        failures += not ok
        label = msg if len(msg) <= 40 else msg[:37] + "..."
        print(f"  [{'ok' if ok else 'FAIL'}] {got:24s} <- {label!r}")

    # 2. Live invocation — one call per endpoint, assert we get text back.
    print("== live invocation ==")
    live = [
        ("Summarize what a churn model does in one sentence.", SIMPLE_ENDPOINT),
        ("Debug: my Spark job OOMs broadcasting a 4GB table. One sentence why.",
         COMPLEX_ENDPOINT),
    ]
    for msg, expected in live:
        try:
            reply = call_task(msg)
            ok = route_task(msg) == expected and bool(reply.strip())
            failures += not ok
            print(f"  [{'ok' if ok else 'FAIL'}] {expected:24s} -> {reply.strip()[:80]!r}")
        except Exception as exc:  # noqa: BLE001 - smoke test surfaces any error
            failures += 1
            print(f"  [FAIL] {expected:24s} -> {type(exc).__name__}: {exc}")

    print(f"\n{'PASS' if not failures else f'{failures} FAILURE(S)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
