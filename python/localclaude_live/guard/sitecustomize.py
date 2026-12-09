"""Order-guard bootstrap for everything a Reinforce BUILDER session runs (SPEC-PHASE3.md §21.7).

The run puts this folder on PYTHONPATH for the builder's run_command / start_process / terminal processes, so Python
imports it at startup (site.py imports ``sitecustomize``). Unless LOCALCLAUDE_ACTION_MODE is exactly "live", it installs
the harness order guard: every HTTP request but GET / HEAD / OPTIONS made through http.client (urllib, requests,
urllib3, HTTPS) raises ``localclaude_live.protocol.OrderBlocked`` instead of reaching the network; the Ollama server
named by LOCALCLAUDE_OLLAMA_URL stays reachable. With LOCALCLAUDE_ORDER_GUARD=1 (set for builder sessions) the guard
is installed even when the process set LOCALCLAUDE_ACTION_MODE=live itself: only the live champion runner, which the
run starts without this bootstrap, may send orders.

Never raises — a failure here must not break the user's Python. A ``sitecustomize`` further down sys.path (e.g. one
shipped by a distribution) is still imported afterwards.
"""

import os
import sys


def _install() -> None:
    forced = os.environ.get("LOCALCLAUDE_ORDER_GUARD", "").strip() == "1"
    if os.environ.get("LOCALCLAUDE_ACTION_MODE") == "live":
        if not forced:
            return
        # a builder process claiming live mode: it is still not the champion runner
        os.environ["LOCALCLAUDE_ACTION_MODE"] = "shadow"
    here = os.path.dirname(os.path.abspath(__file__))
    harness_root = os.path.dirname(os.path.dirname(here))  # <…>/python, the folder holding localclaude_live/
    if harness_root not in sys.path:
        sys.path.append(harness_root)
    from localclaude_live import protocol  # noqa: WPS433 - deliberately late

    protocol.install_order_guard()


def _chain_other_sitecustomize() -> None:
    """Imports the next ``sitecustomize`` on sys.path (ours shadows it), so other startup hooks keep working."""
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    for entry in list(sys.path):
        try:
            if not entry or os.path.abspath(entry) == here:
                continue
            candidate = os.path.join(entry, "sitecustomize.py")
            if not os.path.isfile(candidate):
                continue
            spec = importlib.util.spec_from_file_location("sitecustomize_shadowed", candidate)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return
        except Exception:  # noqa: BLE001 - a broken foreign hook is not our problem
            continue


try:
    _install()
except Exception:  # noqa: BLE001 - never break the user's Python
    pass
try:
    _chain_other_sitecustomize()
except Exception:  # noqa: BLE001
    pass
