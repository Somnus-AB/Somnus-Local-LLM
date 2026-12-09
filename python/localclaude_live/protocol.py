"""Shared helpers for the LIVE harness: JSON-lines I/O, policy / reward loading and reward rule arithmetic.

Contracts (SPEC-PHASE3.md §9.1):

Policy (``policy.py`` in a version folder)::

    class Policy:
        def __init__(self, state_dir: str): ...
        def act(self, observation): ...            # -> JSON-serialisable action
        def learn(self, observation, action, reward): ...   # optional (online updates)
        def save(self): ...                        # optional

    ``create_policy(state_dir)`` returning such an object is accepted as well.
    ``os.environ["LOCALCLAUDE_ACTION_MODE"]`` is "shadow" or "live" — side effects are only allowed in "live".
    In "live" the policy executes its decision itself (e.g. through the environment's HTTP API) and tags every
    executed action with ``os.environ["LOCALCLAUDE_SOURCE_TAG"]`` (e.g. "rl-v3"), the tag of its version.
    In "shadow" (dry runs, replays, reward tests, challenger runners) a policy returns its decision with
    ``"traded": True`` WITHOUT executing it. Orders are blocked outside live mode: the harness installs an order guard
    before it imports the policy / reward module, so every HTTP request other than GET / HEAD / OPTIONS made through
    ``http.client`` (urllib, requests / urllib3, HTTPS) raises ``OrderBlocked`` (a ``PermissionError``) and is counted
    instead of being sent (requests to the Ollama server named by ``LOCALCLAUDE_OLLAMA_URL`` stay allowed so LLM
    policies can still decide). The dry run counts an act() whose order was blocked as a trade intent.

    Decision explanation (SPEC-PHASE3.md §12.1): the action dict ``act`` returns may carry three optional keys that
    the harness lifts into the ``action`` message (the action itself is passed on unchanged, so ``learn`` and the
    reward function see exactly what ``act`` returned)::

        {"action": "HOLD",
         "reasoning": "Down edge 1.1% is below the 3% threshold — holding",   # one plain sentence
         "signals": {"edge_pct": 1.1, "threshold_pct": 3, "momentum": "down"},  # flat: numbers, strings, booleans
         "traded": False}                                                    # True only when this decision is a trade

Reward function (``reward.py``)::

    REWARD_DELAY_STEPS = 1   # optional: steps until the outcome of an action is known (SPEC-PHASE3.md §13.1.6)

    def reward(history, t) -> {"breakdown": {rule_id: magnitude}}

    ``history[i] = {"seq", "observation", "action"}``; ``history[t]`` is the step being scored and the history ends
    ``delay`` steps after it (it also holds up to HISTORY_BEFORE earlier steps). A magnitude says how strongly a rule
    applied (0 = not at all, 1 = fully; larger values such as an amount of money are fine). ``None`` means "cannot be
    decided in code" (hybrid mode: an LLM judge fills it in). Signs and weights are applied by the harness:
    ``+`` rule → ``weight × magnitude``, ``−`` rule → ``−weight × |magnitude|``; the total is the sum.
    ``REWARD_DELAY_STEPS`` (an int, 1–5000) is reported in the rewarder's ready message and used by the tools when
    ``--delay`` is not given.

    ``objective_metric(history, t) -> float | None`` (optional, SPEC-PHASE3.md §14.1): the objective's own metric for
    the scored step (e.g. the equity delta / trade PnL), independent of the rules — the replay reports its mean so the
    run can audit whether the reward still measures the objective.

Tunables (SPEC-PHASE3.md §14.2): ``params.json`` next to ``policy.py`` (or the file named by ``LOCALCLAUDE_PARAMS_PATH``)
    is read when the policy loads — passed as ``Policy(state_dir, params=...)`` when the constructor accepts it and
    always set as ``policy.params`` — and re-read every ``LOCALCLAUDE_PARAMS_REFRESH_SECONDS`` (default 10) while the
    runner is alive: a changed file updates ``policy.params`` and calls ``on_params(params)`` when the policy defines it,
    so tuning never needs a rebuild or a new version.
"""

from __future__ import annotations

import csv
import importlib.util
import inspect
import io
import json
import math
import os
import re
import sys
import threading
import time
import traceback
import uuid
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit

HISTORY_BEFORE = 64
MAX_DEPTH = 64
REWARD_DELAY_MIN = 1
REWARD_DELAY_MAX = 5000
MAX_SIGNALS = 40
MAX_REASONING_CHARS = 500
MAX_SIGNAL_TEXT_CHARS = 200
PARAMS_FILE = "params.json"
DEFAULT_PARAMS_REFRESH_SECONDS = 10.0

# ───────────────────────────── stdio ─────────────────────────────


class Output:
    """UTF-8 JSON-lines writer bound to the real stdout (user code printing goes to stderr instead)."""

    def __init__(self, stream: io.TextIOBase):
        self._stream = stream

    def emit(self, obj: Dict[str, Any]) -> None:
        text = json.dumps(jsonable(obj), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self._stream.write(text + "\n")
        self._stream.flush()


def setup_stdio() -> Output:
    """Detaches the real stdout for protocol messages and routes print() of policies / reward code to stderr."""
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        buffer = sys.stdout.detach()  # type: ignore[attr-defined]
        stream = io.TextIOWrapper(buffer, encoding="utf-8", errors="replace", newline="\n", write_through=True)
    except Exception:
        stream = sys.__stdout__  # type: ignore[assignment]
    sys.stdout = sys.stderr
    return Output(stream)


def read_messages() -> Iterable[Tuple[Optional[Dict[str, Any]], Optional[str]]]:
    """Yields (message, error) for every non-empty stdin line until stdin closes."""
    stdin = sys.stdin.buffer
    while True:
        raw = stdin.readline()
        if not raw:
            return
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as exc:
            yield None, f"invalid JSON message: {exc}"
            continue
        if not isinstance(msg, dict):
            yield None, "a message must be a JSON object"
            continue
        yield msg, None


def log(message: str) -> None:
    try:
        sys.stderr.write(message.rstrip("\n") + "\n")
        sys.stderr.flush()
    except Exception:
        pass


# ───────────────────────────── JSON safety ─────────────────────────────


def jsonable(value: Any, depth: int = 0) -> Any:
    """Converts a value into plain JSON data (NaN/inf → None, numpy scalars/arrays → Python, unknown → str)."""
    if depth > MAX_DEPTH:
        return None
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v, depth + 1) for v in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return jsonable(tolist(), depth + 1)
        except Exception:
            pass
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return jsonable(item(), depth + 1)
        except Exception:
            pass
    return str(value)


def short_error(exc: BaseException, limit: int = 1800) -> str:
    """`Type: message` plus the innermost traceback lines (user code first)."""
    lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    text = "".join(lines[-6:]).strip()
    head = f"{type(exc).__name__}: {exc}"
    if head not in text:
        text = f"{head}\n{text}"
    return text if len(text) <= limit else "…" + text[-(limit - 1):]


# ───────────────────────────── order guard (everything but live mode) ─────────────────────────────

SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
ORDER_GUARD_MARKER = "LocalClaude dry run"
MAX_BLOCKED_RECORDED = 200
MAX_BLOCKED_LOGGED = 3
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_ABSOLUTE_URL = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")

_guard_lock = threading.Lock()
_blocked_orders: List[Dict[str, str]] = []  # the most recent MAX_BLOCKED_RECORDED attempts ({"method", "url"})
_blocked_total = 0
_guard_exempt: Optional[Tuple[str, int]] = None


class OrderBlocked(PermissionError):
    """A state-changing HTTP request (anything but GET / HEAD / OPTIONS) made outside live mode."""

    def __init__(self, method: str, url: str):
        self.method = method
        self.url = url
        super().__init__(
            f"{ORDER_GUARD_MARKER}: {method} {url} was blocked — orders are only sent in live mode "
            '(LOCALCLAUDE_ACTION_MODE=live). Return the decision with "traded": true instead of executing it.'
        )


def _host_key(host: Any) -> str:
    text = str(host or "").strip().lower().strip("[]")
    return "loopback" if text in _LOOPBACK_HOSTS else text


def _url_target(url: str) -> Optional[Tuple[str, int]]:
    try:
        parts = urlsplit(url)
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return None
    return (_host_key(parts.hostname), port) if parts.hostname else None


def _exempt_target() -> Optional[Tuple[str, int]]:
    """host / port of the Ollama server LLM policies call (LOCALCLAUDE_OLLAMA_URL) unless it is the environment API."""
    ollama = _url_target(os.environ.get("LOCALCLAUDE_OLLAMA_URL", "").strip())
    if ollama is None or ollama == _url_target(os.environ.get("LOCALCLAUDE_ENV_URL", "").strip()):
        return None
    return ollama


def _connection_target(conn: Any, url: str) -> Tuple[str, int, str]:
    """(host, port, full URL) a request of an http.client connection goes to (proxies and tunnels included)."""
    if _ABSOLUTE_URL.match(url):
        target = _url_target(url)
        return (target[0], target[1], url) if target else ("", 0, url)
    https = getattr(conn, "default_port", 80) == 443
    host = getattr(conn, "_tunnel_host", None) or getattr(conn, "host", "") or ""
    port = (getattr(conn, "_tunnel_port", None) if getattr(conn, "_tunnel_host", None) else getattr(conn, "port", None)) or (443 if https else 80)
    shown = f"[{host}]" if ":" in str(host) and not str(host).startswith("[") else str(host)
    default = 443 if https else 80
    full = f"{'https' if https else 'http'}://{shown}{'' if port == default else f':{port}'}{url if url.startswith('/') else '/' + url}"
    return _host_key(host), int(port), full


def _record_blocked(method: str, url: str) -> None:
    global _blocked_total
    with _guard_lock:
        _blocked_total += 1
        total = _blocked_total
        _blocked_orders.append({"method": method, "url": url})
        if len(_blocked_orders) > MAX_BLOCKED_RECORDED:
            del _blocked_orders[0]
    if total <= MAX_BLOCKED_LOGGED:
        log(f"order guard: blocked {method} {url} (LOCALCLAUDE_ACTION_MODE is not live)")


# ───────────────────────────── order cap (live mode only, SPEC-PHASE3.md §18.3) ─────────────────────────────

ORDER_CAP_MARKER = "LocalClaude order limit"

_cap_times: List[float] = []
_cap_blocked_total = 0


class OrderCapReached(PermissionError):
    """A live order above LOCALCLAUDE_ORDER_CAP within LOCALCLAUDE_ORDER_CAP_WINDOW_SECONDS (the mission's safety net)."""

    def __init__(self, method: str, url: str, cap: int, window: float):
        self.method = method
        self.url = url
        super().__init__(
            f"{ORDER_CAP_MARKER}: {method} {url} was blocked — already {cap} orders in the last {window:g} s, far more "
            "than the mission allows per round. Hold until the round is over and keep a record of the round you entered."
        )


def order_cap_blocked_count() -> int:
    """How many live orders the order cap has blocked in this process."""
    return _cap_blocked_total


def install_order_cap() -> bool:
    """Live mode only: blocks orders to the environment above LOCALCLAUDE_ORDER_CAP within any
    LOCALCLAUDE_ORDER_CAP_WINDOW_SECONDS window — a safety net; the policy itself keeps the mission's limit. Only
    requests to LOCALCLAUDE_ENV_URL's host count (without it: every host but the Ollama server). Read once, idempotent.
    Returns True when the cap is active."""
    if os.environ.get("LOCALCLAUDE_ACTION_MODE") != "live":
        return False
    try:
        cap = int(os.environ.get("LOCALCLAUDE_ORDER_CAP", ""))
        window = float(os.environ.get("LOCALCLAUDE_ORDER_CAP_WINDOW_SECONDS", ""))
    except ValueError:
        return False
    if cap < 1 or not window > 0:
        return False
    import http.client

    current = http.client.HTTPConnection.putrequest
    if getattr(current, "_localclaude_order_cap", False):
        return True
    env_target = _url_target(os.environ.get("LOCALCLAUDE_ENV_URL", "").strip())
    exempt = _exempt_target()
    original = current

    def counted(host: str, port: int) -> bool:
        if env_target is not None:
            return (host, port) == env_target
        return exempt is None or (host, port) != exempt

    def putrequest(self: Any, method: Any, url: Any, *args: Any, **kwargs: Any) -> Any:
        global _cap_blocked_total
        verb = method.decode("ascii", "replace") if isinstance(method, (bytes, bytearray)) else str(method)
        verb = verb.strip().upper()
        if verb not in SAFE_HTTP_METHODS:
            path = url.decode("latin-1", "replace") if isinstance(url, (bytes, bytearray)) else str(url)
            host, port, full = _connection_target(self, path)
            if counted(host, port):
                now = time.monotonic()
                with _guard_lock:
                    while _cap_times and now - _cap_times[0] > window:
                        _cap_times.pop(0)
                    blocked = len(_cap_times) >= cap
                    if blocked:
                        _cap_blocked_total += 1
                        total = _cap_blocked_total
                    else:
                        _cap_times.append(now)
                if blocked:
                    if total <= MAX_BLOCKED_LOGGED:
                        log(f"order cap: blocked {verb} {full} ({cap} orders within {window:g} s already)")
                    raise OrderCapReached(verb, full, cap, window)
        return original(self, method, url, *args, **kwargs)

    putrequest._localclaude_order_cap = True  # type: ignore[attr-defined]
    putrequest.__wrapped__ = original  # type: ignore[attr-defined]
    putrequest.__doc__ = original.__doc__
    http.client.HTTPConnection.putrequest = putrequest  # type: ignore[method-assign]
    return True


def install_order_guard() -> bool:
    """Blocks every HTTP request but GET / HEAD / OPTIONS unless LOCALCLAUDE_ACTION_MODE is exactly "live".

    Patches ``http.client.HTTPConnection.putrequest`` at class level — urllib, urllib3 / requests and HTTPS all end
    there — so a blocked request raises :class:`OrderBlocked` before anything reaches the network. Every attempt is
    recorded (:func:`blocked_order_count`). The mode is read once, here: a policy cannot lift the guard by changing
    the environment afterwards. Idempotent. Returns True when the guard is active.
    """
    global _guard_exempt
    if os.environ.get("LOCALCLAUDE_ACTION_MODE") == "live":
        return False
    import http.client

    current = http.client.HTTPConnection.putrequest
    if getattr(current, "_localclaude_order_guard", False):
        return True
    _guard_exempt = _exempt_target()
    original = current

    def putrequest(self: Any, method: Any, url: Any, *args: Any, **kwargs: Any) -> Any:
        verb = method.decode("ascii", "replace") if isinstance(method, (bytes, bytearray)) else str(method)
        verb = verb.strip().upper()
        if verb not in SAFE_HTTP_METHODS:
            path = url.decode("latin-1", "replace") if isinstance(url, (bytes, bytearray)) else str(url)
            host, port, full = _connection_target(self, path)
            if _guard_exempt is None or (host, port) != _guard_exempt:
                _record_blocked(verb, full)
                raise OrderBlocked(verb, full)
        return original(self, method, url, *args, **kwargs)

    putrequest._localclaude_order_guard = True  # type: ignore[attr-defined]
    putrequest.__wrapped__ = original  # type: ignore[attr-defined]
    putrequest.__doc__ = original.__doc__
    http.client.HTTPConnection.putrequest = putrequest  # type: ignore[method-assign]
    return True


def order_guard_active() -> bool:
    import http.client

    return bool(getattr(http.client.HTTPConnection.putrequest, "_localclaude_order_guard", False))


def blocked_order_count() -> int:
    """How many requests the order guard has blocked in this process."""
    return _blocked_total


def blocked_orders() -> List[Dict[str, str]]:
    """The most recent blocked attempts as {"method", "url"} (at most MAX_BLOCKED_RECORDED)."""
    with _guard_lock:
        return [dict(item) for item in _blocked_orders]


def is_order_blocked(exc: Optional[BaseException]) -> bool:
    """True when ``exc`` is — or wraps (cause / context / args / reason, as urllib and requests do) — an OrderBlocked."""
    stack: List[Any] = [exc]
    seen = set()
    while stack and len(seen) < 32:
        item = stack.pop()
        if not isinstance(item, BaseException) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, OrderBlocked):
            return True
        try:
            if ORDER_GUARD_MARKER in str(item) and "was blocked" in str(item):
                return True
        except Exception:  # noqa: BLE001 - a broken __str__ is not a blocked order
            pass
        stack.extend([item.__cause__, item.__context__, getattr(item, "reason", None)])
        stack.extend(a for a in getattr(item, "args", ()) if isinstance(a, BaseException))
    return False


# ───────────────────────────── loading user code ─────────────────────────────


def load_module(file_path: str, name_hint: str) -> Any:
    file_path = os.path.abspath(file_path)
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"{file_path} does not exist")
    folder = os.path.dirname(file_path)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    name = f"{name_hint}_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def params_path_for(policy_dir: str) -> str:
    """The tunables file of a policy version: ``LOCALCLAUDE_PARAMS_PATH`` or ``<policy_dir>/params.json`` (§14.2)."""
    configured = os.environ.get("LOCALCLAUDE_PARAMS_PATH", "").strip()
    return configured if configured else os.path.join(policy_dir, PARAMS_FILE)


def params_refresh_seconds() -> float:
    raw = os.environ.get("LOCALCLAUDE_PARAMS_REFRESH_SECONDS", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_PARAMS_REFRESH_SECONDS
    except ValueError:
        value = DEFAULT_PARAMS_REFRESH_SECONDS
    return max(0.0, value)


def load_params(file_path: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    """(params dict, mtime) of a params.json; (None, None) when the file is missing, unreadable or not an object."""
    if not file_path:
        return None, None
    try:
        mtime = os.path.getmtime(file_path)
        with open(file_path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None, None
    if not isinstance(data, dict):
        return None, mtime
    return data, mtime


def _accepts_params(target: Any) -> bool:
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    for name, parameter in signature.parameters.items():
        if name == "params" or parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return True
    return False


class LoadedPolicy:
    def __init__(self, obj: Any, params: Optional[Dict[str, Any]] = None, params_path: Optional[str] = None, params_mtime: Optional[float] = None):
        act = getattr(obj, "act", None)
        if not callable(act):
            raise TypeError("the policy has no act(observation) method")
        self._obj = obj
        self._act = act
        learn = getattr(obj, "learn", None)
        save = getattr(obj, "save", None)
        self._learn = learn if callable(learn) else None
        self._save = save if callable(save) else None
        self.params: Optional[Dict[str, Any]] = params
        self.params_path = params_path
        self._params_mtime = params_mtime
        self._params_checked = time.monotonic()
        self._expose_params(params)

    @property
    def can_learn(self) -> bool:
        return self._learn is not None

    def act(self, observation: Any) -> Any:
        return jsonable(self._act(observation))

    def learn(self, observation: Any, action: Any, reward: float) -> None:
        if self._learn is not None:
            self._learn(observation, action, reward)

    def save(self) -> None:
        if self._save is not None:
            self._save()

    def _expose_params(self, params: Optional[Dict[str, Any]]) -> None:
        try:
            setattr(self._obj, "params", params)
        except (AttributeError, TypeError):
            pass

    def apply_params(self, params: Optional[Dict[str, Any]]) -> None:
        """A (re)loaded params.json: updates ``policy.params`` and calls ``on_params(params)`` when defined."""
        self.params = params
        self._expose_params(params)
        hook = getattr(self._obj, "on_params", None)
        if callable(hook):
            hook(params)

    def refresh_params(self, min_interval: Optional[float] = None) -> bool:
        """Re-reads params.json when it changed (checked at most every ``min_interval`` seconds). True when applied."""
        if not self.params_path:
            return False
        interval = params_refresh_seconds() if min_interval is None else min_interval
        now = time.monotonic()
        if now - self._params_checked < interval:
            return False
        self._params_checked = now
        try:
            mtime: Optional[float] = os.path.getmtime(self.params_path)
        except OSError:
            mtime = None
        if mtime == self._params_mtime:
            return False
        params, loaded_mtime = load_params(self.params_path)
        self._params_mtime = loaded_mtime if loaded_mtime is not None else mtime
        self.apply_params(params)
        return True


def load_policy(policy_dir: str, state_dir: str) -> LoadedPolicy:
    entry = os.path.join(policy_dir, "policy.py")
    if not os.path.isfile(entry):
        raise FileNotFoundError(f"policy.py not found in {os.path.abspath(policy_dir)}")
    os.makedirs(state_dir, exist_ok=True)
    params_path = params_path_for(policy_dir)
    params, params_mtime = load_params(params_path)
    install_order_guard()  # before the policy module is imported: no orders outside live mode
    install_order_cap()  # live mode: orders above the mission's cap per round length are blocked (SPEC-PHASE3.md §18.3)
    module = load_module(entry, "localclaude_policy")

    def build(target: Any) -> Any:
        if params is not None and _accepts_params(target):
            return target(state_dir, params=params)
        return target(state_dir)

    cls = getattr(module, "Policy", None)
    if cls is not None and callable(cls):
        return LoadedPolicy(build(cls), params, params_path, params_mtime)
    factory = getattr(module, "create_policy", None)
    if callable(factory):
        return LoadedPolicy(build(factory), params, params_path, params_mtime)
    if callable(getattr(module, "act", None)):
        return LoadedPolicy(module, params, params_path, params_mtime)
    raise TypeError("policy.py must define class Policy(state_dir) with act(observation)")


def load_reward(reward_file: Optional[str]) -> Optional[Tuple[Any, Callable[..., Any]]]:
    install_order_guard()  # before the reward module (and the reward tests) are imported
    if not reward_file:
        return None
    module = load_module(reward_file, "localclaude_reward")
    fn = getattr(module, "reward", None)
    if not callable(fn):
        raise TypeError("the reward file must define reward(history, t)")
    return module, fn


def objective_metric_of(module: Any) -> Optional[Callable[..., Any]]:
    """``objective_metric(history, t)`` of a reward module (§14.1), or None when it exports none."""
    if module is None:
        return None
    fn = getattr(module, "objective_metric", None)
    return fn if callable(fn) else None


def call_objective_metric(fn: Optional[Callable[..., Any]], history: List[Dict[str, Any]], t: int) -> Optional[float]:
    """The objective metric of history[t] as a finite float, or None (missing, non-numeric or failing)."""
    if fn is None:
        return None
    try:
        value = fn(history, t)
    except Exception:  # noqa: BLE001 - a broken metric must not break the replay
        return None
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def declared_reward_delay(module: Any) -> Optional[int]:
    """``REWARD_DELAY_STEPS`` of a reward module as an int within 1–5000 (clamped), or None when not declared."""
    if module is None:
        return None
    value = getattr(module, "REWARD_DELAY_STEPS", None)
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return int(min(REWARD_DELAY_MAX, max(REWARD_DELAY_MIN, round(number))))


def effective_delay(arg: Optional[Any], module: Any, default: int = 1) -> int:
    """The reward delay a tool uses: the explicit ``--delay`` when given, else the module's declaration, else 1."""
    if arg is not None and str(arg).strip() != "" and str(arg).strip().lower() != "auto":
        try:
            return max(0, int(arg))
        except (TypeError, ValueError):
            pass
    declared = declared_reward_delay(module)
    return declared if declared is not None else max(0, default)


# ───────────────────────────── decision explanation (§12.1) ─────────────────────────────


def _signal_value(value: Any) -> Any:
    """A flat signal value (bool / finite number / short string) or None when the value cannot be shown."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        return text if len(text) <= MAX_SIGNAL_TEXT_CHARS else text[: MAX_SIGNAL_TEXT_CHARS - 1] + "…"
    return None


def decision_fields(action: Any) -> Dict[str, Any]:
    """``reasoning`` / ``signals`` / ``traded`` lifted out of an action dict (already JSON-safe); defaults otherwise."""
    out: Dict[str, Any] = {"reasoning": None, "signals": None, "traded": False}
    if not isinstance(action, dict):
        return out
    reasoning = action.get("reasoning")
    if isinstance(reasoning, str):
        text = " ".join(reasoning.split())
        if text:
            out["reasoning"] = text if len(text) <= MAX_REASONING_CHARS else text[: MAX_REASONING_CHARS - 1] + "…"
    signals = action.get("signals")
    if isinstance(signals, dict):
        flat: Dict[str, Any] = {}
        for key, value in signals.items():
            shown = _signal_value(value)
            if shown is None:
                continue
            flat[str(key)] = shown
            if len(flat) >= MAX_SIGNALS:
                break
        if flat:
            out["signals"] = flat
    traded = action.get("traded")
    if isinstance(traded, bool):
        out["traded"] = traded
    elif isinstance(traded, (int, float)) and not isinstance(traded, bool):
        out["traded"] = traded != 0
    elif isinstance(traded, str):
        out["traded"] = traded.strip().lower() in ("true", "yes", "1")
    return out


# ───────────────────────────── rules & rewards ─────────────────────────────


def normalize_sign(sign: Any) -> str:
    text = str(sign or "+").strip()
    return "-" if text in ("-", "−", "minus", "negative") else "+"


def parse_rules(rules_file: Optional[str], weights_json: Optional[str]) -> List[Dict[str, Any]]:
    """Rules from `--rules <file>` (list or {"rewardRules": [...]}) and/or `--weights <json>` (dict or list)."""
    rules: List[Dict[str, Any]] = []
    if rules_file:
        with open(rules_file, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        rules = _rules_from(data)
    if weights_json:
        data = json.loads(weights_json)
        if isinstance(data, dict) and not ("rewardRules" in data or "rules" in data):
            by_id = {r["id"]: r for r in rules}
            for rule_id, weight in data.items():
                if rule_id in by_id:
                    by_id[rule_id]["weight"] = float(weight)
                else:
                    rules.append({"id": str(rule_id), "sign": "+", "weight": float(weight)})
        else:
            rules = _rules_from(data)
    return rules


def _rules_from(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, dict):
        data = data.get("rewardRules", data.get("rules", []))
    out: List[Dict[str, Any]] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and item.get("id") is not None:
                weight = item.get("weight", 1)
                try:
                    weight = float(weight)
                except (TypeError, ValueError):
                    weight = 1.0
                out.append({"id": str(item["id"]), "sign": normalize_sign(item.get("sign")), "weight": weight})
    return out


def _as_number(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    item = getattr(value, "item", None)
    if callable(item):
        return _as_number(item())
    raise ValueError(f"rule values must be numbers, got {type(value).__name__}")


def call_reward(fn: Callable[..., Any], history: List[Dict[str, Any]], t: int) -> Dict[str, Optional[float]]:
    """Calls reward(history, t) and returns the raw rule magnitudes."""
    result = fn(history, t)
    if isinstance(result, dict) and isinstance(result.get("breakdown"), dict):
        source = result["breakdown"]
    elif isinstance(result, dict):
        source = {k: v for k, v in result.items() if k != "total"}
    else:
        raise ValueError('reward() must return {"breakdown": {rule_id: magnitude}}')
    return {str(k): _as_number(v) for k, v in source.items()}


def apply_rules(
    raw: Dict[str, Optional[float]], rules: List[Dict[str, Any]], missing: str = "zero"
) -> Tuple[Optional[float], Dict[str, Optional[float]], List[str]]:
    """Signs and weights raw magnitudes. Returns (total, breakdown by rule id, rule ids the code did not return)."""
    breakdown: Dict[str, Optional[float]] = {}
    missing_ids: List[str] = []
    total = 0.0
    counted = 0
    for rule in rules:
        rid = rule["id"]
        value = raw.get(rid)
        if rid not in raw:
            missing_ids.append(rid)
        if value is None:
            if missing == "zero":
                breakdown[rid] = 0.0
                counted += 1
            else:
                breakdown[rid] = None
            continue
        weight = float(rule.get("weight", 1))
        signed = weight * value if rule.get("sign", "+") == "+" else -weight * abs(value)
        signed = round(signed, 6) + 0.0  # normalises -0.0
        breakdown[rid] = signed
        total += signed
        counted += 1
    if not rules:
        return None, breakdown, missing_ids
    return (round(total, 6) if counted else None), breakdown, missing_ids


def history_window(entries: List[Dict[str, Any]], index: int, delay: int) -> Tuple[List[Dict[str, Any]], int]:
    start = max(0, index - HISTORY_BEFORE)
    window = entries[start : index + delay + 1]
    return [{"seq": e["seq"], "observation": e["observation"], "action": e.get("action")} for e in window], index - start


# ───────────────────────────── data files ─────────────────────────────


def _convert_cell(text: str) -> Any:
    value = text.strip()
    if value == "":
        return None
    try:
        if value.lower() in ("true", "false"):
            return value.lower() == "true"
        number = float(value)
        if math.isfinite(number) and number.is_integer() and "." not in value and "e" not in value.lower():
            return int(number)
        return number
    except ValueError:
        return value


def read_rows(path: str, fmt: Optional[str] = None) -> List[Tuple[int, Any]]:
    """(seq, observation) rows of an observations.jsonl / JSONL / CSV file. Unparseable lines are skipped."""
    fmt = fmt or ("csv" if path.lower().endswith(".csv") else "jsonl")
    rows: List[Tuple[int, Any]] = []
    if not os.path.isfile(path):
        return rows
    if fmt == "csv":
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for i, rec in enumerate(reader):
                rows.append((i + 1, {k: _convert_cell(v or "") for k, v in rec.items() if k is not None}))
        return rows
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        index = 0
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
            except ValueError:
                continue
            index += 1
            if isinstance(rec, dict) and "observation" in rec and isinstance(rec.get("seq"), int):
                rows.append((int(rec["seq"]), rec["observation"]))
            else:
                rows.append((index, rec))
    rows.sort(key=lambda r: r[0])
    return rows


def print_result(out: Output, result: Dict[str, Any]) -> None:
    out.emit(result)
