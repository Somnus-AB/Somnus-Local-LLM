"""Somnus AI DevTool — LIVE reinforcement harness (SPEC-PHASE3.md §9.1).

Long-lived processes speak JSON lines on stdin/stdout:

* ``runner``   — hosts one policy version: ``observe`` → ``action`` (with the policy's ``reasoning`` / ``signals`` /
  ``traded`` lifted out of the action, SPEC §12.1) | ``error``; ``learn``; ``save``; ``shutdown``.
* ``rewarder`` — hosts the generated reward function: ``score`` → ``reward`` | ``error``; its ``ready`` message carries
  the ``REWARD_DELAY_STEPS`` the module declares (SPEC §13.1.6).

One-shot tools print one JSON object as their last stdout line:

* ``replay``      — walk-forward replay of a policy over recorded observations (fresh policy state).
* ``reward_test`` — runs the reward tests and checks that every reward rule is exercised.
* ``dryrun``      — feeds recorded or sample observations through a policy and the reward function.
* ``env_call``    — calls one function of the environment interface (e.g. ``reset()`` of the paper account; no order
  guard — a deliberate action).

Every script can be started as ``python -m localclaude_live.<name>`` (with this folder's parent on PYTHONPATH) or
directly as ``python <path>/localclaude_live/<name>.py``.
"""

__all__ = ["protocol"]
