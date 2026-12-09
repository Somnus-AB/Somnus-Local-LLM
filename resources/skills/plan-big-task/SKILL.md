---
name: plan-big-task
description: Break a large or vague task into checked steps, keep a todo list, finish without drifting, and know when to stop and ask
triggers: [big task, large task, several steps, whole feature, from scratch, build me, create a project, set up a, end to end, long task, refactor, migrate]
apps: []
version: 1
starter: true
verified:
---
## 1. Restate the goal in one sentence
Write what "done" looks like, in checkable terms ("the app starts with `npm run dev` and `/health` returns 200", "the test file passes"). If the request is vague in a way that changes the result (which framework, which folder, delete or keep?), ask ONE question with ask_user that lists the options — then proceed with the answer.

## 2. Plan with todo_write (5–10 items, each verifiable)
Order: understand → set up → the smallest working version → tests/checks → the rest of the features → clean up → final verification. Each item ends with how it is checked (a command, a file that must exist, a response). Keep exactly one item in_progress.

## 3. Work in slices that always leave things running
- Get the thinnest end-to-end path working first (one route, one command, one frame), verify it, then widen. Never write 500 lines before running anything.
- After every slice: run the relevant check. If it fails, fix it before moving on (see the `debugging` skill).
- Every 5–8 tool calls, look at the todo list: are you still on the plan? Mark done items done. If you discovered a necessary extra step, add it; if the scope grew a lot, tell the user.

## 4. Do not drift
Signs you are drifting: rewriting files you did not need to touch, "improving" unrelated code, installing new frameworks the project does not use, repeating a failing action. When you notice one, go back to the current todo item.

## 5. Stop and ask when
- A step needs something only the user can give (a login, a license, a real API key, a choice of design).
- Two different attempts at the same step failed (explain both, with the exact errors).
- The task would delete or overwrite the user's data or push anything outside the machine.

## 6. Finish properly
Final verification: run the full check (tests, typecheck, build, the app itself) once more at the end; then the summary: what exists now (files), how it was verified (commands + results), what is left or uncertain.

## Verify
Done when every todo item is completed with its own check, the final full check passed, and the summary quotes the results.
