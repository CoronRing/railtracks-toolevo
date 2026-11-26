# railtracks-toolevo design

Version 0.1 (2026-11-26): one model middleware, a versioned text store, a healer and a replay gate; two demos (weather, Blender asset builder).

## Purpose

A tool's description is the only interface an agent has to it. When the description leaves out a convention the tool enforces (a value format, an allowed list, a required order of calls), the agent finds it by failing, reading the error and trying again. Nobody fixes the description, because nothing crashed. ToolEvo turns those recoveries into description changes, automatically and with a check, for the tools a developer chooses. It is a practical, single-process version of DATE (Dynamic Agentic Tool Evolution, the research behind ARIAGAME's healing).

## Where it attaches, and why

ToolEvo is one `rt.wrap_llm` model middleware on the agent (`model_middleware=[evo.middleware]`), not a middleware on each tool. The model call is the only point that both:

- **decides what the model reads.** Before each call, the middleware swaps the text of each evolvable tool for its live version from the store. A heal takes effect on the next model call, including mid-run.
- **sees every call with its outcome.** Each tool result comes back as a `ToolMessage` in the next call's history, keyed by the call's id, so a call is matched to its outcome exactly, and to the full history the model had when it made it.

A tool middleware would see arguments and results but not the decision context, so it could not replay anything. The per-tool choice is still the developer's: `evolve=[...]` names the tools that may change, and every other tool is frozen. Frozen tools stay in the tool list during replays, so the model sees the same choices.

## Flow

1. **Serve.** The middleware serves the live texts, records each model call that emitted tool calls (a *decision*: the history, the tools as served, the calls), and settles earlier calls' outcomes from the history. A call failed when the tool raised, or when the `failed(tool, result)` predicate says so.
2. **Trigger.** When the model gives its final answer (a response with no tool calls), a heal is scheduled. By default it runs on a single worker thread, so the answer is not delayed; `background=False` runs it before the answer is returned. `evo.wait()` blocks until scheduled heals finish, and runs at exit.
3. **Link.** Each failed call is linked to its *recovery*: the first later call of the same tool, in the same conversation, that worked.
4. **Propose.** For each evolvable tool with at least `min_failures` new failures that have a recovery, the healer model gets the live text, the failed calls with their errors and recoveries, and a few calls that worked first time, and returns a new description, parameter descriptions and a one-line lesson. Only text can change: name, parameter names, types and the required set come from code.
5. **Gate.** The candidate is checked by replaying decisions with the candidate text in place of the live text. Only the model is called; no tool runs again.
   - Each replayed failure scores 1 if the model now emits the recovery's arguments, 0.5 if it no longer emits the failed call but its new call is unverified (for example it now calls another tool first), and 0 if it repeats the failure.
   - Each call that worked first time is replayed twice: once with the live text as a control, then with the candidate. If the control already changes the call, the decision is unstable (the model varies on its own) and is not counted. Otherwise the call is broken if the candidate changes it.
   - The candidate is accepted when failures average at least 0.5 and nothing stable is broken.
6. **Commit.** The store appends the new version with its lesson. Every version is kept, and `store.revert(tool, version)` makes an old one live again as a new version.

## Store

`toolevo.json` holds, per tool, a list of versions (`version`, `description`, `params`, `lesson`, `created`); the last is live. Version 0 is the text from code. When the code text changes, that tool's history starts over, since the evolved versions were written on top of the old text. Writes are atomic (write then replace) and guarded by a lock, so the serving thread and the healing thread can share it.

## Demos

- `examples/weather.py`: `get_weather` wants "City, CC". On the 2026-11-26 run with `gpt-6-luna`, the first question took two calls (`Paris` failed, `Paris, FR` worked), the heal was committed (fixed 1/1, broke 0/0), and the second question took one call (`Tokyo, JP`). Healing cost $0.0001.
- `examples/blender_asset/build.py`: an agent builds low-poly models in headless Blender. `run_blender` is frozen, with a full description; `register_asset`, `render_preview` and `submit_asset` start from one-line descriptions and hide six conventions (category list, export path `out/<asset_id>.glb`, view names, render before submit, MAJOR.MINOR.PATCH, triangle budget). On the 2026-11-26 run with `gpt-6-luna`: the stool took 9 calls with 4 failures; all three tools healed after it; the desk lamp and the mailbox took 4 calls each with no failures. Spend: agent $0.0032, healing $0.0012. A model is non-deterministic, so other runs differ.

## Known limits

- **Small-sample gate.** With fewer than four recovered failures, the healer and the gate see the same failures, so a text is partly scored on the evidence it was written from. With four or more, the newer half is held out. DATE's full gate (an anytime-valid test over held-out traffic, a break-rate bound, automatic revert when a committed text stops paying) needs volume and is not built here.
- **Unverified fixes count half.** A failure whose fix is "call another tool first" can only score 0.5, because the replay stops at one decision.
- **One process.** Decisions are kept in memory, so evidence does not carry across restarts; only committed texts do.
- **No true post-response hook in Railtracks.** The worker thread is a stand-in. `Flow(payload_callback=...)` runs during session close, before `invoke` returns, so it would delay the answer. The long-term fix is tracked in [railtracks#1835](https://github.com/RailtownAI/railtracks/issues/1835).
- **Replays cost model calls.** A heal costs one healer call plus up to `max_replays` replays of failures and two per stable good call.
