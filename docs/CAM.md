# CAM — Continuous Autonomous Model

*Design, 10 Dec 2026. The loop is built and tested end to end on a tiny model:*
- *`aulvero-cam`: the supervisor, the gate and the switches;*
- *`aulvero live` in `aulvero-agent`: the practice;*
- *this repo's `posttrain/grpo.py`: the nightly update.*

*It starts with Kestrel-1-250M once the Aulvero 1 run (11–14 Dec) is done:
`aulvero-cam/scripts/bootstrap.sh`.*

## The idea

Today a language model is a file: it wakes up when someone sends a prompt, answers, and
forgets. It only gets better when people retrain it and ship a new version.

CAM is a model that is **alive**, the way a Pharo or Smalltalk image is alive:

- it **runs all the time** and wakes itself up, without waiting for a prompt;
- it **keeps its own state**: memory, goals, what it tried and how it went;
- it **sets its own goals** inside a sandbox;
- it **learns from its mistakes** by updating its own weights (reinforcement learning on
  rewards that code can check), with no human retraining it;
- it **does not get worse** while doing so. This is the core research problem.

Pieces of this exist separately (online and continual learning, self-improving agents,
"dark software factories"), but they rely on outside orchestration, and none has the
persistent state, own goals and independent weight updates built in together.

## What Aulvero 1 already gives us

| CAM needs | Already in this repo |
|---|---|
| Keep training without starting over | `pretrain/train.py` saves `pre-decay.pt` (WSD schedule): resume at the flat learning rate on new data, then decay again |
| Resume cleanly | checkpoints store the optimizer state (`aulvero/training.py:save_checkpoint`) |
| Learn from mistakes | `posttrain/grpo.py`: GRPO with code-checked rewards and a KL anchor to a reference model |
| Rewards code can check | `aulvero/rewards.py` (maths answers, IFEval constraints) |
| A factual-grounding reward | the agent's claim checker (`aulvero-agent/src/grounding.ts:verify`): verified / dropped |
| A body to live in | the `aulvero` agent: tools, sessions, memory on disk, update checks |
| A forgetting test | the pretraining validation split (`data/packed/.../val`) |

So no change to the Aulvero 1 training run is needed. Aulvero 1 is the starting point, and
the frozen baseline CAM has to beat.

## How it works

```
        ┌──────────────── the live process (always on) ────────────────┐
        │  heartbeat → pick a goal → act in the sandbox → score → log  │
        │        ↑                                            │        │
        │   state + memory  ←─────────────────────────────────┘        │
        └───────────────────────────────┬──────────────────────────────┘
                                        │ episodes + rewards
                                        ▼
        nightly update: GRPO on its own episodes + replay of old data
                                        │ candidate model
                                        ▼
        promotion gate: fixed tests it never trains on
             pass → becomes the live model      fail → thrown away (rollback)
```

### 1. The live loop (`aulvero live` in `aulvero-agent`)

- A process that never exits. A heartbeat wakes it every few minutes.
- **State on disk:** goal queue, memory notes, an episode log (task, actions, result,
  reward), the id of the current model.
- **Goals:** it picks from a task catalogue and may add goals of its own, but only kinds
  the catalogue allows (e.g. "I failed two percentage questions, practise ten more").
- Restart-safe: kill it and it continues where it was.

### 2. The sandbox and its rewards

Tasks where code, not the model, decides if it was right:

- **Code:** write or fix a function; the reward is the tests passing. This is the small
  "dark software factory".
- **Maths:** checked answers (`rewards.py`).
- **Instructions:** IFEval-style constraints (`rewards.py`).
- **Facts:** answer from Wikipedia/Wikidata; the reward is the agent's claim checker.

### 3. The nightly update

- Collect the day's episodes. Train only on **checked** outcomes, never on the model's own
  unchecked claims, so it cannot feed on its own errors.
- One GRPO run (`posttrain/grpo.py`) with:
  - a **KL anchor** to the last promoted model, so each night moves it only a little;
  - **replay**: a share of the original pretraining and SFT data, against forgetting.
- Start with **Kestrel-1-250M**: small enough to update every night on one GPU. Heron
  comes once the method works.

### 4. The promotion gate (the anti-degradation core)

A candidate becomes the live model only if, on fixed tests it never trains on:

1. **No forgetting:** validation loss on the pretraining val split stays within tolerance.
2. **No regression:** held-out maths, instructions and grounding scores do not drop.
3. **Real progress:** the target skills improve on held-out tasks (not the training ones).
4. **Still safe:** the refusal and identity checks still pass.

Otherwise the candidate is thrown away and the live model stays. Every version is kept with
its parent and its scores, so any of them can be restored.

### 5. The harness track (the agent improves, not only the weights)

The agent is the model plus its **harness**: system prompt, knobs, skills loaded on demand
and middleware (code that checks and fixes answers). For a 500M model the harness matters as
much as the weights, so CAM improves it too, on nights when the weights did not change
(`cam/harness_track.py`, from the Harness2 paper's propose–probe–compose idea):

1. **Probe.** The live harness answers practice tasks (`aulvero bench`). Each answer has a
   trace: arithmetic slips, missed formatting rules, no final answer, loops.
2. **Propose.** Failure counts suggest one-edit candidates, in two scopes: *how the agent
   works* (a middleware switch, a knob) and *what the tasks need* (a skill, worked examples
   taken only from verified episodes, never from gate tasks).
3. **Compose.** Candidates that win clearly more tasks than they lose are merged and probed
   together.
4. **Gate.** The same McNemar gate as the weights, on the held-out tasks. A new harness goes
   live only with a significant gain and no regression, safety included.
5. **Reflect.** Each edit's verdict (helped, hurt, no effect, confounded) goes into
   `harness_library/` and steers the next proposals. An edit that hurt twice is banned.

Two links between the tracks: a weight candidate is also gated **inside the live harness**
(the agent people use must not get worse), and only one track changes per night. Harness
versions live in `harnesses/hNNNN/` with their parent; `cam harness rollback` restores one.
The live harness is published to the exchange, where `aulvero` picks it up.

Lesson from the first runs: a small model copies templates literally ("The answer is N"), so
skills teach with one real worked example, and anything checkable is middleware, not prose.

## Safety rules (from day one)

- **The model cannot touch its graders.** Tests, the gate, its evals and the training code
  are outside the sandbox. Otherwise "improving" becomes cheating the tests.
  The harness track follows the same rule: proposals never see gate tasks or their answers.
- **Sandbox:** no network except read-only allowlisted APIs (Wikipedia, Wikidata). No
  access to the host machine.
- **Goals stay inside the catalogue.**
- **People keep the controls:** an off switch, a "freeze updates" switch, and a log of every
  update and why it was promoted. No human is needed for each update, but a human can
  always stop or roll back.

## What we measure (how degradation shows up)

| Failure | How we catch it |
|---|---|
| Forgetting | val loss and held-out general tests vs the frozen Aulvero 1 model |
| Reward hacking | training reward goes up but held-out scores stay flat |
| Feeding on its own errors | train only on checked outcomes; track grounding accuracy |
| Collapse (less varied output) | output diversity and the replay ratio |

## Milestones

- **M0 — baselines (week 1 after release).** An eval harness and the frozen scores of
  Kestrel-1 and Heron-1. This is what CAM must beat.
- **M1 — alive, no learning yet (weeks 2–3).** `aulvero live` with heartbeat, state,
  goals, sandbox and episode log. Success: runs 7 days unattended and survives restarts.
- **M2 — learns (weeks 4–6).** Nightly updates plus the gate. Success after 14 days:
  held-out task scores go up, the fixed tests stay within tolerance, and at least one bad
  candidate was correctly rejected and rolled back.
- **M3 — show it.** The curve "Kestrel-CAM over 30 days vs frozen Kestrel-1", a live demo,
  a write-up. Then Heron.

## Open questions

- **Where it runs.** Grid'5000 reservations end; CAM needs a machine that is always on (one
  GPU server, or a Mac for Kestrel). To decide before M1.
- **Full update vs a small adapter (LoRA) per night.** Adapters are cheaper and easy to roll
  back; the repo has no LoRA code yet.
- **Which tasks give enough signal** for a 250M model to improve measurably.
- **Name.** "CAM" already means Class Activation Map in machine learning; a more distinct
  name may be worth finding before anything is public.
