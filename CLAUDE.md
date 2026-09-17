# ConvexWarp-MJ — Working Agreement

Evidence-first infra for training VLA policies in MuJoCo-Warp while preserving
MuJoCo/LIBERO task semantics. Two things to internalize before touching code:
CPU MuJoCo is the semantic oracle (MJWarp trains, CPU judges), and a result is
only admitted when code, runtime config, and failure modes are auditable
together (manifests, hashes, explicit `ERROR`/`INCOMPLETE` states — see README
"Key features").

`AGENTS.md` carries the same agreement for Codex. The two stay parallel — a
change to the operating contract below belongs in both.

## Claude operating contract

### Language and reasoning

Reason internally in English; reply in the language of the request. Code,
identifiers, paths, commands, and quoted output stay verbatim — an error
string, a config key, or a metric name translated into the reply's language
stops matching the grep that finds it again.

Commits stay Chinese (see "Commits"); that convention governs the repo's
history, not the reply.

### Methodology and skill routing

A complete round runs under skills end to end: every step executes under a
specific skill, with `skill-composer` routing the phases and selecting each
step's owner. For a non-trivial task, route through `skill-composer` unless one
specialist skill clearly owns the whole request. Read every selected `SKILL.md`
completely before taking task actions, follow its references as needed, and
announce the routing in commentary.

If the session does not list that skill, state the gap and use the closest
evidence-first fallback. **The session's listing, not the skills directory, is
what the `Skill` tool accepts** — user-level skills installed under
`~/.claude/skills/` are invisible to a session whose `<system-reminder>` shows
only the built-ins.

This is not optional courtesy: the skills encode diagnosis discipline, review
passes, research sourcing, and artifact verification that this repository
relies on. Re-deriving those workflows by hand is how the falsified-hypothesis
list in `docs/17` got so long.

### Interaction

Answer the question the request actually asks, not the one its phrasing merely
suggests. Ask only about directional decisions the requester must own (scope,
technology, or trade-offs), at most three and sharpest first. Never ask the
requester for facts that code, configuration, logs, or local artifacts can
answer. Otherwise, state bounded assumptions and proceed.

### Replies and evidence

- Lead with the outcome and the next action. Add detail only when it changes the
  decision, and organize by goal rather than by file or work order.
- Every material claim carries a live pointer: `file:line`, a command plus its
  real output, or a URL. Mark inferred or unchecked claims as such and verify
  them before presenting them as facts. Report evidence gaps explicitly.
- After a change, run the relevant build or tests. Paste material failure output
  verbatim, or state plainly what was not run and why. A correct negative
  verdict is a result; unfinished work is called unfinished, with ranked ways
  forward and one recommendation.
- Distinguish code written, local tests passed, remote deployment, and
  hardware-validated behavior. None implies the next.
- Tighten the logic, lower the reading effort, strip AI slop from word choice.
- Break lines only at structural boundaries — paragraphs, list items, code
  blocks. A sentence stays on one line, in replies and documents alike.

### Working documents

Round-scoped working documents plus a `CHANGELOG` file.

`CHANGELOG` is the only history-bearing document: each round adds its new
changes and removes entries confirmed obsolete. Every other working document
states the **end state only**. Wording that says a thing is not done, not
needed, or not added, that narrates past revisions, or that departs from the
sentence's core meaning is a defect. Audit by reducing each sentence to its
core clause — redundant negatives surface in the skeleton.

⚠️ This governs *working* documents. It does **not** override the evidence
record: `docs/` numbered methodology docs and `results/*/decision.md` keep
retracted conclusions struck through in place, with the reason and a link to
the replacement (see "Writing documentation"). Those documents exist to record
which routes are already dead; a reader who cannot see the dead route
re-derives it. When the two rules appear to collide, ask which the document is:
a scratchpad for this round, or part of the durable record.

## Terminology — read before writing docs, commits, or comments about domains/success

`CONTEXT.md` defines precise terms and explicitly names the loose synonyms that
have already caused retracted claims (视觉域 vs 域/domain, the three distinct
成功率 measurements, 控制步/物理子步/训练步/rollout轮). If a change touches
domain gap, success rate, or step counting, read the relevant `_Avoid_` entry
in `CONTEXT.md` first and use the precise term, not the bare word.

## Priorities

When they conflict: **quality > VRAM > speed**. A slower or more memory-hungry
run that produces an auditable, correct number beats a fast one that produces a
number someone has to retract. VRAM outranks speed because an OOM costs the
whole run (a 40-task env OOMs at reset; see "Known traps"), while slowness only
costs time. Never trade correctness for either.

## Before starting a task

Skill routing is in "Methodology and skill routing" above; the listing arrives
in a `<system-reminder>` and a skill is invoked with the `Skill` tool.

The user-level skills sit in `~/.claude/skills/` — `algorithm-audit`,
`arch-design`, `citations`, `embodied-knowledge`, `engineering-quality`,
`figures`, `kinematics`, `math`, `paper-project-methodology`,
`python-engineering`, `rl-analysis`, `runtime`, `skill-composer`, `structure`,
`writing`, `demo` (on disk 2026-09-09). Treat that as the catalogue to expect,
and the session listing as the gate on what is callable now.

## Writing documentation

Docs are a **two-level structure, cross-linked in both directions**:

1. **Framework level** — an index/overview page that states scope, the
   questions it answers, and links down to each detail page.
2. **Content level** — the detail pages, each linking back up to its index and
   sideways to sibling docs it depends on or contradicts.

Every claim that rests on code must carry a **file-precise link** — the path,
and the line or symbol when the claim is about a specific site
(`pipeline/env/warp_vec_env.py#L456`), not a bare directory or module name.
A conclusion whose supporting code cannot be located in one click is not
maintainable: it survives the code it describes and becomes a stale claim
someone later acts on. When a conclusion is retracted, strike it through in
place with the reason and a link to what replaced it — never delete it, because
deleting it invites re-deriving the same wrong answer.

## The policy under test

**OpenVLA-OFT.** `pipeline/policies/openvla_oft_policy.py` is the bridge; use the
official checkpoints. TurboVLA is retired as of 2026-09-04 — its code sits in
`pipeline/legacy/turbovla/` and stays there.

The decision is one measurement, `libero_10/t0`, n=20, same env, same initial
states: TurboVLA's official `long.pth` 0/10, its domain-finetuned `step_2200`
3/20, its t0-oversampled `v2/step_2000` 7/20, **OpenVLA-OFT official 13/20**.
Oversampling did lift t0's `cpu/cpu/cpu` score from 70% to 80–100%; it did not
move the warp-side deployment gap at all.

⚠️ This also settles a question that ate a lot of time: **the pipeline was not
the cause.** A policy scoring 65–70% on t0 in the same env where TurboVLA scored
0–35% means the env, the renderer and the judge were doing their job. Do not
re-open "is it the pipeline" for t0 without new evidence that survives that
control.

⚠️ `openvla_oft_policy.build_from_cfg` takes `image_transform` with **no
default, on purpose** (`libero_rot180` / `mjwarp_hflip` / `none`). Omitting it is
what scored a first 0/20 — the same omission `make_obs_bridge`'s docstring
already records costing 0/16. State the orientation; never let it default.

## Repo layout

- `pipeline/` — the real pipeline, split by **what a module is for**, never by
  which framework it integrates with (see `CONTEXT.md`, *Where code lives*):
  `env/` (the MJWarp/MuJoCo simulation itself), `policies/` (checkpoint→env
  bridges), `assets/` (meshes, CoACD, catalogs, appearance), `corpus/`
  (training-data generation), `eval/` (scoring, gates, attribution), `probes/`
  (retained diagnostics), `meta/` (tooling about the repo), `experiments/`
  (run orchestration: launchers, evaluators, `preflight/`), `legacy/`
  (retired lines — `turbovla/`, `rlinf/`, `flow/`; see `pipeline/legacy/README.md`).
  Plus `catalogs/` (asset source-of-truth JSON), `upstream_patches/`,
  `prismatic_patches/`, `rlds_builder/`.
  ⚠️ Module names are globally unique and imports stay **flat**
  (`import warp_vec_env`) via `pipeline/_modpath.py` — see "Code style".
- `COACD_Automatical-form-main/` — a self-authored, independently packaged CLI
  subproject (`coacd_autofit`, its own `pyproject.toml`, `requires-python
  >=3.8`) for CoACD threshold-to-accuracy fitting. Treat it as a separate
  install/test unit from the rest of the repo.
- `results/` — aggregated run outputs and analysis scripts (CPU-only, no GPU
  needed).
- `docs/` — **lives on the `docs` branch, not on `main`.** Numbered
  methodology/finding docs (`NN-title.md`), `docs/adr/` for architecture
  decisions, `docs/research/` for raw evidence. Read them with
  `git show docs:docs/README.md` (or `git checkout docs -- docs/` for a working
  copy — remember to `git rm -r --cached docs/` before committing on `main`).
  Docs move on a different cadence from code; keeping them off `main` stops
  every code diff from dragging a pile of prose along, and stops stale
  conclusions from hiding inside code commits.
  **Check for an existing doc before writing a new narrative explanation of
  something already decided** — `docs/README.md` on that branch is the index,
  and its "结论时效性" table lists which conclusions are already known dead.

## Environment

- No `uv`, no `poetry`. Plain `python3 -m venv .venv` + pip.
- Two install profiles, pick the one the task needs:
  - `pipeline/requirements-assets.txt` — mesh contracts, CoACD, registry,
    catalog, CPU MuJoCo audits. No GPU.
  - `pipeline/requirements-main.txt` — everything else: the MJWarp env,
    training, evaluation, probes. Versions are pinned to what is installed on
    the GPU box, not to what pip would resolve today.
- `COACD_Automatical-form-main/` installs from its own `pyproject.toml` /
  `requirements.txt`, independent of the two above.

## Interfaces on this machine

Use only tools the current session lists; tool availability is the source of
truth and none of the capabilities below implies an API key.

- **Open web:** use the session's web-search capability for discovery
  (`WebSearch` is US-only), then open and read the promising sources. Prefer
  primary sources for technical claims.
- **Browser automation:** use the listed in-app Browser or Chrome skill when
  visible page state, interaction, or an existing signed-in session matters;
  re-inspect page state after each mutation. A Chrome-driving skill follows
  `open <url>` → `snapshot -i` for `@eN` refs → `click @e1` → re-snapshot;
  `read <url>` returns markdown without launching Chrome; search via Bing
  (`open cn.bing.com`, then `snapshot -i -u -s "#b_results"`).
- **Whole-page reading:** use an available page-reader/MCP connector when the
  complete page matters more than search snippets.
- **`curl`:** suitable for raw GitHub content and directly reachable HTML;
  unauthenticated GitHub API rate limits are not a source-quality guarantee.
- **Literature:** use the `citations` skill for arXiv/OpenAlex discovery,
  citation graphs, exact claim support, and authoritative BibTeX.

⚠️ Network reality differs by host, and this decides where a step can run:

- **The GPU box (LXC, dual 3090) sits behind a restricted egress.** `github.com`
  is unreachable from it (`curl` to `raw.githubusercontent.com` returned
  `httpcode=000` after a 10 s timeout, 2026-09-09), while PyPI and
  `hf-mirror.com` work. Clone on a host that can reach GitHub and `rsync` the
  tree over the SSH tunnel; do not plan a `git clone` there.
- **The Windows/WSL box reaches GitHub at roughly 10–25 KB/s** and reaches
  `archive.ubuntu.com` at ~740 KB/s, so the throttling is per-destination, not a
  global cap. For public release binaries a mirror such as `ghfast.top` lifts
  this to ~650 KB/s. Never route a **private** repo or a token through such a
  mirror — that hands both to an unaffiliated third party.

## Tests

- Plain `pytest`, no `pytest-xdist`/`-n`, no CI, no pre-commit at the repo
  root (only the vendored `COACD_Automatical-form-main` subproject has its own
  tooling). Run `pytest -q` on the specific files touched, not the whole tree
  blindly — many tests need a real GPU and a real LIBERO/MJWarp install.
- Tests sit next to the code they test (`pipeline/env/test_*.py`,
  `pipeline/assets/test_*.py`, …), not in a separate top-level `tests/` dir —
  the one exception is the vendored `COACD_Automatical-form-main/tests/`.
- GPU/dependency-gated tests skip explicitly and loudly — mirror this pattern
  rather than mocking hardware away:
  ```python
  pytest.importorskip("mujoco_warp")
  pytest.importorskip("libero")
  if not torch.cuda.is_available():
      pytest.skip("MJWarp needs a GPU", allow_module_level=True)
  ```
  The rationale in this codebase: mocking the GPU env would leave untested
  exactly the two things most likely to be wrong (observation keys, and
  whether success comes from the real verified predicate).
- Docstrings on tests are narrative, not just a one-liner — they explain what
  contract is being pinned and why a real (not mocked) dependency is used.
  Match that density when adding tests.

## Commits

- Chinese, terse, `类别：简短描述` (e.g. `训练：加入全局 RLinf 合同、运行器与稳定性修复`,
  `资产：闭合身份去重、碰撞审计与全集容量规划`) — match the existing `git log`
  style, not a conventional-commits template.
- Commits are authored by the repo owner alone: no `Co-Authored-By` trailer, and
  no agent identity in the author field. This house rule overrides the harness's
  default co-author convention. It is a preference rather than an upstream
  requirement — this is a private repo (see `NOTICE.md`) with no CLA/fork
  workflow, so mujoco_warp's "don't add an AI co-author" restriction is out of
  scope here either way.

## Code style

- No enforced formatter/linter at the repo root (ruff/black config exists
  only inside the vendored `COACD_Automatical-form-main`). Match the
  surrounding file's line length (observed up to ~115 cols) rather than
  wrapping to a fixed rule.
- `from __future__ import annotations` + `import _modpath; _modpath.setup()`
  is how a module reaches its siblings. Modules live in several directories but
  the import surface is flat and names are globally unique, so
  `import warp_vec_env` works from anywhere — do not write
  `from pipeline.env import ...`, and do not add a new import mechanism.
  ⚠️ A test that scans its subject's **source** must locate it with
  `_modpath.find_module()` / `all_module_files()`, never `dirname(__file__)`.
  A directory-walking scan that silently covers fewer files after a move is
  worse than one that breaks loudly — several guards did exactly that in the
  2026-09-04 split and had to be repaired.
- Entry points under `experiments/` call `_modpath.setup_remote()`, which
  resolves `$PIPELINE_ROOT` (default `/root/pipeline`) — never hard-code a
  `/root/...` path into a mainline script.

## Doc index — check here before re-deriving anything

Numbered docs are the durable record; `docs/adr/` holds architecture decisions.
**They live on the `docs` branch** — `git show docs:docs/README.md` is the index,
and it opens with a table of conclusions that are already known to be dead.
Read that table before citing any number from these. Paths below are relative to
that branch.

| Question | Doc |
|---|---|
| Why do MJWarp tasks score 0/20 while CPU scores ~100%? What has already been ruled out? | `17-MJWarp任务归零调查.md` — **read §4 first: 15 falsified hypotheses** |
| Domain-gap attribution, render MAE, the t2/t3/t8/t9 selection | `09-域差归因与裁决.md` (⚠ its render-gap direction is contradicted by 17 §4) |
| What counts as passing? Success-rate definitions | `10-验收门槛的定义.md`, plus `CONTEXT.md` for terminology |
| MJWarp/MuJoCo coexistence design | `04-mjwarp共存管线-方法与结论.md` |
| TurboVLA reproduction gates and cost | `07`, `08`, `12` |
| CoACD thresholds, assets, capacity | `02`, `03`, `06`, `14`, `16` |
| Why online RL was paused | `11-路线转向-在线RL与mjlab.md` |
| Four-suite scores, CPU-vs-MJWarp head to head, the CG solver downgrade | `18-四套成绩与求解器保真度.md` |

Handoffs in `~/Desktop/notes/HANDOFF_*.md` carry run-level state that never
made it into `docs/`.

## Known traps

**Diagnosis discipline** — the expensive lessons, in the order they cost time:

- **Reproduce with a direct-driven probe BEFORE attributing anything.** A
  probe that calls the policy and `chunk_step` directly got 75–85% on
  `libero_10/6` where the RLinf evaluation got 5%. Every hypothesis raised
  before that probe existed (rendering, contacts, solver, gripper, predicate,
  contact budget, lighting, `condim`, world coordinates, batch coupling) was
  investigated at the wrong layer and falsified. **Probe can't reproduce it ⇒
  the difference is in the driver, not the engine.**
- **Read the code, not the docstring.** `libero_model_and_inits` said "copy the
  model out"; it did an XML round trip. A research agent asserted from the
  docstring that the repo had dodged a known upstream defect, and that was
  accepted without checking. Verifying took one minute.
- **Check whether an upstream issue's fix is already in the installed version**
  before citing it as a cause. `mujoco_warp#1500` was written into memory as
  the root cause; its fix is right there in `solver.py` of the pinned 3.10.0.2.
- **A pybind enum compares equal to a numpy int but is not *in* a tuple of
  them.** From MuJoCo 3.13, `mjtJoint.__eq__` answers `False` (not
  `NotImplemented`) for a `numpy.int32`, so Python never tries the reflected
  comparison. `m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE` is still `True`
  while `m.jnt_type[jid] in (mjJNT_HINGE, mjJNT_SLIDE)` is `False` **for every
  joint** — a membership test that silently classifies the whole model as
  unsupported. It cost three separate sites: robosuite 1.4.1's
  `get_joint_qpos_addr`/`get_joint_qvel_addr` (every LIBERO env failed to
  construct) and this repo's `warp_libero_reward._articulation_spec`, where it
  turned `close`/`turnon` into "unsupported goal predicate" on t3/t8. Write
  `int(...)` on both sides. Grep for `in (mujoco.mjt` across a *multi-line*
  match — the repo's one occurrence was wrapped across three lines.
- **`mjData.qM` no longer exists.** MuJoCo 3.10 removed the legacy sparse
  ancestor-walk inertia matrix; the joint-space inertia lives only in the CSR
  `mjData.M`, and `mj_fullM` changed from `(m, dst, M)` to `(m, d, dst)`. The
  failure is loud (`AttributeError`), but it lands inside robosuite's OSC
  controller, so it reads as a robosuite bug rather than a version bump.
  Pinned by the version branch in `test_warp_torque_osc.py`.
- **n=1 outcome flips are not mechanism evidence.** 528 steps of contact-rich
  manipulation is chaotic; even changing batch size perturbs it through cuBLAS
  reduction order. Establish a noise floor first — the measured one here is
  3–7 episodes per task out of 20.
- **Proxy metrics can rank fixes backwards.** "Trajectory divergence from CPU"
  ranked `disable_nativeccd` as promising while it made the task-relevant
  object-landing error *worse*. Rank fixes by task success, not by a proxy.
- **Verify a fix with a tool that does not contain the same bug.** The first
  end-to-end check of the attribution fix carried its own copy of the
  position-slicing logic and duly reported "no change" — which would have
  discredited a correct fix. When a defect lives in a *pattern* rather than one
  call site, grep for the pattern before trusting any verification.
- **When two measurements refuse to converge, suspect they measure different
  quantities.** A probe reading the env's own `success_once` and an evaluation
  reading a mask-compacted array were aligned on world count, task count, epoch
  count, initial states, sampling and model — and still disagreed 80% vs 5%,
  because no amount of config alignment can reconcile two different quantities.

**Correctness traps that produce plausible, wrong numbers:**

- **Never attribute an episode to a task by its position in the results array.**
  `EnvWorker.env_evaluate_step` ships episode metrics through a boolean mask
  (`infos["episode"][key][newly_done]`), which drops world identity and compacts
  the array; the per-chunk pieces are then concatenated in *completion* order.
  A successful episode terminates early and a failing one runs to the step
  limit, so **every success lands before every failure** — the array is sorted by
  construction. Slicing it into contiguous per-task blocks therefore reports a
  monotonically decreasing "per-task success rate" that is a function of the plan
  order, and the plan is sorted by BDDL filename. Every per-task number this repo
  produced before 2026-08-27 was a function of filename alphabetical order;
  **totals were always right, per-task never was.** Identity must travel with the
  value: `_episode_info` emits `training_task_slot`/`world_index`, and
  `per_task_results` groups by slot and *raises* when the slot is absent rather
  than falling back to position. Pinned by
  `test_attribution_follows_the_slot_not_the_position`.
  Measured reversal (probe, n=20): t3 100%→45%, t8 100%→50%, t4 0%→40%,
  t6 0%→80%, t5 0%→95%.
- **Never build a simulation model from `get_xml()` + `from_xml_string()`.**
  The round trip drops the compiler's `inertiagrouprange`, so body inertia gets
  derived from *all* geom groups (visual meshes included) and mass inflates —
  measured 1.19× (KITCHEN) to 1.81× (LIVING_ROOM). Nothing raises; every other
  model field matches. Use `warp_vec_env.compiled_model_copy`. Pinned by
  `pipeline/env/test_libero_model_masses.py` and
  `test_no_xml_roundtrip_into_simulation.py` (the latter also carries the list
  of still-unfixed call sites).
- **Never read state back out of a robosuite env with `_get_observations()`.**
  Its observable layer caches on its own sampling schedule, and writing
  `sim.data.qpos` + `sim.forward()` does not invalidate the cache. Measured on
  `libero_10/0`: after lifting a body 0.20 m, `_get_observations()["agentview_image"]`
  changed by MAE **0.0000** while `sim.render()` changed by 0.5927; after writing
  a MJWarp qpos, `sim.data.site_xpos["gripper0_grip_site"]` agreed with MJWarp's
  proprio to five decimals while `_get_observations()["robot0_eef_pos"]` still
  reported the untouched reset pose. Nothing is None and nothing raises — the
  value is *stale*, and the resulting number looks reasonable. This cost two
  probes: a "MJWarp physics + CPU rendering" arm meant to decide whether the
  domain gap is visual fed the policy the reset frame for all 528 steps and
  scored a clean 0/10 without ever having swapped the renderer. Use
  `sim.render(camera_name=...)` and `sim.data`, and **assert the read responded
  to the write**. Pinned by `pipeline/env/test_cpu_observations_are_not_stale.py`.

- **A per-worker cursor is not a fleet-wide sweep.** Fixing
  `WarpVecEnv.reset`'s ordered sweep to advance a cursor made *one* worker visit
  distinct states — and left every other worker visiting the same ones, because
  each RLinf rank builds its own env with its own cursor at zero. The
  2026-08-27 four-suite evaluation therefore reported 20 episodes per task that
  were 10 states run twice, and 400 per suite that were 100 states run four
  times (2 ranks × 2 passes). Point estimates survive; the Wilson intervals
  printed beside them do not. `sweep_offset`/`sweep_stride` shard the bank using
  the identity RLinf already supplies (`seed_offset` is a unique global worker
  index, `total_num_processes` the worker count). Verify by **fingerprinting the
  qpos after each reset and counting distinct states** — reading the cursor back,
  or grepping for the parameter, both pass while the runtime still overlaps.
  Pinned by `pipeline/env/test_ordered_reset_sweep.py`.

- **A config key that nothing reads is worse than a missing one.**
  `use_fixed_reset_state_ids` / `use_ordered_reset_state_ids` were written into
  every generated env config and read by no one, so evaluations drew *random*
  initial states while their manifests described a fixed ordered sweep — which
  also made the "paired with the CPU comparator on the same initial states"
  claim false. Same shape: RLinf's eval branch derives `do_sample` from
  `temperature_eval` and never reads `do_sample`, so runs sampled while
  recording `"do_sample": false`. **Assert that the effective value equals the
  requested one**; see `pipeline/legacy/rlinf/test_eval_protocol_integrity.py`.
- **`simplify_quadric_decimation(face_count=N)` returns a BIGGER mesh when it
  cannot reach N, silently.** On a high-genus surface (a voxel remesh of a
  generated asset, Euler 4127) it stalled at 40491 faces and returned that same
  mesh for a 20000 target and a 5000 target alike -- no error, no warning. It
  was caught only because two sweep rows came out byte-identical; otherwise the
  second would have been recorded as "the 5000-face result". Read the achieved
  face count back and assert it, the way the repo already insists for effective
  config values. See `results/gen2sim2real_s1/w5-*-decimation/decision.md`.
  The same round first concluded that quadric decimation inherently tears a
  high-genus surface open -- and that was wrong: `pymeshlab` runs the SAME
  algorithm with `preservetopology=True` and keeps every target watertight with
  the Euler number unchanged. The defect was a missing option, not a property
  of the method. A tool without the switch you need is not evidence about the
  method; survey the tools before concluding about the algorithm.
- **MuJoCo reads `euler` in DEGREES unless the model says otherwise.** The grasp
  sweep wrote `euler="0 0 {yaw}"` with `yaw = math.radians(az)` and declared no
  `<compiler angle="radian"/>`, so its six azimuths turned the hand by 0.00,
  0.52, 1.05, 1.57, 2.09 and 2.62 degrees -- every pose approached from within
  2.6 deg of world +x, while the gripper opening WAS computed along the
  requested azimuth and so belonged to a direction the fingers never took. The
  bug is invisible in the XML and obvious in the compiled model: read
  `data.xmat[body]` and check where the axis actually points, never trust the
  string you formatted. Fixing it moved A04 from 8/18 to 5/18 and A07 from
  12/18 to 9/18. See `results/gen2sim2real_s1/w4e-*/decision.md`.
- **`condim` defaults to 3, which discards the torsional and rolling friction
  the geom declares.** Every geom in the grasp scene carried
  `friction="1.2 0.02 0.002"` and only the first number was ever used. Setting
  `condim="4"` did NOT rescue the asset it was hypothesised to (A01 stayed
  0/18), so this is a config-key-nothing-reads defect, not an explanation --
  but a declared coefficient that the solver ignores is exactly the class of
  trap this list exists for. Also: `<flag multiccd="enable"/>` is silently
  accepted by MuJoCo 3.13 while `mjENBL_MULTICCD` no longer exists in
  `mjtEnableBit`, and `opt.enableflags` stays 0.
- **A geometric statistic is a claim about the statistic until its controls
  pass.** w1c reported A07's collision hull as 12.8 mm NARROWER than its
  visual surface at the bowl rim and read it as a physics/appearance mismatch.
  The rule measured the spread of **vertices** inside a height band: the mesh
  has 127566 of them there, a convex hull has tens, and a convex
  cross-section is widest on an edge, not at a vertex. Measured as a true
  cross-section the hull is **+2.4 mm wider**; measured as "is any surface
  point outside every hull", **0.00% is outside**. Before a geometric number
  is allowed to mean anything, run the controls that must fail: shrink the
  hulls 5% (must report protrusion) and keep only one (must report most of
  the surface outside). See `results/gen2sim2real_s1/w4d-*/decision.md`.
- **A low percentile of near-axis vertices finds the UNDERSIDE, not the cavity
  floor.** Anything open at the top has its base near the axis too. On A07 that
  put the "inner floor" 7.0 mm low, and `cavity_depth_error` fed with it reports
  **+6.81 mm of error against the exact visual mesh** at a 3.3 mm tolerance --
  every decomposition fails, a perfect one included. A high percentile does not
  fix it either: a flaring wall puts near-axis vertices at height ~r, so the
  answer tracks the neighbourhood radius. Use `cavity_floor_z()`, which casts
  the axis ray and takes the highest hit.
- **The ordered sweep is exact; `settle()` is not.** Fingerprinting the qpos
  after each reset separates two layers that otherwise read as one. The bank
  state `reset` writes is byte-identical across processes and across GPUs
  (measured: five episodes, two cards, same sha256, qvel exactly zero). The qpos
  **after** `settle()` is not — two runs of the same arm on the same card differ
  by up to 0.053 L2, more than two different cards do. So two arms of an A/B may
  be said to sweep the same bank entries, and may **not** be said to start from
  identical conditions; a 0.03 rad coordinate difference is plenty for 288 steps
  of contact-rich manipulation to amplify. Episode identity is established by
  nearest neighbour, and that margin narrows as N grows (1.7x at N=5, 1.34x at
  N=20) because bank states crowd together while the settle perturbation does
  not shrink — past some N the assignment stops being unique. Pinning a larger N
  means both arms loading one shared post-settle qpos instead of each settling.
  Measured by `w3_probe_reset.py`, re-checked against the run artifacts by
  `check_pairing.py`; see
  `results/gen2sim2real_s1/w3-20260914T140000Z-e267c9f-closed-loop/decision.md` §3.
- Physics NaNs in residual-PPO training have traced to MJWarp physics
  divergence (`qpos`/`qvel` non-finite), not the bootstrap-value row an
  earlier framing assumed — see `~/Desktop/notes/HANDOFF_rlinf_nan_2026-08-18.md`
  before re-deriving this from logs alone.
- Render fidelity does **not** explain MJWarp task failure: measured
  r(per-task render MAE, successes) = **+0.923** — the four highest-MAE tasks
  are the four that pass. `docs/09`'s domain-gap framing predicts the opposite.

**Operational traps:**

- **Never overwrite a shell script while it is executing.** bash reads scripts
  by byte offset as it runs; editing `run_suite_eval.sh` mid-run made the final
  suite exit `rc=2` after its evaluation had actually completed. Sync code only
  between runs.
- **`pgrep -f` matches the shell that issued the command**, and the `[p]attern`
  bracket trick does not save a wrapper whose own command line contains the
  literal path. A self-matching wait loop can block forever.
- **Size GPU probes before launching them.** A 40-task MJWarp env OOMs: model
  construction is only 1.53 GiB but `reset()` builds one render context per
  distinct model at ~0.87 GiB (8 tasks 7.18 GiB, 20 tasks 17.26 GiB, 40 OOM).
  A 20-world 10-task probe alongside a running evaluation pushed a card to 96%
  and hung. Four-suite work must be split per suite.
- `cluster.component_placement: all` lets Ray claim every GPU;
  `CUDA_VISIBLE_DEVICES` does not constrain it. Use an explicit resource rank
  (e.g. `"0"`) to pin a single rank.
- **The box's non-login shells have no `conda` on PATH** (`/root/miniconda3/bin`).
  A `nohup bash script.sh` that says `conda activate` fails silently and the
  `pip install` after it lands in the system Python. Scripts must
  `source /root/miniconda3/etc/profile.d/conda.sh` first.
- **Long pip connections from the box are throttled to ~0.55 MB/s** (tuna and
  aliyun alike) while a fresh curl gets 2–4 MB/s; a torch install takes over an
  hour. Clone an env that already has the torch you need
  (`conda create --clone appearance`, 35 s) and pip only the small packages.
- **A LIBERO asset MJCF compiled on its own does NOT have the mass the scene
  simulates.** The visual mesh geom carries `density="100"` and robosuite gives
  visual copies no mass, so the standalone compile counts it once more: 2.00x
  for a box, 7.33x for a mug, 8.21x for a thin bowl -- the ratio is the visual
  mesh's volume against the collision primitives', not a constant. Use
  `assets/libero_asset_mass.simulated_mass_kg`, which reproduces the scene mass
  for 20/20 assets. Three shipped packages recorded the wrong one and the grasp
  harness reads mass straight out of the package MJCF.
- **The grasp sweep's n/18 is not comparable across MuJoCo versions.** The same
  package and harness give A01/A04/A07 = 0/1/12 under 3.9 and 0/4/7 under 3.13,
  five cells out of eighteen. Always quote the MuJoCo version with an n/18.
- **Two processes writing one batch stage file clobber each other.** Each held
  its own view of the file and rewrote it whole, so the half that finished
  second erased the other's rows -- fourteen fits on disk, seven in the ledger.
  Merge on every save so the unit of overwrite is one asset. When artifacts are
  on disk and only the ledger is missing, rebuild the ledger from the artifacts
  instead of re-running the GPU.
- **Read an MJCF with an XML parser, not a regex.** `bbq_sauce.xml` shows two
  `<mesh>` elements with the same name and different scales to `grep`; the first
  is inside an XML comment, and MuJoCo compiles the second.
