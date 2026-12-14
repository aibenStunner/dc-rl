# dc-rl tests

Upstream SustainDC shipped with no tests. This suite is being built up
alongside the thesis's adaptation of it (Hydro-Québec tariffs, PV, demand
charges, LP cross-checks).

## Running

```bash
PY=~/.pyenv/versions/3.10.14/envs/thesis-dcrl/bin/python

$PY tests/run_all.py                  # whole suite
$PY tests/run_all.py price            # only modules matching "price"
$PY tests/test_hydro_quebec_pricing.py  # one module directly
$PY tests/test_pricing_integration.py  # SustainDC pricing path
```

**Use the `thesis-dcrl` interpreter, not bare `python3`** — bare `python3` is
pyenv 3.11 and has no `gymnasium`. `test_flat_pricing.py` uses only the pricing package, but
`test_observation_layout.py` and `test_pricing_integration.py` build a real
`SustainDC` and need the full dependency stack.

No pytest required — it is not a dependency of this repo and is not
installed in the `thesis-dcrl` env. Tests are plain `test_*` functions
collected by `tests/_harness.py`. `pytest tests/` also works if you ever
install it (`tests/conftest.py` handles the import path).

## Optional W&B tracking

The default training path remains local TensorBoard plus run-directory outputs
and does not import W&B at runtime. W&B is installed with the normal
`requirements.txt` environment, then use `--wandb --wandb-mode offline` to write a local offline W&B run beside the
normal result files, or `--wandb --wandb-mode online` only after configuring
W&B authentication outside this repository. Never put credentials in YAML or
saved experiment configuration.

## Adding a test module

Create `tests/test_<thing>.py`:

```python
import sys
from pathlib import Path

# repo root on sys.path -- running this file directly puts tests/ there, not the root
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests._harness import run_module_tests
from utils.thing_under_test import Thing


def test_something_specific():
    assert Thing().value == 42


if __name__ == "__main__":
    sys.exit(1 if run_module_tests(globals()) else 0)
```

`run_all.py` picks it up automatically — no registration needed.

Conventions worth keeping:
- **Pin source figures in their own test.** `test_hydro_quebec_pricing.py`
  locks the cited tariff figures from `data/Pricing/hydro_quebec_2026.yaml`.
- **Hand-compute expected values** where arithmetic is the behavior under test,
  rather than asserting against current implementation output.
- **Use manager-level tests for billing state.** `PriceManager` owns shared
  billing-period energy and validation/rollback; individual models should be
  tested for their own tariff or schedule rules.

## Current modules

| Module | Covers |
|---|---|
| `test_pricing_contracts.py` | Public pricing dataclasses, immutable forecasts, and plugin protocol signatures |
| `test_pricing_loader.py` | Strict nested config, YAML validation, built-in registry, and import-path plugins |
| `test_flat_pricing.py` | Constant energy pricing |
| `test_time_of_use_pricing.py` | 24-hour schedules and midnight forecast wrapping |
| `test_time_series_pricing.py` | CSV prices, zero-order hold, source intervals, and series wrapping |
| `test_hydro_quebec_pricing.py` | Hydro-Québec Rate M, Rate L, pending data-centre scenario, and tariff validation |
| `test_pricing_manager.py` | Manager lifecycle, state/carry transactions, and standardized outputs |
| `test_pricing_integration.py` | Nested pricing config through a real `SustainDC` reset/step |
| `test_observation_layout.py` | Observation vector and shared-critic layout stability |
| `test_battery_efficiency.py` | Efficiency-aware bus/cell flows, round-trip energy, grid meter identity, initial SoC reset, throughput degradation reporting, and battery config propagation |
| `test_team_tariff_reward.py` | Experiment 1 shared tariff components, targeted safeguards, configuration validation, and legacy reward preservation |
| `test_harl_reward_delivery.py` | EP reward-contract rejection, FP per-agent return preservation, per-agent completed-return aliases, and FP critic agent identity |
| `test_tracking.py` | Optional W&B configuration, lazy disabled path, dual-writer mirroring, lifecycle cleanup, artifacts, and YAML defaults |
| `test_sustaindc_metrics.py` | Facility-level tariff/reward/PV/SLA/thermal aggregation, cadence, evaluation summaries, and full trace CSVs |
| `test_pv_manager.py` | pvlib Montréal EPW parsing, fixed-tilt AC production, capacity scaling, hourly-to-quarter-hour energy conservation, and PV/grid meter balance |

## Thesis training pipeline tests

The thesis training pipeline, `train_pipeline.py` and the `pipeline/` package, has its own modules. The pipeline itself is described in the README section "Thesis training pipeline" and in `sphinx/usage/pipeline.rst`.

```bash
PY=~/.pyenv/versions/3.10.14/envs/thesis-dcrl/bin/python

$PY tests/run_all.py pipeline            # every module whose name contains "pipeline"
$PY tests/test_train_pipeline_cli.py     # one module directly
$PY tests/run_all.py validation_mixin    # the mixin module, whose name has no "pipeline"
```

`run_all.py` takes one substring, so the first line runs the twenty `test_pipeline_*.py` modules and `test_train_pipeline_cli.py`. The off-policy port, the three-bin adapter, the validation random-stream check and the water-cooled plant have modules whose names do not contain `pipeline`, so that line does not run them, see "Modules outside `run_all.py pipeline`". Some modules are slow because they build real simulators. By their own docstrings, `test_pipeline_env.py` takes several minutes on the Mac, `test_pipeline_gates.py` takes several minutes, and `test_pipeline_dispatch.py` holds what its docstring calls the slowest Mac test in the pipeline plan.

| Module | Covers |
|---|---|
| `test_pipeline_config.py` | The pipeline config and its two yamls: stage names, learners and order, every refusal of a malformed config, the budgets, warm-up, learning rates and partners of each stage kind for every algorithm, validation months at seed 102 whatever the training seed, no generated config naming the held-out trace, the smoke budgets, the continuous-adapter refusal, and the source digests. The environment yaml is pinned against the A10 C1 and C2 yamls key by key. |
| `test_pipeline_console.py` | The terminal formats, the cents to dollars display rule, the print cadence of the progress block, log timestamps with no ANSI codes, and the reading of one seed's progress from its log and its latest validation report. |
| `test_pipeline_dispatch.py` | The dispatch of the `pipeline_lockstep` block into the environment builders: battery position among the learners, the train and eval builders, the refusal of render, and fixed-month validation of a pipeline block. |
| `test_pipeline_env.py` | The two-simulator wrapper: exactly zero reward at every learner set's reference actions, actor and critic widths, the partner rules against the in-simulator rule, the seeded month draw, the `begin_step` contract and every refusal of the block. |
| `test_pipeline_final.py` | The final stage: held-out set before the viewed set and only after the held-out trace's SHA-256 matches `run.json`, the arm list, a written record never scored again, the refusals, the crosscheck of the rule arms, and a smoke rehearsal that writes no test-month figure. |
| `test_pipeline_gates.py` | The prior gate and the transfer gate: each month check, fail-closed behaviour, the SHA-256 pins of the seed configs, the twin check, and the rule that eligibility of the frozen set is recorded and never gates. |
| `test_pipeline_launcher.py` | Seed launch, watching, interrupt handling, the clean-exit judgement, setting an unclean seed folder aside, and the month scorer. No test trains or simulates. |
| `test_pipeline_lineage.py` | The carry rule and the lineage fold: the default chain, a chain whose middle stage passes its actors through, the break and missing-record refusals, and the actor-file check. |
| `test_pipeline_offpolicy_stages.py` | The pair and joint stages for hasac and had3qn. hasac's warm-up records against had3qn's one record before its first update, so a pair or joint stage has ten candidates for hasac and twelve for had3qn. The warm-up check passing correct records and stopping on a wrong figure, a missing event or an extra event, and `clean_exit` reading each algorithm's own last candidate event. Nothing trains. |
| `test_pipeline_pair_stages.py` | The three chained pair stages: both carry paths, a replay mismatch stops, only named actors load, the order follows `pair_order`, `--from-stage` refuses without lineage, and the warm-up check. |
| `test_pipeline_partner_rules.py` | The noop actions, the cooling setpoint-tracking rule against its frozen cases, and the greedy battery rule against the original it was ported from. |
| `test_pipeline_port_algos.py` | hasac and had3qn through the pipeline (Task 22a). A real run and a smoke run accept the port group, and the opt-in group with `--allow-continuous-adapter`. The smoke-only schedule keys `train.train_interval` and `train.warmup_steps`, worked out independently of `seed_config` from the runner's own loop. `eval.use_eval` false in the hasac and had3qn seed configs. The console reading the off-policy runner's validation line. |
| `test_pipeline_records.py` | Write-once records, crash behaviour, the run lock's live, stale and other-host paths, tamper detection, and the manifest. |
| `test_pipeline_report.py` | The report and `compare`: the held-out and previously viewed sections kept apart, the style rules, money formatted from cents, the pair chain section, and a report that writes nothing while it is built. |
| `test_pipeline_selection.py` | Within-run and across-seed selection, the prior bar, criteria a to c, the warm-up check and replay. Two tests reproduce the locked A10 C1 and C2 selections from the read-only copies. |
| `test_pipeline_smoke_criteria.py` | Smoke fix S2: criteria a to c are relaxed in a smoke run through one function that every reader uses, the criteria note reaches the records' overrides, and a real run is judged as before. |
| `test_pipeline_smoke_mode.py` | Smoke fix S1: the five `require_zero_*` validation gates are off in a smoke run and on in a real run, strict eligibility is untouched, a smoke run implies `--continue-on-unready-prior`, and the resume command repeats that flag only when it was typed. |
| `test_pipeline_stages.py` | The baselines, the prior stages and the joint stage: skip when records verify, stop when an input changed, an unready prior, `--priors-from`, and a record written but never registered. |
| `test_pipeline_tracking.py` | W&B and TensorBoard side of the pipeline: a disabled tracker never imports W&B, a W&B failure never stops a run, chart names, and that no credential reaches a config or the console. |
| `test_pipeline_wandb_host.py` | The W&B login check: the host in `WANDB_BASE_URL` or in a W&B settings file is the only host that counts, and with none configured an entry for either default host, `api.wandb.ai` or `api.forge.coreweave.com`, counts. Nothing imports wandb or reads the real `~/.netrc`. |
| `test_train_pipeline_cli.py` | The command line and preflight: the run lock, `run.json`, `--dry-run` and `status` writing nothing, the lineage refusal line, the locked-record re-check before the report, a bare rerun resuming the unfinished run of the same config and kind, a finished run not being resumed, `--new-run` starting a fresh run and conflicting with `--run-id`, a real run accepting the ready and port groups, and the opt-in four only with `--allow-continuous-adapter` (the test's name, `test_real_runs_accept_only_the_ready_algorithms`, is older than the port), and a full run on the canned rig. |
| `test_validation_mixin.py` | Fixed-month validation shared by the runner families, against a golden recorded on the runner code before the methods moved. |

How the stage, final, report and command-line tests are built. Their rig is a canned trainer around `tests/fixtures/pipeline/fake_train.py`, a canned scorer and stubs for the two gates, so nothing trains, simulates or needs W&B in them. Their run folders sit under `results/pipeline-smoke/`, which is gitignored, and each test removes its own folder. No test opens the real held-out trace. The tests that need one use a stand-in file of the configured name in a temporary folder, and the command-line and final-stage tests run under a watcher that raises before the real file could be opened.

The fixtures are in `tests/fixtures/pipeline/`. They are read-only copies from the lab of the five locked A10 records and the per-event validation reports they cite. `SOURCES.json` lists the SHA-256 of every copy, and a copy that does not hash to its entry has been edited. `tests/fixtures/pipeline/README.md` says how they were made.

### Modules outside `run_all.py pipeline`

These modules belong to the pipeline's algorithms and the water-cooled plant, and their names do not contain `pipeline`. `test_validation_mixin.py`, in the table above, is outside too. Run them by name, with one substring each or directly:

```bash
PY=~/.pyenv/versions/3.10.14/envs/thesis-dcrl/bin/python

$PY tests/run_all.py off_policy           # test_off_policy_current_timing, _gate_scorer and _validation
$PY tests/run_all.py continuous_adapter   # test_continuous_adapter
$PY tests/run_all.py validation_          # test_validation_mixin and test_validation_rng_isolation
$PY tests/run_all.py water_cooled         # test_water_cooled_plant
$PY tests/test_water_cooled_plant.py      # one module directly, as for any module
```

| Module | Covers |
|---|---|
| `test_off_policy_current_timing.py` | Current battery timing in the off-policy runners. The battery decides on `begin_step`'s observation, the replay buffer holds that observation, a transition enters the buffer one interval late, previous timing is untouched, and the render path raises `NotImplementedError`. Most tests run a real hasac or had3qn runner on a strict stand-in for the pipeline environment. |
| `test_off_policy_gate_scorer.py` | The transfer gate and the month scorer drive hasac and had3qn actors by the runner's own rule, so the $1 check between a run's warm-up record and the gate's frozen figures means something. One slow test scores a whole real February, through the gate's job, the runner and the scorer, and requires the bills to agree exactly. |
| `test_off_policy_validation.py` | Fixed-month validation, warm start and warm-up for hasac and had3qn, and the two fixes under `state_type: FP`. Runs train in a fresh interpreter, so it is slow. |
| `test_continuous_adapter.py` | Task 23: the three-bin adapter. The environment gives each learner `Box(-1, 1, (1,))` and quantizes with `three_bin`, a NaN raises, `seed_config` and the command line accept haddpg, hatd3, maddpg and matd3 only with `--allow-continuous-adapter`, validation plays `ThreeBinActor`, and the warm-up holds the actors. |
| `test_validation_rng_isolation.py` | Fixed-month validation leaves every training random stream as it found it. A tiny real HAPPO job runs in a fresh interpreter. |
| `test_water_cooled_plant.py` | The water-cooled plant switch (`cooling_plant.heat_rejection`). The default plant byte-identical to a recorded copy, the water balance, the economizer, the condenser pumps and the circulating flow in every mode, the resolver, sizing and WUE. Expected values are recomputed from the sources report, not from the implementation's constants. Slow, because the byte-identity test runs a real January and ten July days. Its helper is `tests/_plant_month.py` and its fixture is in `tests/fixtures/water_cooled_plant/`. |
| `test_sourced_cooling_plant.py` | The sourced air-cooled plant (`cooling_plant.model: sourced`), recomputed from the published coefficients. |

### The smoke rehearsal

The unit tests prove the parts. The smoke rehearsal proves the chain on the lab, and it has passed for happo. The command, run from the dc-rl folder with the `energydc` interpreter, is:

```bash
python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --smoke
```

What the implementation plan expects of it: every stage completes, the three pair stages included, `<algo>/report.md` exists and has a Pair chain section, and searching the smoke run directory for the held-out trace's file name, the value of `traces.heldout` in the config, lists only `run.json`. The kill and resume rehearsal starts a second smoke run with `--run-id smoke-killtest`, sends Ctrl-C while `status` shows `pair-workload-cooling` training, reruns the same command, and expects it to resume with the aborted seeds in `seed-N.aborted-*` folders and every record verified.

What the lab showed, 2026-12-11 to 13, from the implementation ledger. The third happo smoke run, run id `20261211-201333-2463e82f`, exited 0 in 2 h 42 min. Every stage completed, the three pair stages and the joint stage each took a trained winner forward, and every replay was exact. The kill and resume rehearsal did what was expected: after the Ctrl-C every registered record verified, the same command resumed, moved the three interrupted seeds to `seed-N.aborted-*`, and finished with exit code 0. The held-out file name search listed only `run.json` on the second happo smoke run. Smoke runs of hasac (6.6 h), had3qn (7.6 h) and maddpg (7.3 h) also exited 0 with every replay exact. haddpg, hatd3 and matd3 had no lab smoke run. matd3 trains in the same runner class as maddpg, `OffPolicyMARunner`, but haddpg and hatd3 train in `OffPolicyHARunner`, which no lab smoke has run with the adapter or on the GPU. `test_continuous_adapter.py` covers all four on the Mac: a tiny real pair run of each validates February at the warm-up record and again as a candidate and replays the candidate exactly, and an instrumented joint run of each checks the critic-only warm-up. Only maddpg's frozen pair is also scored through the validator, the gate and the scorer child.

A smoke run is not a small real run. It turns the five `require_zero_*` validation gates off, relaxes criteria a to c of the pair and joint stages, and carries a prior that misses its bar forward, so its tables can show Eligible yes for an arm that clamped. The README section "Smoke" and the page `sphinx/usage/pipeline.rst` say so.

## Metric cadence

`train/update/*` contains optimizer information; `train/rollout/*` contains one
HARL collection window and is **not** necessarily a 30-day physical episode;
`eval/episode/*` is emitted only for a naturally completed SustainDC evaluation
episode; and `eval/aggregate/*` summarizes completed evaluation episodes. Full
15-minute evaluation traces are stored as local CSVs and can be optional W&B
artifacts. The tariff/reward decomposition always uses one merged facility
record per environment step, never one copy per agent.

Experiment 1 uses independent 30-day episode accounting for training and initial evaluation. It is not a contiguous headline utility-bill reconstruction.
