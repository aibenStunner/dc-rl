# SustainDC (DCRL-Green) - Benchmarking for Sustainable Data Center Control

## Table of Contents
1. [Introduction](#introduction)
2. [Features](#features)
3. [Installation](#installation)
4. [Quick Start Guide](#quick-start-guide)
5. [Thesis training pipeline](#thesis-training-pipeline)
6. [Environment Details](#environment-details)
7. [Customization](#customization)
8. [Benchmarking Algorithms](#benchmarking-algorithms)
9. [Evaluation Metrics](#evaluation-metrics)
10. [Dashboard](#dashboard)
11. [Contributing](#contributing)
12. [Contact](#contact)
13. [Star History](#star-history)
14. [License](#license)
15. [Citation](#citation)

## Disclaimer

This work builds on our previous research and extends the methodologies and insights gained from our previous work. The original code, referred to as DCRL-Green, can be found in the legacy branch of this repository. For users looking for the original implementation, please visit the [legacy branch](https://github.com/HewlettPackard/dc-rl/tree/legacy). The current repository, **SustainDC**, represents an advanced iteration of DCRL-Green, incorporating enhanced features and improved benchmarking capabilities. This evolution reflects our ongoing commitment to advancing sustainable data center control. Consequently, the repository name remains dc-rl to maintain continuity with our previous work.


## Introduction
**SustainDC** is a set of Python environments for benchmarking multi-agent reinforcement learning (MARL) algorithms in data centers (DC). It focuses on sustainable DC operations, including workload scheduling, cooling optimization, and auxiliary battery management. This repository contains the code and datasets for the paper **SustainDC: Benchmarking for Sustainable Data Center Control**.

> This codebase is for the paper: [SustainDC: Benchmarking for Sustainable Data Center Control](https://openreview.net/pdf?id=UYgE9IfQIV), which is under review for the NeurIPS 2024 Datasets and Benchmarks Track.



<p align="center">
  <img src="media/SustainDC.png" alt="SustainDC" width="1000">
</p>

### Documentation and Installation
Refer to the [docs](https://hewlettpackard.github.io/dc-rl/) for broader documentation of **SustainDC**.

## Features
- **Highly Customizable Environments:** Allows users to define and modify various aspects of DC operations, including server configurations, cooling systems, and workload traces.
- **Multi-Agent Support:** Enables the testing of MARL controllers with both homogeneous and heterogeneous agents, facilitating the study of collaborative and competitive strategies in DC management.
- **Gymnasium Integration:** Environments are wrapped in the Gymnasium `Env` class, making it easy to benchmark different control strategies using standard reinforcement learning libraries.
- **Realistic External Variables:** Incorporates real-world data such as weather conditions, carbon intensity, and workload traces to simulate the dynamic and complex nature of DC operations.
- **Collaborative Reward Mechanisms:** Supports the design of custom reward structures to promote collaborative optimization across different DC components.
- **Benchmarking Suite:** Includes scripts and tools for evaluating the performance of various MARL algorithms, providing insights into their effectiveness in reducing energy consumption and carbon emissions.

<p align="center">
  <img src="media/RLloop.png" alt="RL Loop" width="500">
</p>


## Installation
### Prerequisites
- Python 3.10+
- Conda (for creating virtual environments)
- Dependencies listed in `requirements.txt`

### Steps
1. Clone the repository:
    ```bash
    git clone https://github.com/HewlettPackard/dc-rl.git sustaindc
    ```
    
2. Navigate to the repository directory:
    ```bash
    cd sustaindc
    ```

3. Create a new Conda environment with Python 3.10:
    ```bash
    conda create --name sustaindc python=3.10
    ```
    
4. Activate the newly created environment:

    ```bash
    conda activate sustaindc
    ```
    
5. Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```


## Quick Start Guide
1. **Setup Configuration:**
   Customize the `dc_config.json` file to specify your DC environment settings.

2. **Environment Configuration:**
   The main environment for wrapping the environments is `sustaindc_env.py`, which reads configurations from `env_config` and manages the external variables using managers for weather, carbon intensity, and workload. 

3. **Train Example:**
   Specify `location` inside `harl.config.envs_cfgs.sustaindc.yaml`. Specify other algorithm hyperparameteres in `harl.config.algos_cfgs.<algorith>.yaml`.
   
   ```bash
   python train_sustaindc.py --algo happo --exp_name happo 
   ```

4. **Monitor training with TensorBoard (default)**
   ```bash
   tensorboard --logdir /results/sustaindc/<location>/happo
   ```

   Optional W&B tracking preserves TensorBoard and local run files. It is
   installed with the normal requirements, then use `--wandb --wandb-mode offline`
   for a local syncable run or
   `--wandb --wandb-mode online` after configuring W&B authentication. W&B is
   disabled by default and credentials must not be added to configuration files.

5. **Evaluation Example:**
   
   ```bash
   python eval_sustaindc.py
   ```
   The results are stored in the `SAVE_EVAL`(can be configured inside `eval_harl.py` with other parameters like choice of `checkpoint`, `location`, `run` etc) folder.

## Thesis training pipeline

`train_pipeline.py` produces the thesis results from one command. It trains the workload, cooling and battery agents on their own, trains them two at a time in a chain, trains all three together, scores the outcome once on test months the agents never trained on, and writes a report. Every training stage keeps the checks the hand-run A8, A9 and A10 stages used: a gate before training, three seeds, a selection rule and an exact replay of every winner. A run that stops can be resumed, and nothing already written is overwritten.

This section is the short guide. The full reference, with every config key, the gates, the selection rules and troubleshooting, is `sphinx/usage/pipeline.rst`. The tests are described in `tests/README.md`.

**Where it stands.** All ten algorithms run through the pipeline. The four on-policy algorithms, happo, hatrpo, haa2c and mappo, are the ready group. hasac and had3qn run through the ported off-policy runner, and haddpg, hatd3, maddpg and matd3 run behind `--allow-continuous-adapter`, see [The ablation](#the-ablation). Lab evidence, 2026-12-11 to 13: the HAPPO smoke run passed end to end in 2 h 42 min, the kill and resume rehearsal passed, and the real HAPPO run started on 2026-12-12. Smoke runs also passed for hasac (6.6 h), had3qn (7.6 h) and maddpg (7.3 h, the first run through the adapter and the first that trained on the GPU). haddpg, hatd3 and matd3 had no lab smoke run. matd3 trains in the same runner class as maddpg, `OffPolicyMARunner`, but haddpg and hatd3 train in `OffPolicyHARunner`, which no lab smoke has run with the adapter or on the GPU. The Mac tests in `tests/test_continuous_adapter.py` cover all four, through their real runners.

### What a run does

1. `preflight` checks the machine, the data files, the W&B login and the locked records, and freezes the inputs of the run.
2. `baselines` scores all-noop, all-rule and each reference pairing.
3. Three prior stages train one agent each. The other two agents follow a simple rule, or do nothing, as the config says. No prior trains beside another trained prior.
4. Three pair stages train two agents together while the third agent is a rule or noop partner. They run one after another as a chain.
5. The `joint` stage trains all three agents together, starting from where the chain ends.
6. The `final` stage scores the surviving arms on the test months, once.
7. The `report` stage writes `report.md`.

Each learner earns the step reward of the run it acts in, less the step reward of a twin run where every learner holds its reference action. A reward of zero therefore means no better than doing nothing.

### The stage graph

```text
preflight               checks the machine, the data, the W&B login and the locked records
baselines               scores all-noop, all-rule and each reference pairing
prior-workload          gate, seeds 1 to 3, selection
prior-cooling           gate, seeds 1 to 3, selection
prior-battery           gate, seeds 1 to 3, selection
pair-workload-battery   starts from: workload prior, battery prior       leaves: workload v1, battery v1
pair-workload-cooling   starts from: workload v1, cooling prior          leaves: workload v2, cooling v1
pair-cooling-battery    starts from: cooling v1, battery v1              leaves: cooling v2, battery v2
joint                   starts from: workload v2, cooling v2, battery v2
final                   the held-out trace first, then the previously viewed months, once each
report                  report.md for the algorithm
```

Each pair stage starts from the latest version of both of its agents. When the stage's headline meets its criteria, both of its actors go forward, from the same seed and the same validation event. When no winner meets them, the incoming pair goes forward unchanged and the chain continues. Every agent trains in two pair stages, and the joint stage is where all three trained agents first meet. The names above follow the shipped `pair_order` in `harl/configs/pipeline/thesis.yaml`. Changing that list changes the order of the chain.

### Run it

```bash
python train_pipeline.py --config harl/configs/pipeline/thesis.yaml
```

With no `--algo` the algorithm is happo. Run every command from the dc-rl folder. On the lab, `python` must be the `energydc` environment's interpreter. The pipeline refuses to start a real run on a machine with fewer CPUs than the config's rollout threads, so the real run belongs on the lab. The design spec estimates about 5 days per algorithm there, from the pace of the earlier A10 stages. That figure is an estimate, and the orchestrator prints the measured minutes per update and an ETA for each seed.

Look at the plan before starting. A dry run prints the stage plan and every seed config the stages would write, and it writes nothing:

```bash
python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --dry-run
```

### Run it on the lab, in tmux

A real run takes days, so run it inside tmux. Start one tmux session per run and run `wandb login` once with your own account before the first online run. Naming the run is optional, and it makes the run easy to find again:

```bash
tmux new -s pipeline
wandb login
python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --run-id <run-id>
```

Detach with `Ctrl-b d` and come back with `tmux attach -t pipeline`. A run id is one folder name that starts with a letter or digit and holds only letters, digits, dots, dashes and underscores. Without `--run-id` a new run gets an id made from the time and the config, printed in the first banner.

W&B is a side channel. The pipeline never stores or prints your key, and preflight only checks that a login exists. A W&B failure never changes training or any local file. In the default online mode, preflight stops with the text ``run `wandb login` on the lab`` when no login is found. A login counts when `WANDB_API_KEY` is set, or when `~/.netrc` has an entry for the host W&B is configured for: the host of `WANDB_BASE_URL`, else the `base_url` in W&B's settings file (`$WANDB_CONFIG_DIR/settings`, by default `~/.config/wandb/settings`, then the working directory's `wandb/settings`). With no configured host, an entry for either default host counts, `api.wandb.ai` or `api.forge.coreweave.com`. `--wandb-mode offline` writes local W&B runs that you can sync later. `--wandb-mode disabled` never imports W&B, and TensorBoard and every local output stay complete.

To watch a run from another tmux pane, without touching it:

```bash
python train_pipeline.py status --run-dir results/pipeline/<run-id>
tensorboard --logdir results/pipeline/<run-id>/<algo>
```

For a smoke run, name its folder under `results/pipeline-smoke/` instead:

```bash
python train_pipeline.py status --run-dir results/pipeline-smoke/<run-id>
```

### Resume

Every record is written once, made read only and listed with its SHA-256 in `<run-id>/<algo>/manifest.json`. A stage whose records verify and whose inputs match is skipped, so a rerun does only the work that is left. Nothing is overwritten, and nothing is deleted. A seed that did not exit cleanly, or that was launched with another seed config than the one pinned today, is moved aside to `seed-N.aborted-<time>` and trained again from scratch.

To resume a run that stopped or was interrupted, run the same command again. The first two commands resume, and the third one does not:

```bash
# resume: the bare command picks the newest unfinished run of this config
python train_pipeline.py --config harl/configs/pipeline/thesis.yaml

# resume the run you name, or create it if it does not exist
python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --run-id <run-id>

# never resume: start a fresh run, even when an unfinished one exists
python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --new-run
```

How the bare command picks a run. It looks under `results/pipeline/`, or `results/pipeline-smoke/` for `--smoke`, for a run made from the same config text and of the same kind, smoke or real, that has not finished. A run has not finished when at least one requested algorithm has no `report.md`. The newest such run is resumed. The first banner says so and prints the exact command that resumes it, with `--run-id` added. When every requested algorithm has a report the run is finished, so the same command starts a new run. A run of another config or another kind is never resumed. `--new-run` cannot be combined with `--run-id`.

One command holds a run at a time, through the file `run.lock`. A second bare command picks the same unfinished run, so it is refused while the first is alive, and the refusal says to pass `--new-run` to start a separate run. After a crash or a reboot the lock file can be left behind, and the next command is refused with `stale run lock` and the exact command to run again with `--break-stale-lock` added. The reference page, `sphinx/usage/pipeline.rst`, has the exact lines in its sections "The run lock" and "Troubleshooting".

A run id keeps its config, so naming a run with another config is refused. A resume stops with a named reason if any source file changed since the records were written, so do not sync code to the lab while a run is in progress.

### Smoke

The smoke run is the quick rehearsal of the whole chain. It runs every stage with tiny budgets into `results/pipeline-smoke/`, and it marks every record as smoke:

```bash
python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --smoke
```

Smoke never scores a test set and never opens the held-out trace. Its final stage rehearses on one validation month of the training trace. In smoke, an online W&B mode becomes offline unless `--wandb-mode` says otherwise. A smoke record can never feed a real run, and a smoke run id cannot be reused by a real invocation.

A smoke run trains a few hundred steps, so its policy sits near initialization and clamps. To prove the mechanics anyway it relaxes three rules, and says so in the overrides of its records and in the report. The five `require_zero_*` validation gates (queue overflow, overdue steps, thermal clamp steps, capacity-exceeded steps and terminal backlog) are off, so a candidate that clamped can still be eligible, and the smoke arms table can show Eligible yes for an arm that clamped. Criteria a to c of the pair and joint stages are relaxed, so the best eligible winner goes forward whatever it bills. And a prior that misses its bar goes forward anyway, as if `--continue-on-unready-prior` had been typed. Strict eligibility is not relaxed: every month must still report its four gate readings, present and finite. A real run keeps all five gates. The HAPPO smoke run and its kill and resume rehearsal have passed on the lab, see "Where it stands".

### The ablation

`--algo` selects the algorithm. It also takes a comma list, which runs those algorithms one after another under the same run id and the same lock:

```bash
python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --algo happo,mappo --run-id <run-id>
```

An algorithm can also be added to an existing run by passing that run's `--run-id`, but only when no source file the run depends on has changed since that run started. The config of a run id is frozen, so every algorithm of one run id uses the same config. The baselines and the all-noop and all-rule test arms are scored once per run id, in `shared/`, and every algorithm reuses them.

Every algorithm of one run id must also run on the same source files. Each record holds the SHA-256 of every source and data file the run depends on, and a change to any of them stops the next stage of that run id with a source drift stop, starting with the shared baselines record. So any source change splits the ablation across run ids, and `compare` ranks the algorithms of one run id only. It never compares run ids. The real HAPPO run that started on 2026-12-12 runs on a checkout from before the water switch changed `envs/dc_gym.py`, `envs/sourced_cooling_plant.py`, `utils/make_envs_pyenv.py` and `harl/envs/sustaindc/metrics.py`, so an algorithm on today's sources cannot join that run id and needs a run id of its own.

| Algorithms | Status |
|---|---|
| happo, hatrpo, haa2c, mappo | Ready. A real run and a smoke run accept them. |
| hasac, had3qn | Run through the ported off-policy runner. A real run and a smoke run accept them. Their lab smoke runs passed. |
| haddpg, hatd3, maddpg, matd3 | Run behind `--allow-continuous-adapter`, through the three-bin adapter. A real run and a smoke run accept them with the flag. Only maddpg has a lab smoke run, and it passed. haddpg and hatd3 train in `OffPolicyHARunner`, which no lab smoke has run with the adapter, and matd3 shares maddpg's runner class but not its algorithm. The Mac tests in `tests/test_continuous_adapter.py` cover all four. |

What the six off-policy algorithms do differently:

- hasac and had3qn pass the same checks as the on-policy four. Their runner takes current battery timing, fixed-month validation with candidate retention, an `init_actors` warm start and the critic-only warm-up of the pair and joint stages. had3qn takes no warm-up: a warm-started had3qn validates once before its first update instead.
- haddpg, hatd3, maddpg and matd3 act on `Box(-1, 1, (1,))`, and the adapter in `harl/utils/action_adapters.py` plays each value as one of the three discrete actions: 0 below -1/3, 2 above 1/3, and 1 otherwise, -1/3 and 1/3 included. A NaN raises an error, where the spec says "otherwise action 1". The policy learns a continuous signal that the environment quantizes, a different control problem, so the report and `compare` keep these four in a table of their own and never rank them against the discrete algorithms. Their yamls keep `cuda: True`, so they train on the GPU, and fixed-month validation plays a CPU copy of each policy, so the runner, the gate and the scorer share CPU arithmetic.
- All six validate every 163,840 environment steps, which is 10 updates' worth, build no legacy evaluation environments (`eval.use_eval` is false), and fill the replay buffer with 10,000 random steps before training. An off-policy seed therefore consumes 1,648,400 steps in a prior stage and 1,976,080 in a pair or joint stage, 0.6% and 0.5% more than an on-policy seed. The report of an off-policy algorithm says so, with figures worked out from that run's own budget; a smoke run gets the smoke figures, and an on-policy report has no such sentence.

Without `--allow-continuous-adapter` the four continuous algorithms are a usage error with exit code 2, in a dry run too:

```text
usage error: haddpg acts on continuous actions and runs only behind the three-bin adapter. Pass --allow-continuous-adapter to use it
```

### Cooling exploration

`harl/configs/pipeline/thesis-cooling-explore.yaml` trains the cooling agent alone, with a falling entropy coefficient and fixed one-degree setpoint steps, so its cooling prior compares with the thesis run's. Check it, then run it on the lab when no other run is live:

```bash
python train_pipeline.py --config harl/configs/pipeline/thesis-cooling-explore.yaml \
  --algo happo --until-stage prior-cooling --new-run --continue-on-unready-prior --dry-run
python train_pipeline.py --config harl/configs/pipeline/thesis-cooling-explore.yaml \
  --algo happo --until-stage prior-cooling --new-run --continue-on-unready-prior
```

- Scope: the cooling prior only. Any other stage, the printed resume line included (it leaves `--until-stage` out), is refused with exit code 2 before anything is written. Resume with `--until-stage prior-cooling --run-id <run-id>`.
- The held-out trace is never opened: `run.json` records its SHA-256 as `null`, as a smoke run does, because the scope never reaches the final stage.
- With `--continue-on-unready-prior`, prior-cooling writes its selection record even when no seed meets the prior bar. When no seed has an eligible checkpoint at all, it stops with exit 1 and no record, which is still a valid outcome.
- `entropy_schedules: {cooling: {start: 0.1, end: 0.001}}` lowers the cooling learner's `entropy_coef` linearly over the prior's updates, for happo, haa2c and mappo.
- `cooling_plant.setpoint_step: fixed`, in `sustaindc_pipeline_cooling_explore.yaml`, moves the setpoint by exactly each action's delta. The default, `escalating`, is upstream's run-length scaling.

`thesis.yaml` and `sustaindc_pipeline.yaml` are unchanged. See the Sphinx section "The cooling exploration" in `sphinx/usage/pipeline.rst`.

### Where the results land

```text
results/pipeline/<run-id>/           a smoke run uses results/pipeline-smoke/<run-id>/
  run.json                           the frozen config text, its SHA-256 and the trace SHA-256 values, written once
  run.lock                           present only while a command holds the run
  shared/                            records every algorithm of the run id reuses
    baselines/record.json            and the month records it lists
    final/                           all-noop and all-rule test records and their crosschecks
  <algo>/                            one folder per algorithm, for example happo
    manifest.json                    the SHA-256 of every record, and the frozen inputs
    pipeline.log                     what this algorithm's run printed, with timestamps
    configs/                         the seed configs the stages wrote
    stages/
      prior-workload/                gate.json, seed-1, seed-2, seed-3, selection.json
      prior-cooling/  prior-battery/
      pair-workload-battery/         transfer-gate.json, seed-1, seed-2, seed-3, selection.json
      pair-workload-cooling/  pair-cooling-battery/
      joint/                         transfer-gate.json, seed-1, seed-2, seed-3, selection.json
      final/                         final.lock, one record per arm, set and month, verdicts-<set>.json
    report.md                        the report for this algorithm
    tb/                              pipeline-level TensorBoard files
```

The `results/` folder is gitignored, so run directories are never committed.

### Status and compare

`status` shows a run without touching it: one table of stage states, the pair chain with what each finished pair stage carried, and live progress for any stage that is still training. Name a run folder, or one algorithm's folder:

```bash
python train_pipeline.py status --run-dir results/pipeline/<run-id>
python train_pipeline.py status --run-dir results/pipeline-smoke/<run-id>    # a smoke run
```

`compare` ranks the algorithms of one run id on the held-out trace, in one table for the discrete algorithms and a separate table for the opt-in four. It reads only verified records and names every algorithm it cannot rank:

```bash
python train_pipeline.py compare --run-id <run-id>
```

`compare` reads `results/pipeline` unless `--results-root` names another folder, so a smoke run is found only with `--results-root results/pipeline-smoke`. A smoke run has no held-out set, so that command stops with `stopped: compare: run <run-id> is a smoke run, which has no held-out set to rank on`:

```bash
python train_pipeline.py compare --run-id <run-id> --results-root results/pipeline-smoke
```

## Environment Details

**SustainDC** consists of three interconnected environments that simulate various aspects of data center operations: the **Workload Environment**, the **Data Center Environment**, and the **Battery Environment**. These environments work together to provide a comprehensive platform for benchmarking MARL algorithms aimed at optimizing energy consumption and reducing the carbon footprint of DCs.

### Workload Environment
The **Workload Environment** manages the execution and scheduling of delayable workloads within the data center. It simulates the computational demand placed on the data center by using real-world workload traces from sources like Alibaba and Google.

<p align="center">
  <img src="media/agent_ls_explanation.png" alt="LS Agent" width="200">
</p>

#### Key Features
- **Observation Space:** 
  - Time of Day and Year: Provides a periodic understanding of time using sine and cosine representations.
  - Grid Carbon Intensity (CI): Includes current and forecasted carbon intensity values to help the agent optimize workload scheduling based on carbon emissions.
  - Rescheduled Workload Left: Tracks the amount of workload that has been rescheduled but not yet executed.
  
- **Action Space:** 
  - Store Delayable Tasks: Allows the agent to store delayable tasks for future execution.
  - Compute All Immediate Tasks: Enables the agent to process all current tasks immediately.
  - Maximize Throughput: Balances immediate and delayed tasks based on the current carbon intensity.

### Data Center Environment
The **Data Center Environment** models the IT and HVAC systems of a data center, focusing on optimizing energy consumption and cooling. It simulates the electrical and thermal behavior of the DC components, including servers and cooling systems.

<p align="center">
  <img src="media/Data_center_modelled.png" alt="Data Center Modelled" width="1000">
</p>

<p align="center">
  <img src="media/agent_dc_explanation.png" alt="DC Agent" width="200">
</p>

#### Key Features
- **Observation Space:**
  - Time of Day and Year: Provides a periodic understanding of time using sine and cosine representations.
  - Ambient Weather (Dry Bulb Temperature): Current outside temperature affecting the cooling load.
  - IT Room Temperature: Current temperature inside the data center, crucial for maintaining optimal server performance.
  - Previous Step Energy Consumption: Historical data on cooling and IT energy consumption for trend analysis.
  - Grid Carbon Intensity (CI): Forecasted carbon intensity values to optimize cooling strategies.

- **Action Space:**
  - Decrease Setpoint: Lowers the cooling setpoint to increase cooling, consuming more energy for cooling but reducing IT energy consumption.
  - Maintain Setpoint: Keeps the current cooling setpoint constant.
  - Increase Setpoint: Raises the cooling setpoint to reduce cooling energy consumption but increases IT energy consumption.

### Battery Environment
The **Battery Environment** simulates the charging and discharging cycles of batteries used in the DC. It models how batteries can be charged from the grid during periods of low carbon intensity and provide auxiliary energy during periods of high carbon intensity.

<p align="center">
  <img src="media/agent_bat_explanation.png" alt="BAT Agent" width="250">
</p>

#### Key Features
- **Observation Space:**
  - Time of Day and Year: Provides a periodic understanding of time using sine and cosine representations.
  - State of Charge (SoC): Current energy level of the battery.
  - Grid Energy Consumption: Combined energy consumption of IT and cooling systems.
  - Grid Carbon Intensity (CI): Current and forecasted carbon intensity values to determine optimal charging and discharging times.

- **Action Space:**
  - Charge Battery: Stores energy in the battery during periods of low carbon intensity.
  - Hold Energy: Maintains the current state of charge.
  - Discharge Battery: Provides auxiliary energy to the data center during periods of high carbon intensity.

### Interconnected Environments
These three environments are interconnected to simulate realistic DC operations:

- The **Workload Environment** generates the computational demand that the **Data Center Environment** must process. This includes managing the scheduling of delayable tasks to optimize energy consumption and reduce the carbon footprint.

- The **Data Center Environment** handles the cooling and IT operations required to process the workloads. Higher computational demand results in increased heat generation, necessitating more cooling and energy consumption.

- The **Battery Environment** supports the DC by providing auxiliary energy during periods of high carbon intensity, helping to reduce the overall carbon footprint. It is affected by both the **Workload Environment** and the **Data Center Environment**. The workload impacts heat generation, which in turn affects the cooling requirements and energy consumption, influencing the battery's charging and discharging cycles.

<p align="center">
  <img src="media/schematic.png" alt="Schematic" width="1000">
</p>

Together, these interconnected environments provide a dynamic platform for benchmarking MARL algorithms, helping to develop strategies for more sustainable and efficient DC operations.


### External Input Data
**SustainDC** uses external input data to provide a realistic simulation environment:

#### Workload
The Workload external data in **SustainDC** represents the computational demand placed on the DC. By default, **SustainDC** includes a collection of open-source workload traces from Alibaba and Google DCs. Users can customize this component by adding new workload traces to the `data/Workload` folder or specifying a path to existing traces in the `sustaindc_env.py` file under the `workload_file` configuration.

![Comparison between two workload traces of Alibaba trace (2017) and Google (2011).](media/workload_comparison.png)

#### Weather
The Weather external data in **SustainDC** captures the ambient environmental conditions impacting the DC's cooling requirements. By default, **SustainDC** includes weather data files in the .epw format from various locations where DCs are commonly situated. These locations include Arizona, California, Georgia, Illinois, New York, Texas, Virginia, and Washington. Users can customize this component by adding new weather files to the `data/Weather` folder or specifying a path to existing weather files in the `sustaindc_env.py` file under the `weather_file` configuration.

Each .epw file contains hourly data for various weather parameters, but for our purposes, we focus on the ambient temperature.

![Comparison between external temperature of the different selected locations.](media/weather_all_locations.png)

#### Carbon Intensity
The Carbon Intensity (CI) external data in **SustainDC** represents the carbon emissions associated with electricity consumption. By default, **SustainDC** includes CI data files for various locations: Arizona, California, Georgia, Illinois, New York, Texas, Virginia, and Washington. These files are located in the `data/CarbonIntensity` folder and are extracted from [https://api.eia.gov/bulk/EBA.zip](https://api.eia.gov/bulk/EBA.zip). Users can customize this component by adding new CI files to the `data/CarbonIntensity` folder or specifying a path to existing files in the `sustaindc_env.py` file under the `cintensity_file` configuration.

![Comparison of carbon intensity across the different selected locations.](media/ci_all_locations.png)

Furthermore, in the figure below, we show the average daily carbon intensity against the average daily coefficient of variation (CV) for various locations. This figure highlights an important perspective on the variability and magnitude of carbon intensity values across different regions. Locations with a high CV indicate greater fluctuation in carbon intensity, offering more "room to play" for DRL agents to effectively reduce carbon emissions through dynamic actions. Additionally, locations with a high average carbon intensity value present greater opportunities for achieving significant carbon emission reductions. The selected locations are highlighted, while other U.S. locations are also plotted for comparison. Regions with both high CV and high average carbon intensity are identified as prime targets for DRL agents to maximize their impact on reducing carbon emissions.

![Average daily carbon intensity versus average daily coefficient of variation (CV) for the grid energy provided from US. Selected locations are remarked. High CV indicates more fluctuation, providing more opportunities for DRL agents to reduce carbon emissions. High average carbon intensity values offer greater potential gains for DRL agents.](media/average_CI_vs_avgerage_CV.png)

Below is a summary of the selected locations, typical weather values, and carbon emissions characteristics:

<div align="center">

| Location   | Typical Weather                      | Carbon Emissions                 |
|------------|--------------------------------------|----------------------------------|
| Arizona    | Hot, dry summers; mild winters       | High avg CI, High variation      |
| California | Mild, Mediterranean climate          | Medium avg CI, Medium variation  |
| Georgia    | Hot, humid summers; mild winters     | High avg CI, Medium variation    |
| Illinois   | Cold winters; hot, humid summers     | High avg CI, Medium variation    |
| New York   | Cold winters; hot, humid summers     | Medium avg CI, Medium variation  |
| Texas      | Hot summers; mild winters            | Medium avg CI, High variation    |
| Virginia   | Mild climate, seasonal variations    | Medium avg CI, Medium variation  |
| Washington | Mild, temperate climate; wet winters | Low avg CI, Low variation        |

</div>


## On-Site PV Scenario

SustainDC supports a configurable fixed-tilt, on-site PV scenario driven by
pvlib and the selected EPW weather file. PV AC generation serves the facility
bus before grid import; surplus is measured as curtailed energy and is not
exported or credited. The default scenario is a roof-constrained system sized
at 5% of the configured data-centre nameplate, with a 35° south-facing array
and no panel-snow or shading model. See `data/PV/Montreal_Trudeau_TMYx_2011-2025_METADATA.md`
for provenance, assumptions, and limitations.

## Water-Cooled Plant Switch

`cooling_plant.heat_rejection` chooses how the sourced chilled-water plant rejects its heat. It needs `cooling_plant.model: sourced`, and the legacy plant is refused:

```yaml
cooling_plant:
  model: sourced
  sizing_hvac: plant
  heat_rejection: cooling_tower   # dry_cooler (default) or cooling_tower
  cycles_of_concentration: 3.0    # cooling_tower only, at least 2.0, sets the blowdown
```

- `dry_cooler`, the default, is the air-cooled plant of `envs/sourced_cooling_plant.py`, byte-identical to the plant before the switch. It evaporates no water, so `dc_water_usage` and the water metrics read 0.
- `cooling_tower` is the water-cooled plant of `envs/water_cooled_plant.py`: water-cooled centrifugal chillers, an open cooling tower and a tower economizer. It is sized at the EPW maximum wet bulb and works for Montreal only.
- `dc_water_usage` is then the tower's makeup water, evaporation plus drift plus blowdown, in litres per 15-minute step. Its parts are `dc_water_evaporation_l`, `dc_water_drift_l` and `dc_water_blowdown_l`. The metric `water/wue_l_per_it_kwh` is the water use effectiveness, litres of makeup water per kWh of IT energy.
- A pipeline report picks its cooling sentence from the run's resolved cooling plant: air-cooled for `dry_cooler`, water-cooled for `cooling_tower`, and a legacy one for the original model.
- Every value has a row in `reports/2026-12-12-water-cooled-plant-sources.md` in the thesis repository, one level above dc-rl: 50 rows, 32 sourced, 15 CHOICE and 3 UNVERIFIED.
- Under `sizing_hvac: plant` the switch also changes the facility's rack count, so the bills of the two plants are not like for like. `sphinx/usage/water_cooled_plant.rst` has the keys, the result fields, the known limits and a January check month.

## Customization
**SustainDC** offers extensive customization options to tailor the environments to specific needs and configurations. Users can modify various parameters and components across the **Workload**, **Data Center**, and **Battery** environments, as well as external variables like weather carbon intensity data, and workload trace.

<p align="center">
  <img src="media/schematic.png" alt="Schematic" width="1000">
</p>


### Main Configuration File
The main environment for wrapping the environments is `sustaindc_env.py`, which reads configurations from `dc_config.json` and manages the external variables using managers for weather, carbon intensity, and workload.

#### Example Configuration
```bash
env_config = {
    # Agents active
    'agents': ['agent_ls', 'agent_dc', 'agent_bat'],

    # Datafiles
    'location': 'ny',
    'cintensity_file': 'NYIS_NG_&_avgCI.csv',
    'weather_file': 'USA_NY_New.York-Kennedy.epw',
    'workload_file': 'Alibaba_CPU_Data_Hourly_1.csv',

    # Data Center maximum capacity
    'datacenter_capacity_mw': 1,
    
    # Battery capacity
    'max_bat_cap_Mw': 2,
    
    # Collaborative weight in the reward
    'individual_reward_weight': 0.8,
    
    # Flexible load ratio
    'flexible_load': 0.4,
    
    # Specify reward methods
    'ls_reward': 'default_ls_reward',
    'dc_reward': 'default_dc_reward',
    'bat_reward': 'default_bat_reward'
}
```


### Data Center Configuration File
The customization of the DC is done through the `dc_config.json` file located in the `utils` folder. This file allows users to specify every aspect of the DC environment design.

#### Example Configuration File Structure
```json
{
    "data_center_configuration": {
        "NUM_ROWS": 4,
        "NUM_RACKS_PER_ROW": 5,
    },
    "hvac_configuration": {
        "C_AIR": 1006,
        "RHO_AIR": 1.225,
        "CRAC_SUPPLY_AIR_FLOW_RATE_pu": 0.00005663,
        "CRAC_REFRENCE_AIR_FLOW_RATE_pu": 0.00009438,
        "CRAC_FAN_REF_P": 150,
        "CHILLER_COP_BASE": 5.0,
        "CHILLER_COP_K": 0.1,
        "CHILLER_COP_T_NOMINAL": 25.0,
        "CT_FAN_REF_P": 1000,
        "CT_REFRENCE_AIR_FLOW_RATE": 2.8315,
        "CW_PRESSURE_DROP": 300000,
        "CW_WATER_FLOW_RATE": 0.0011,
        "CW_PUMP_EFFICIENCY": 0.87,
        "CT_PRESSURE_DROP": 300000,
        "CT_WATER_FLOW_RATE": 0.0011,
        "CT_PUMP_EFFICIENCY": 0.87
    },
    "server_characteristics": {
        "CPU_POWER_RATIO_LB": [0.01, 1.00],
        "CPU_POWER_RATIO_UB": [0.03, 1.02],
        "IT_FAN_AIRFLOW_RATIO_LB": [0.01, 0.225],
        "IT_FAN_AIRFLOW_RATIO_UB": [0.225, 1.0],
    }
}
```

### Adding New Workload Data

#### Overview
By default, **SustainDC** includes workload traces from [Alibaba](https://github.com/alibaba/clusterdata) and [Google](https://github.com/google/cluster-data) DC. These traces are used to simulate the tasks that the DC needs to process, providing a realistic and dynamic workload for benchmarking purposes.

#### Data Source
The default workload traces are extracted from:
- Alibaba 2017 CPU Data ([https://github.com/alibaba/clusterdata](https://github.com/alibaba/clusterdata))
- Google 2011 CPU Data ([https://github.com/google/cluster-data](https://github.com/google/cluster-data))

#### Expected File Format
Workload trace files should be in CSV format, with two columns: a timestamp or index (must be unnamed), and the corresponding DC Utilization (`cpu_load`). The CPU load must be expressed as a fraction of the DC utilization (between 0 and 1). The workload file must contain one year of data with an hourly periodicity (365*24=8760 rows). 

#### Example Workload Trace File
```csv
,cpu_load
1,0.380
2,0.434
3,0.402
4,0.485
...
```

#### Integration Steps
1. Place the new workload trace file in the `data/Workload` folder.
2. Update the workload_file entry in env_config with the path to the new workload trace file.


### Adding New Carbon Intensity Data

#### Overview
Carbon Intensity (CI) data represents the carbon emissions associated with electricity consumption. **SustainDC** includes CI data files for various locations to simulate the carbon footprint of the DC's energy usage.

#### Data Source
The default carbon intensity data files are extracted from:
- U.S. Energy Information Administration (EIA) API: [https://api.eia.gov/bulk/EBA.zip](https://api.eia.gov/bulk/EBA.zip)

#### Expected File Format
Carbon intensity files should be in CSV format, with columns representing different energy sources and the average carbon intensity. The columns typically include:
- `timestamp`: The time of the data entry.
- `WND`: Wind energy.
- `SUN`: Solar energy.
- `WAT`: Water (hydropower) energy.
- `OIL`: Oil energy.
- `NG`: Natural gas energy.
- `COL`: Coal energy.
- `NUC`: Nuclear energy.
- `OTH`: Other energy sources.
- `avg_CI`: The average carbon intensity.

#### Example Carbon Intensity File
```csv
timestamp,WND,SUN,WAT,OIL,NG,COL,NUC,OTH,avg_CI
2022-01-01 00:00:00+00:00,1251,0,3209,0,15117,2365,4992,337,367.450
2022-01-01 01:00:00+00:00,1270,0,3022,0,15035,2013,4993,311,363.434
2022-01-01 02:00:00+00:00,1315,0,2636,0,14304,2129,4990,312,367.225
2022-01-01 03:00:00+00:00,1349,0,2325,0,13840,2334,4986,320,373.228
...
```

#### Integration Steps
1. Add the new carbon intensity data files to the `data/CarbonIntensity` folder.
2. Update the `cintensity_file` entry in `env_config` with the path to the new carbon intensity file.


### Adding New Weather Data

#### Overview
Weather data captures the ambient environmental conditions that impact the DC's cooling requirements. **SustainDC** includes weather data files in the .epw format from various locations where DCs are commonly situated.

#### Data Source
The default weather data files are extracted from:
- EnergyPlus Weather Data: [https://energyplus.net/weather](https://energyplus.net/weather)

#### Expected File Format
Weather data files should be in the .epw (EnergyPlus Weather) format, which includes hourly data for various weather parameters such as temperature, humidity, wind speed, etc.

#### Example Weather Data File
Below is a partial example of an .epw file:
```epw
LOCATION,New York JFK Int'l Ap NY USA,USA,NY,716070,40.63,-73.78,-5.0,3.4
DESIGN CONDITIONS,1,New York JFK Int'l Ap Ann Clg .4% Condns DB=>MWB,25.0
...
DATA PERIODS,1,1,Data,Sunday, 1/ 1,12/31
...
2022,1,1,1,60.1,45.1,1004.1,0,0,4.1,80.1,30.0
2022,1,1,2,59.8,44.9,1004.0,0,0,4.1,80.0,29.8
...
```

#### Integration Steps
1. Add the new weather data files in the .epw format to the `data/Weather` folder.
2. Update the `weather_file` entry in `env_config` with the path to the new weather file.


### Custom Reward Structures
**SustainDC** allows users to define custom reward structures to promote collaborative optimization across different DC components. Users can modify the reward functions in the `utils/reward_creator.py` file to suit their specific optimization goals.

By leveraging these customization options, users can create highly specific and optimized simulations that reflect the unique requirements and challenges of their DC operations.


## Benchmarking Algorithms

**SustainDC** supports a variety of reinforcement learning algorithms for benchmarking. This section provides an overview of the supported algorithms and highlights their differences.

### Supported Algorithms

| Algorithm  | Description                          | Use Case                 |
|------------|--------------------------------------|----------------------------------|
| PPO (Proximal Policy Optimization)	| Balances simplicity and performance with a clipped objective function for stable training.	| Single-agent environments.| 
| IPPO (Independent PPO)	| Each agent operates independently with its own policy and value function.	| Multi-agent systems with distinct roles.| 
| MAPPO (Multi-Agent PPO)| 	Uses a centralized value function for better coordination among agents.	| Cooperative multi-agent tasks.| 
| HAPPO (Heterogeneous Agent PPO)	| Designed for heterogeneous agents with different observation and action spaces.	| Complex environments with diverse agents.| 
| HATRPO (Heterogeneous Agent Trust Region Policy Optimization)	| Adapts TRPO for heterogeneous multi-agent settings with stability and robustness.	| Complex environments requiring robust policy updates.| 
| HAA2C (Heterogeneous Agent Advantage Actor-Critic)	| Extends A2C to multi-agent settings with individual actor and critic networks.	| Scenarios with different types of observations and actions.| 
| HAD3QN (Heterogeneous Agent Dueling Double Deep Q-Network)	| Combines dueling networks and double Q-learning for stability and performance.	| Environments needing fine-grained action distinctions.| 
| HASAC (Heterogeneous Agent Soft Actor-Critic)	| Uses entropy regularization for exploration in multi-agent settings.	| Adapted to discrete action spaces and high exploration needs.| 


### Differences and Use Cases
- **PPO vs. IPPO:** PPO is for single-agent setups, while IPPO suits multi-agent environments with independent learning.
- **IPPO vs. MAPPO:** IPPO treats agents independently; MAPPO coordinates agents with a centralized value function, ideal for cooperative tasks.
- **MAPPO vs. HAPPO:** Both use centralized value functions, but HAPPO is for heterogeneous agents with different capabilities.
- **HAPPO vs. HATRPO:** HAPPO uses PPO-based updates; HATRPO adapts TRPO for more stable and robust policy updates in heterogeneous settings.
- **HAPPO vs. HAA2C:** HAPPO is PPO-based; HAA2C extends A2C to multi-agent systems, offering stability and performance trade-offs.
- **HAA2C vs. HAD3QN:** HAA2C is an actor-critic method; HAD3QN uses value-based learning with dueling and double Q-learning
- **HAD3QN vs. HASAC:** HAD3QN is value-based; HASAC uses entropy regularization for environments with continuous action spaces.

By supporting a diverse set of algorithms, **SustainDC** allows researchers to benchmark and compare the performance of various reinforcement learning approaches in the context of sustainable DC control.

  
### Running Benchmarks

Benchmarking the performance of different reinforcement learning algorithms using SustainDC involves several steps. This section provides a detailed explanation of the benchmarking process.

1. **Configuring the Environment:**

   Before running the benchmarks, ensure that the environment is properly configured. Customize the `dc_config.json` file to specify your DC environment settings, and update the environment configurations in `harl.config.envs_cfgs.sustaindc.yaml`.

2. **Setting Algorithm Parameters:**

   Each algorithm has specific hyperparameters that need to be set before running the training script. Modify the parameters in the corresponding YAML configuration file located in the `harl/configs/algos_cfgs` directory. For example, to set the parameters for the `HAPPO` algorithm, edit the `harl/configs/algos_cfgs/happo.yaml` file.
   
3. **Run the Training Script:**

   Once the environment and algorithm parameters are configured, you can run the training script. Use the following command, replacing `<algorithm>` with the desired algorithm and `<experiment_name>` with a name for the experiment:
   ```bash
   python train_sustaindc.py --algo <algorithm> --exp_name <experiment_name>
   ```
   For example, to run the training using the HAPPO algorithm and name the experiment happo, you would use:
    ```bash
    python train_sustaindc.py --algo happo --exp_name happo_experiment
    ```

4. **Monitor Training with TensorBoard:**

   To visualize the progress of your experiments, you can use TensorBoard. Run the following command in another cell or terminal:
   ```bash
   %tensorboard --logdir results/sustaindc --port 6006
   ```
   This command will start a TensorBoard server on `PORT` 6006, and you can monitor the training metrics and visualizations in real-time. You can use other unused `PORT`.
   Open your web browser and navigate to `http://localhost:<PORT>` to view real-time metrics and visualizations of the training process.

5. **Evaluate the Trained Results:**

   After training is complete, evaluate the performance of the trained models using the evaluation script. Make sure to specify the correct `RUN` to the trained experiment in the `eval_sustaindc.py` file:
   ```bash
   python eval_sustaindc.py
   ```
   
## Evaluation Metrics
- Carbon Footprint (CFP): Cumulative carbon emissions over the evaluation period.
- HVAC Energy: Energy consumed by the DC cooling system.
- IT Energy: Energy consumed by the DC servers.
- Water Usage: Efficient utilization of water for cooling.
- Task Dropped: Number of dropped tasks due to workload scheduling.


## Dashboard

To get an in-depth look at the **SustainDC** dashboard and see real-time metrics, watch the video demonstration. The video showcases the dynamic plotting of variables from the agents, environments, and metrics, providing a comprehensive view of the DC operations.

Click on the screenshot below to watch the video (right-click and select "Open link in new tab" to view in a new tab):

[![Dashboard, click it to visualize it](media/DCRL_screenshot2.png)](https://www.dropbox.com/scl/fi/85gumlvjgbbk5kwjhee3i/Data-Center-Green-Dashboard-ver2.mp4?rlkey=w3mu21qqdk9asi826cjyyutzl&dl=0)

In the video, you will see:
- **Real-time plotting of agent variables:** Watch how the agents' actions and states are visualized dynamically.
- **Environment metrics:** Observe the DC's performance metrics, including energy consumption, cooling requirements, and workload distribution.
- **Interactive dashboard features:** Learn about the various interactive elements of the dashboard that allow for detailed analysis and monitoring.

If you wish to download the video directly, [click here](https://www.dropbox.com/scl/fi/85gumlvjgbbk5kwjhee3i/Data-Center-Green-Dashboard-ver2.mp4?rlkey=w3mu21qqdk9asi826cjyyutzl&dl=1).


## Contributing
We welcome contributions from the community! Whether it's bug fixes, new features, or improvements to the documentation, your help is appreciated. Please follow the guidelines below to contribute to **SustainDC**.

### How to Contribute

1. **Fork the Repository:**
   Fork the **SustainDC** repository to your own GitHub account.

2. **Clone the Repository:**
   Clone the forked repository to your local machine:
   ```bash
   git clone https://github.com/your-username/dc-rl.git
   ```
   
3. **Create a Branch:**
   Create a new branch for your feature or bug fix:
   ```bash
    git checkout -b feature-or-bugfix-name
   ```
   
4. **Make Changes:**
   Make your changes to the codebase.
   
5. **Commit Changes:**
   Commit your changes with a clear and descriptive commit message:
   ```bash
   git commit -m "Description of your changes"
   ```

6. **Push Changes:**
   Push your changes to your forked repository:
   ```bash
   git push origin feature-or-bugfix-name
   ```

7. **Create a Pull Request:**
  Open a pull request on the original **SustainDC** repository. Provide a clear description of what your changes do and any relevant information for the review process.

### Code of Conduct
Please note that we have a [Code of Conduct](CODE_OF_CONDUCT.md). By participating in this project, you agree to abide by its terms.

### Reporting Issues
If you find a bug or have a feature request, please create an issue on the [GitHub Issues](https://github.com/HewlettPackard/dc-rl/issues) page. Provide as much detail as possible to help us understand and address the issue.

### Guidelines
- Ensure your code follows the project's coding standards and conventions.
- Write clear, concise commit messages.
- Update documentation if necessary.
- Add tests to cover your changes if applicable.

Thank you for contributing to **SustainDC**!

## Contact
If you have any questions, suggestions, or issues, please feel free to contact us. We are here to help and support you in using **SustainDC**.

### Contact Information
- **Email:** [soumyendu.sarkar@hpe.com](mailto:soumyendu.sarkar@hpe.com)
- **GitHub Issues:** [GitHub Issues Page](https://github.com/HewlettPackard/dc-rl/issues)

## Star History

<a href="https://star-history.com/#HewlettPackard/dc-rl&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=HewlettPackard/dc-rl&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=HewlettPackard/dc-rl&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=HewlettPackard/dc-rl&type=Date" />
 </picture>
</a>

## License

### MIT License

The majority of this project is licensed under the MIT License. See the [LICENSE](LICENSE) file for more details.

### Creative Commons Attribution-NonCommercial 4.0 International License

Some parts of this project are derived from code originally published under the Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) License. The original authors retain the copyright to these portions, and they are used here under the terms of the CC BY-NC 4.0 license.

#### Attribution for CC BY-NC 4.0 Licensed Material
- [Original Repository](https://github.com/facebookresearch/CarbonExplorer)

### Combined Work
This combined work is available under both the MIT License for the new contributions and the CC BY-NC 4.0 License for the portions derived from the original work.

## Citation

If you find our papers or this repository helpful in your research or project, please consider citing our work using the following BibTeX citation:

```tex
@article{Naug2024Dec,
	author = {Naug, Avisek and Guillen, Antonio and Luna, Ricardo and Gundecha, Vineet and Bash, Cullen and Ghorbanpour, Sahand and Mousavi, Sajad and Babu, Ashwin R. and Markovikj, Dejan and Kashyap, Lekhapriya D. and Rengarajan, Desik and Sarkar, Soumyendu},
	title = {{SustainDC: Benchmarking for Sustainable Data Center Control}},
	journal = {Advances in Neural Information Processing Systems},
	volume = {37},
	pages = {100630--100669},
	year = {2024},
	month = dec,
	url = {https://proceedings.neurips.cc/paper_files/paper/2024/hash/b6676756f8a935e208f394a1ba47f0bc-Abstract-Datasets_and_Benchmarks_Track.html}
}

@article{Sarkar2024Mar,
	author = {Sarkar, Soumyendu and Naug, Avisek and Luna, Ricardo and Guillen, Antonio and Gundecha, Vineet and Ghorbanpour, Sahand and Mousavi, Sajad and Markovikj, Dejan and Babu, Ashwin Ramesh},
	title = {{Carbon Footprint Reduction for Sustainable Data Centers in Real-Time}},
	journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
	volume = {38},
	number = {20},
	pages = {22322--22330},
	year = {2024},
	month = mar,
	issn = {2374-3468},
	doi = {10.1609/aaai.v38i20.30238}
}
```

