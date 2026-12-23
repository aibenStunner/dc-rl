.. _pipeline_ref:

==========================
Thesis Training Pipeline
==========================

``train_pipeline.py`` produces the thesis results from one command. It runs preflight, the baselines, three prior stages, three chained pair stages, a joint stage, a final stage and a report. Every training stage keeps the checks the hand-run A8, A9 and A10 stages used: a gate before training, three seeds, a selection rule and an exact replay of every winner. This page is the reference. The section "Thesis training pipeline" in the repository ``README.md`` is the short guide.

.. code-block:: bash

   python train_pipeline.py --config harl/configs/pipeline/thesis.yaml

Where it stands
---------------

.. note::

   All ten algorithms run through the pipeline. The four on-policy algorithms, happo, hatrpo, haa2c and mappo, are the ready group. hasac and had3qn run through the ported off-policy runner, and haddpg, hatd3, maddpg and matd3 run behind ``--allow-continuous-adapter``, see :ref:`pipeline_ablation`. Lab evidence, 2026-12-11 to 13: the HAPPO smoke run passed end to end in 2 h 42 min, the kill and resume rehearsal passed, and the real HAPPO run started on 2026-12-12. Smoke runs also passed for hasac (6.6 h), had3qn (7.6 h) and maddpg (7.3 h, the first run through the adapter and the first that trained on the GPU). haddpg, hatd3 and matd3 had no lab smoke run. matd3 trains in the same runner class as maddpg, ``OffPolicyMARunner``, but haddpg and hatd3 train in ``OffPolicyHARunner``, which no lab smoke has run with the adapter or on the GPU. The Mac tests in ``tests/test_continuous_adapter.py`` cover all four, through their real runners. These figures come from the implementation ledger. Nothing else on this page reports a run of the pipeline on the lab.

Every figure about run time on this page comes from the design spec, ``docs/superpowers/specs/2026-12-02-thesis-training-pipeline-design.md``, and is labelled with that source.

Stages
------

The stage names are exactly the names ``--from-stage`` and ``--until-stage`` take. With the shipped config they run in this order:

.. code-block:: text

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

The prior stages run in the order of ``prior_order``. They do not depend on each other, so the order only sets which prior trains first. The three seeds of a stage run in parallel, each in its own process. The pair stages run in the order of ``pair_order``, and that order matters, because each pair stage starts from the latest version of both of its agents.

What each training stage trains:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Stage kind
     - Learners
     - Other agents
   * - ``prior-<name>``
     - the one agent of that name
     - the other two follow their ``partners`` setting, ``rule`` or ``noop``
   * - ``pair-<a>-<b>``
     - the two agents of the pair
     - the third agent follows its ``partners`` setting
   * - ``joint``
     - all three agents
     - none

No prior trains beside another trained prior. Trained agents train together only in the pair stages and the joint stage.

Every stage trains in whole months. A training episode is one calendar month, drawn uniformly from the 12 month starts by a generator the wrapper seeds from the run seed and the rollout thread index. Months stay independent episodes, so a run produces no annual bill.

Running it
----------

Run every command from the dc-rl folder. On the lab, ``python`` must be the ``energydc`` environment's interpreter. The Mac is for building and for the tests, whose interpreter is ``thesis-dcrl``, see ``tests/README.md``.

.. code-block:: bash

   python train_pipeline.py --config harl/configs/pipeline/thesis.yaml                       # the real run, algorithm happo. Run it again to resume
   python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --run-id <run-id>     # the same, with a name you chose
   python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --new-run             # a fresh run, even when an unfinished one exists
   python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --dry-run             # the plan and every seed config, nothing written
   python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --smoke               # the rehearsal with tiny budgets
   python train_pipeline.py status --run-dir results/pipeline/<run-id>
   python train_pipeline.py compare --run-id <run-id>

A real run takes days. Run it inside tmux on the lab, one tmux session per run. Run ``wandb login`` once on the lab, with your own account, before the first online run. The pipeline never stores or prints the key, and preflight only checks that a login exists, in ``online`` mode only. A login counts when ``WANDB_API_KEY`` is set, or when ``~/.netrc`` has an entry for the host W&B is configured for. That host is the one in ``WANDB_BASE_URL``, else the ``base_url`` in W&B's settings file (``$WANDB_CONFIG_DIR/settings``, by default ``~/.config/wandb/settings``, then the working directory's ``wandb/settings``). With no configured host, an entry for either default host counts, ``api.wandb.ai`` or ``api.forge.coreweave.com``.

Preflight refuses to start a real run on a machine with fewer CPUs than the largest ``n_rollout_threads`` of any stage, because each seed uses that many threads. In a smoke run the check uses the smoke budget's thread count.

Time, from the design spec. Its Compute section gives these figures, measured from earlier stages and not from the pipeline. The A10 C1 prior, three seeds at 16 rollout threads each, took about 23 hours for 100 updates, run in parallel on the lab's 16 CPUs. The A10 C2 joint fine-tune took about 11 hours for 120 updates. The spec estimates about 5 days per algorithm, and says the pace of the two-learner pair stages was not yet measured. The orchestrator prints the measured minutes per update and an ETA for each seed.

Flags
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Flag
     - Meaning
   * - ``--config PATH``
     - Required. The pipeline yaml. Its text is frozen into the run when the run id is created.
   * - ``--algo LIST``
     - An algorithm, or a comma list run in order under one lock. The default is ``happo``. An unknown name, an empty entry, a repeated name and an opt-in algorithm without ``--allow-continuous-adapter`` are usage errors, a dry run included. See :ref:`pipeline_ablation`.
   * - ``--run-id ID``
     - Resumes the run it names, or creates it when it does not exist. Without it, and without ``--new-run``, the command resumes the newest unfinished run of this config, and when there is none it starts a new run with the id ``<YYYYmmdd-HHMMSS>-<first 8 hex of the SHA-256 of the config file's text>``. See :ref:`pipeline_resume`. An id is one folder name that starts with a letter or digit and holds only letters, digits, dots, dashes and underscores, at most 128 characters.
   * - ``--new-run``
     - Never resumes and always starts a fresh run, even when an unfinished run of this config exists. It conflicts with ``--run-id``, which is a usage error.
   * - ``--from-stage NAME``
     - Start at this stage. Preflight still runs first, because it is the only place that compares today's machine and sources with what the manifest froze.
   * - ``--until-stage NAME``
     - Stop after this stage, which runs.
   * - ``--dry-run``
     - Print the plan and the seed configs and write nothing. It takes no lock, runs no preflight and opens no trace. The pair and joint configs show placeholder ``init_actors``. The output runs to several thousand lines for the shipped config.
   * - ``--smoke``
     - Tiny budgets, into ``results/pipeline-smoke/``. See :ref:`pipeline_smoke`.
   * - ``--wandb-mode MODE``
     - ``online``, ``offline`` or ``disabled``. It overrides ``wandb.mode``. Without it, a smoke run turns an online config into offline.
   * - ``--priors-from DIR``
     - Reuse the priors of another run, named by its ``<run id>/<algo>`` folder. It takes one ``--algo``. The folder must hold a ``manifest.json``. It reuses priors only, and every algorithm trains its own pair chain. It is refused when the actor class differs, because an actor of one family cannot warm-start another.
   * - ``--continue-on-unready-prior``
     - Take the best prior winner forward even when it misses its bar. The override is written into every later record and into the report. A smoke run implies it.
   * - ``--allow-continuous-adapter``
     - Lets haddpg, hatd3, maddpg and matd3 run. They act on continuous actions through the three-bin adapter, and without the flag they are a usage error, a dry run included. The flag reaches every seed config the stages build, and a resume command repeats it when the original command had it. See :ref:`pipeline_ablation`.
   * - ``--workers N``
     - The number of processes that score months in parallel. It overrides the config's ``workers``, must be at least 1, and may not exceed the CPU count.
   * - ``--break-stale-lock``
     - Move a stale run lock aside and take a new one. See :ref:`pipeline_lock`.

Two subcommands read a run and change nothing:

``status --run-dir DIR`` shows a run. ``DIR`` is a run folder such as ``results/pipeline/<run id>``, or one algorithm's folder inside it. It prints the config SHA-256, whether the held-out trace SHA-256 was recorded, who holds the lock, whether every registered record still verifies, one table of stage states, the pair chain with what each finished pair stage carried, and live progress for any training stage that has no selection record yet. The state of a stage is ``not run``, ``started``, ``done``, ``recorded``, ``written`` or ``problem``. A record that cannot be read is a ``problem`` row, never an error. It never calls any stage's ``done`` check, so it writes nothing.

``compare --run-id ID [--results-root DIR]`` ranks the algorithms of one run id on the held-out trace by the joint headline's four-month adjusted bill. It prints one table for the discrete algorithms and a separate table for the opt-in four, and names each algorithm it cannot rank, with the reason. It reads only verified records. It stops when no algorithm can be ranked, and when the algorithms were not scored on the same held-out trace. A smoke run has no held-out set, so on one it stops with ``stopped: compare: run <run-id> is a smoke run, which has no held-out set to rank on``, exit code 1. The default results root is ``results/pipeline``, so ``compare`` finds a smoke run only when the command adds ``--results-root results/pipeline-smoke``, as in ``python train_pipeline.py compare --run-id <run-id> --results-root results/pipeline-smoke``. Without it the stop is ``stopped: compare: run <run-id> has no folder under the results root``.

Exit codes
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 12 88

   * - Code
     - Meaning
   * - 0
     - The run, or the command, finished.
   * - 1
     - The pipeline refused or stopped: a named stop, a lineage refusal, a locked run directory, a run id with another config, a failed preflight. The line starts with ``refused:`` or ``stopped:``.
   * - 2
     - A usage error: a bad flag, ``--new-run`` with ``--run-id``, an unknown algorithm or stage name, an opt-in algorithm without the flag, a config that cannot be read, or a stage outside the scope of a config's ``entropy_schedules``. The line starts with ``usage error:``.
   * - 130
     - An interrupt. The seeds were stopped and the lock was released first. The line reads ``interrupted: the seeds were stopped. Resume with:`` and the exact command. An interrupt before anything started reads ``interrupted: nothing was started, so there is nothing to resume``.

A refusal or stop inside an algorithm's run goes to the terminal and to that algorithm's ``pipeline.log``. A usage error, and a refusal before the run starts such as a held lock or a run id with another config, goes to the terminal only.

Configuration
-------------

``harl/configs/pipeline/thesis.yaml`` declares a run, and every key in it is commented. ``pipeline/config.py`` reads it and refuses an unknown key, a missing key, a wrong type and a ``schema_version`` other than 1. A config that fails is a usage error, with the first problem named. The config is frozen into the run when the run id is created, with its SHA-256, so nothing in it can change after a run has started.

.. list-table::
   :header-rows: 1
   :widths: 24 22 54

   * - Key
     - Shipped value
     - Meaning and rules
   * - ``schema_version``
     - ``1``
     - The file format. Only 1 exists.
   * - ``results_root``
     - ``results/pipeline``
     - Where run directories go, a path inside dc-rl. A smoke run uses the same name with ``-smoke`` added.
   * - ``env_config``
     - ``harl/configs/envs_cfgs/sustaindc_pipeline.yaml``
     - The environment every training stage shares, a path inside dc-rl. It is the A10 sourced physics stack with the ``trio_lockstep`` reward.
   * - ``seeds``
     - ``[1, 2, 3]``
     - Training seeds, a non-empty list of non-negative integers with no repeats. Each stage trains each seed in its own process. A seed sets the training only. Validation always runs at ``scenario_seed``.
   * - ``scenario_seed``
     - ``102``
     - The seed of the validation, selection and test months.
   * - ``prior_order``
     - ``[workload, cooling, battery]``
     - The order the prior stages run in. It must name each prior once.
   * - ``pair_order``
     - ``[[workload, battery], [workload, cooling], [cooling, battery]]``
     - The order the pair stages run in. It must list each of the three pairs once, each written in workload, cooling, battery order. The stages form a chain, so the order matters.
   * - ``partners``
     - ``{workload: rule, cooling: rule, battery: rule}``
     - What each agent does when it is not learning, ``rule`` or ``noop``. See :ref:`pipeline_partners`.
   * - ``rules.workload_floor_kw``
     - ``5000.0``
     - The floor of the peak-cap rule, and also the floor of the learning workload agent. Above 0.
   * - ``rules.cooling_setpoint_c``
     - ``15.0``
     - The cooling rule's target setpoint. It must lie in the plant's range, 15.0 to 21.6.
   * - ``rules.battery_recharge_soc``
     - ``0.5``
     - The state of charge below which the battery rule recharges. The rule fixes it at 0.5, and the loader refuses any other value.
   * - ``shared_hyperparameters.gamma``
     - ``0.995``
     - The discount, above 0 and at most 1. It applies to every algorithm.
   * - ``shared_hyperparameters.lr``
     - ``3.0e-4``
     - The actor learning rate, above 0. See :ref:`pipeline_lr`.
   * - ``shared_hyperparameters.critic_lr``
     - ``3.0e-4``
     - The critic learning rate, above 0.
   * - ``shared_hyperparameters.entropy_coef``
     - ``0.1``
     - At least 0. It applies to happo, haa2c and mappo only.
   * - ``shared_hyperparameters.pair_lr``
     - ``1.0e-4``
     - Replaces ``lr`` in the pair stages for each algorithm whose ``lr`` drives its policy.
   * - ``shared_hyperparameters.joint_lr``
     - ``1.0e-4``
     - Replaces ``lr`` in the joint stage for the same algorithms.
   * - ``entropy_schedules``
     - absent
     - Optional. A mapping of a prior name to ``{start, end}``, each a finite number of at least 0, with ``end`` at most ``start``. The listed priors must come first in ``prior_order``. A listed prior's learner trains before update ``u`` of the prior's ``U`` updates, ``u = 0`` to ``U - 1``, with ``entropy_coef = start + (end - start) * u / (U - 1)``, so the first update runs at ``start`` and the last at ``end``. A one-update stage runs at ``start``. Only happo, haa2c and mappo have the knob; for any other algorithm the stage record's ``entropy_schedules.note`` says it has no effect. The key is part of the config digest, and a config without it writes seed configs byte-identical to before. While it is set, the pipeline runs only preflight, baselines and the listed priors. Any other stage is a usage error, exit 2, before anything is written, however the command reaches it: without ``--until-stage``, by ``--from-stage``, ``--run-id``, a bare resume, the printed resume line or ``--dry-run``. How a pair or joint stage would treat a scheduled agent is undecided. See :ref:`pipeline_cooling_explore`.
   * - ``budget.prior``
     - ``updates: 100``, ``n_rollout_threads: 16``, ``episode_length: 1024``, ``eval_every_updates: 10``, ``retain_top_k: 5``
     - The budget of a prior stage. ``updates`` counts training updates. A stage's environment steps are ``updates`` times ``episode_length`` times ``n_rollout_threads``, which is 1,638,400 here. ``eval_every_updates`` is the validation interval. ``retain_top_k`` is how many eligible candidates a seed keeps. All are positive integers. A prior has no ``warmup_updates`` key, because it starts from random weights.
   * - ``budget.pair``
     - the same keys, with ``updates: 120`` and ``warmup_updates: 20``
     - The budget of each pair stage, 1,966,080 environment steps. ``warmup_updates`` is the number of leading updates that train only the new critic while every actor stays still. It must be below ``updates``, and the stage must still have at least one candidate validation event.
   * - ``budget.joint``
     - the same keys, with ``updates: 120`` and ``warmup_updates: 20``
     - The budget of the joint stage, with the same rules as ``budget.pair``.
   * - ``criteria.prior_bar_noop_fraction``
     - ``0.001``
     - At least 0. A prior headline passes its bar when its four-month bill is at most its own rule pairing's bill plus this fraction of the all-noop sum.
   * - ``criteria.team_min_months_below``
     - ``3``
     - An integer from 1 to 4. How many of the four months a pair or joint headline must beat its comparator in.
   * - ``criteria.team_demand_tolerance_c``
     - ``0.5``
     - At least 0, in cents. How far the billed demand charge may exceed the comparator's in any month.
   * - ``criteria.reconciliation_tolerance_c``
     - ``100.0``
     - At least 0, in cents, so $1. The largest gap between the wrapper's monthly bill and the plain simulator path.
   * - ``months.validation``
     - ``[0, 90, 181, 273]``
     - Month starts as init days of a non-leap year, here January, April, July and October. Training validates on these and selects checkpoints on them.
   * - ``months.selection``
     - ``[31, 120, 212, 304]``
     - February, May, August and November. A secondary readout.
   * - ``months.test``
     - ``[59, 151, 243, 334]``
     - March, June, September and December. Scored once, in the final stage. Each set holds exactly four calendar month starts, and the three sets may not overlap.
   * - ``traces.train``
     - ``Alibaba_CPU_Data_Hourly_1.csv``
     - The workload trace every stage before the final stage uses. A file name under ``data/Workload``.
   * - ``traces.heldout``
     - the unseen trace, named in the config only
     - The trace the final stage scores first. It must differ from ``traces.train``. See :ref:`pipeline_heldout`.
   * - ``wandb.mode``
     - ``online``
     - ``online``, ``offline`` or ``disabled``. ``--wandb-mode`` overrides it.
   * - ``wandb.project``
     - ``sustaindc-pipeline``
     - The W&B project.
   * - ``wandb.entity``
     - ``null``
     - The W&B entity, or ``null`` to use the logged-in account. Nothing in the config holds a credential.
   * - ``smoke.updates``
     - ``2``
     - The updates of a prior stage in a smoke run.
   * - ``smoke.pair_updates`` and ``smoke.pair_warmup_updates``
     - ``3`` and ``1``
     - The updates and warm-up updates of a smoke pair stage. The same checks as a real stage apply.
   * - ``smoke.joint_updates`` and ``smoke.joint_warmup_updates``
     - ``3`` and ``1``
     - The same for the smoke joint stage.
   * - ``smoke.n_rollout_threads``, ``smoke.episode_length``, ``smoke.eval_every_updates``
     - ``2``, ``64``, ``1``
     - They apply to every smoke stage.
   * - ``smoke.months``
     - ``[0]``
     - The validation month starts a smoke run scores. Each must be one of ``months.validation``.
   * - ``workers``
     - ``12``
     - A positive integer. The number of processes that score months in parallel, one month per fresh process. ``--workers`` overrides it.
   * - ``locked_records``
     - five A10 records
     - A mapping of a path inside dc-rl to a 64 digit lowercase hex SHA-256. These are the C1 gate and selection, the C2 transfer gate and selection and the physics baseline, all at scenario seed 102. Preflight and the report step check each one that is on the machine. See :ref:`pipeline_records`.

.. _pipeline_partners:

Partners and rules
------------------

Each agent has a noop and a rule. The ``partners`` mapping sets the mode of each agent for the stages where it is not learning. The shipped mode is ``rule`` for all three. The pipeline never tunes a rule parameter. The rules were calibrated in A10 beside the A8 battery, a different pairing from the one the pipeline trains in, and the report says so.

.. list-table::
   :header-rows: 1
   :widths: 14 26 60

   * - Agent
     - Noop, the reference action
     - Rule
   * - Workload
     - action 1, no shift
     - The simulator's own ``peak_cap`` rule at ``rules.workload_floor_kw``, called by the wrapper with the interval's cooling action.
   * - Cooling
     - action 1, hold the setpoint
     - Track the static setpoint ``rules.cooling_setpoint_c``, one degree per interval, from the 18 degree start.
   * - Battery
     - action 2, idle
     - Greedy with no floor. Discharge when the interval's net import, the facility load less PV and never below zero, is strictly above the billing running peak and charge remains. Otherwise charge while below ``rules.battery_recharge_soc``. Otherwise idle.

The cooling and battery rules live in ``harl/envs/sustaindc/partner_rules.py``, and the wrapper in ``harl/envs/sustaindc/pipeline_env.py`` applies them. ``sustaindc_env.py`` is unchanged. When the workload agent learns, its floor is the same ``rules.workload_floor_kw`` and peak context is on, so the learner's threshold is the larger of the pre-step running peak and that floor. Peak context beside a cooling agent is computed under the setpoint hold, while the real cooling action can differ. The report discloses this.

The reward
----------

One wrapper, ``pipeline_lockstep``, serves every training stage. It runs two simulators on the same weather, carbon, price and workload inputs, from the same random state:

- **M**, where the learners act and the partners follow their configured policy.
- **R**, where each learner is replaced by its reference action, workload 1, cooling 1 or battery 2, and the partners are the same as in M.

Each learner's reward is M's step reward minus R's. The step reward is the existing ``trio_lockstep`` team reward in ``utils/reward_creator.py``, unchanged. It is the bill increment including the change in the pending overrun charge, battery wear and refill, and then the overdue, clamp and capacity penalties at their configured weights. In a prior stage the one learner receives it. In a pair stage the two learners share it. In the joint stage all three share it.

R never sees the learners' actions, so the choice of R does not change which policy is best. It changes what a reward of zero means. In a prior stage zero means no better than that agent at its reference action beside the same partners. In a pair stage zero means no better than that pair at rest beside the same partner. In the joint stage zero means no better than all-noop. With every learner at its reference action, M and R are identical and the reward is exactly 0.0 at every step. The gates prove it.

Each actor sees its native observation, zero-padded to the widest learner's width in the stage. The critic sees M's three native observations in simulator order, then R's normalized running peak and R's state of charge, then a one-hot learner index.

Gates
-----

A gate runs before every training stage. It writes one record that names every check it ran, with ``name``, ``passed``, ``detail`` and ``values``, the months it ran and the SHA-256 of every seed config. A stage trains only on a record that says ``passed`` is true. A gate fails closed: a month job that raises fails its check with the error. A failed gate stops the pipeline with ``gate failed, nothing was trained`` and the failed checks. A failed gate record is a diagnostic, and the next attempt moves it aside.

Every gate uses only the validation and selection months, scored at ``scenario_seed``, on the training trace. No gate runs a test month or opens the held-out trace. Months run in a process pool, one job per month.

The **prior gate** checks:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Check
     - What it proves
   * - ``reference_zero``
     - With every learner at its reference action, the reward is exactly 0.0 at every interval of all eight validation and selection months.
   * - ``reconciliation``
     - With the learners acting at random, M's monthly bill through the wrapper equals a plain ``SustainDC`` driven by the same actions, within ``criteria.reconciliation_tolerance_c``, on each validation month.
   * - ``workload_rule_fidelity``
     - Only when the workload partner is a rule. The wrapper's rule equals the simulator's own ``peak_cap`` path, within 0.5 cents, and shifts the same workload at every interval.
   * - ``cooling_trajectory``
     - Only when the cooling partner is a rule. Its setpoints equal the expected trajectory.
   * - ``month_length``
     - Every drawn training month runs exactly its calendar length in 15 minute steps.
   * - ``seeded_months``
     - Two wrappers with the same seed draw the same months, and different threads draw different sequences.
   * - ``shapes``
     - Actor and critic observation and action shapes equal the generated config's.
   * - ``seed_configs``
     - The SHA-256 of each generated seed config is written into the record, and each config matches the environment arguments.

The **transfer gate** runs before each pair stage and the joint stage, on the frozen incoming actors. It checks:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Check
     - What it proves
   * - ``actor_files``
     - Each incoming actor file has the SHA-256 the stage that produced it named.
   * - ``native_widths``
     - Each incoming actor is its agent's native width, never a padded one.
   * - ``reconciliation``
     - The frozen incoming actors, played through the wrapper beside the third agent's partner, equal the plain path within the tolerance on each validation month.
   * - ``twin_logits``
     - Each padded actor is bit-identical to its native-width twin.
   * - ``reference_zero`` and ``shapes``
     - As in the prior gate.
   * - ``seed_configs``
     - As in the prior gate, with the incoming actors in each config.

The transfer gate also records the frozen set's bill, demand charge and strict eligibility for each validation month. Eligibility is recorded and never gates, because each incoming actor passed its own bar beside partners, not beside the other. A winner must still meet criterion c itself.

Training, selection and criteria
--------------------------------

**Training.** Each seed is one ``train_sustaindc.py`` process in a session of its own, with its own log. HARL's own output goes to the seed's ``train.log``, not to the terminal. The pair stages and the joint stage warm-start from ``init_actors``, each entry checked against its SHA-256. The first ``warmup_updates`` updates train only the new critic. Validation runs every ``eval_every_updates`` updates, so with the shipped budget the validations after updates 10 and 20 of a pair or joint stage are warm-up records and never candidates. The candidate events are numbered from 1, and each stage kind has ten of them under the shipped budget. A seed's clean exit needs exit code 0, one HARL run, the final ``last.json`` with the expected last validation event, and a candidates manifest with at least one candidate.

**A candidate is eligible** only under strict eligibility: every eligibility gate of the fixed-month validator in every month, with zero queue overflow, zero overdue steps, zero thermal clamp steps, zero capacity-exceeded steps and zero terminal backlog. Pipeline selection reads the validation report itself and never the runner's own ``eligible`` flag. A smoke run turns the five zero rules off, see :ref:`pipeline_smoke`.

**Within a run.** Among the strictly eligible events, the lowest restoration-adjusted bill, then the lowest maximum monthly grid peak, then the earlier event. The exported actor must equal that event's actor byte for byte. A bill here is the modeled tariff bill plus the cost of refilling the battery to its starting charge.

**Prior bar.** A run winner meets the bar when it is strictly eligible in every month, has zero clamp steps, and its four-month bill is at most its own rule pairing's bill plus ``criteria.prior_bar_noop_fraction`` times the all-noop validation sum. The rule pairing comes from the baselines. When no run winner meets the bar, the pipeline stops before the pair stages with ``no run winner meets the prior bar``. ``--continue-on-unready-prior`` takes the best winner forward anyway and writes the override into every later record. A smoke run does so without the flag.

**Across seeds.** Among the run winners that pass, the lowest bill, then the lower grid peak, then the lower seed, then the earlier event.

**Replay.** Each run winner is rescored from its saved actor, one month per fresh process, and every summary figure must equal the run's own report exactly. A mismatch stops the pipeline and never becomes a missing winner. The headline is also scored on the selection months, as a secondary readout that does not gate.

**Pair and joint criteria.** A pair or joint winner is judged against a frozen comparator, the incoming pair for a pair stage and the frozen chain trio for the joint stage. A smoke run relaxes these criteria, see :ref:`pipeline_smoke`. A real run judges:

- Criterion a: its four-month sum is below the comparator's, and it is below in at least ``criteria.team_min_months_below`` months.
- Criterion b: its billed demand charge is never above the comparator's by more than ``criteria.team_demand_tolerance_c`` in any month.
- Criterion c: every eligibility gate holds, with zero clamp steps, in every month.

The frozen chain trio is the three actors the pair chain leaves, run frozen together. The frozen priors trio is the three selected priors run frozen together. It is scored so the report can show what the pair chain added, and no criterion reads it. When every pair stage carried its inputs, the two trios are the same actors and are scored once.

**Warm-up check.** Every warm-up report must reproduce the frozen comparator within ``criteria.reconciliation_tolerance_c`` in every month, or the stage stops naming the seed and the month.

**Pair stages are judged on the validation months only.** They get the secondary readout on the selection months and no test arm of their own. Their effect on the test sets is read from the frozen chain trio against the frozen priors trio.

**Final stage.** It scores the arms on the test months, once, and judges the same criteria on each test set: the joint criteria a to c against the frozen chain trio, and each prior's bar against its rule pairing, with the margin taken from the all-noop sum of that same set. The arms are all-noop, all-rule, each prior headline in its pairing, the frozen priors trio, the frozen chain trio and the joint headline. A pair headline is never an arm. When no joint winner met criteria a to c, the joint arm is left out, and the report says so and gives the best validation figures instead. The two rule arms are crosschecked through the plain simulator path, which shares no code with the wrapper, within ``criteria.reconciliation_tolerance_c``.

The carry rule and the lineage
------------------------------

Every actor that goes forward is an ``ActorRef`` in ``pipeline/lineage.py``: the agent, the file's path relative to dc-rl, its SHA-256, the agent's native observation width, and the stage, seed and validation event that produced it. A prior's selection record names its headline under ``headline_actor``. A pair stage's selection record names the actors it started from, ``incoming``, the actors it hands on, ``carried``, and the carry kind, ``carry``.

The carry rule:

- ``carry`` is ``headline`` when the stage's criteria are met. Both headline actors go forward, and they must come from one seed and one event of that stage. Actors from different seeds or events are never combined.
- ``carry`` is ``incoming`` when no run winner meets the criteria. The incoming actors go forward unchanged, and the pipeline continues. This differs from a prior that misses its bar, which stops the pipeline. The report names every stage that carried its inputs.

``fold_lineage`` starts from the prior headlines and applies each pair record's ``carried`` in stage order. A record that does not start from exactly what the fold before it holds raises a lineage break. ``incoming_actors`` reads the records a stage depends on and folds them, so a pair or joint stage loads only what the records say. Before it loads anything, the stage proves the files on disk are the ones the records name. A byte changed in a carried actor stops the stage that would load it, naming the agent and the stage that produced it.

``--from-stage`` past a stage that never ran is refused. The refusal prints this line, whatever the stage, then a second line with the exact resume command, and exits with code 1:

.. code-block:: text

   refused: <from-stage> needs <stage>, which has no record

.. _pipeline_records:

Records, the manifest and the run directory
-------------------------------------------

Everything a stage writes is a write-once record. A record is written to a temporary file, synced and renamed into place, so it exists whole or not at all. It is made read only and registered with its SHA-256 in the algorithm's manifest. The record carries ``schema_version``, ``smoke``, its ``kind``, ``stage``, ``algo``, the ``overrides`` in force, and its ``inputs``, which are the config SHA-256, the algorithm and the SHA-256 of every source file. The shared records, the baselines and the shared final arms, leave the algorithm out, because every algorithm reuses them.

.. code-block:: text

   results/pipeline/<run-id>/
     run.json                  the frozen config text, its SHA-256 and the trace SHA-256 values, written once
     run.lock                  present only while a command holds the run
     shared/
       baselines/record.json   and the month records it lists
       final/                  all-noop and all-rule test records and their crosschecks
     <algo>/
       manifest.json
       pipeline.log
       configs/                the seed configs the stages wrote
       stages/
         prior-workload/       gate.json, seed-1, seed-2, seed-3, selection.json
         prior-cooling/
         prior-battery/
         pair-workload-battery/   transfer-gate.json, seed-1, seed-2, seed-3, selection.json
         pair-workload-cooling/
         pair-cooling-battery/
         joint/                transfer-gate.json, seed-1, seed-2, seed-3, selection.json
         final/                final.lock, one record per arm, set and month, verdicts-<set>.json
       report.md
       tb/                     pipeline-level TensorBoard

A smoke run uses ``results/pipeline-smoke/<run-id>/`` with the same layout. The ``results/`` folder is gitignored.

``run.json`` holds ``run_id``, ``created``, ``config_text``, ``config_sha256``, ``trace_sha256`` and ``cooling_plant``. ``config_text`` is the frozen yaml text, and ``config_sha256`` is that text's SHA-256. ``trace_sha256`` holds each trace's file name and SHA-256. ``cooling_plant`` is the plant the run resolved from its ``env_config`` when the run was created, defaults included, and the report's plant sentence comes from it. A ``run.json`` written before the key existed falls back to resolving ``env_config`` as it reads at report time. Each training stage folder holds one seed folder per seed, ``seed-N``, with ``train.log``, ``launch.json``, ``exit.json`` and HARL's own ``harl`` tree.

The manifest, ``<algo>/manifest.json``, is the one mutable file. It lists every record's SHA-256 by path relative to the run folder, and it holds the frozen inputs:

- ``git``, the SHA and dirty flag of the thesis repository that holds dc-rl and of the dc-rl repository. A checkout with no ``.git`` records a note instead, and a run goes on. Git is provenance and not a gate: a later difference prints one ``warning:`` line and the run continues. The first recorded value is kept.
- ``config``, both config hashes.
- ``source_digests``, the SHA-256 of every source file the run depends on.
- ``packages``, the versions of torch, gymnasium, numpy, pettingzoo, wandb and python.
- ``priors_from``, the absolute path given to ``--priors-from``, or null.
- ``started``, the time of the first invocation.

There are two config hashes, and they are different numbers. The SHA-256 in ``run.json`` is of the yaml text. ``inputs.config_sha256`` in every stage record is the SHA-256 of the parsed config. The manifest freezes both. The source files hashed are ``pipeline/**/*.py``, ``train_pipeline.py``, ``train_sustaindc.py``, ``sustaindc_env.py``, ``envs/**/*.py``, ``utils/**/*.py``, ``harl/**/*.py``, the pipeline config ``harl/configs/pipeline/thesis.yaml``, every algorithm yaml under ``harl/configs/algos_cfgs/``, the environment yaml the config names in ``env_config``, and the data files that yaml names. The data files are the training trace ``data/Workload/<traces.train>``, then each key of the environment yaml that names a file, read as the simulator reads it, with the simulator's default for a key the yaml leaves out: ``workload_file`` under ``data/Workload/``, the weather file of ``location`` under ``data/Weather/``, which PV reads too, ``cintensity_file`` under ``data/CarbonIntensity/`` or the location's own file when it is empty, ``pricing.config_file`` and, for a ``time_series`` model, the ``csv_file`` its parameter file names, and ``dc_config_file`` under ``utils/``. The held-out trace is named by ``traces.heldout`` alone and is never hashed. An environment yaml that names it, a file outside dc-rl, an unknown ``location``, a yaml that cannot be read and a config with no readable ``traces.heldout`` each stop with a named reason. Documentation and test files are not hashed.

The locked records are the five A10 records under ``results/matched-evaluations/`` that ``locked_records`` pins. They are read only. Preflight checks each one that is on the machine, and the report step checks them again before it writes anything, because they must not change while a run is in progress. A file that is not on the machine is skipped and reported. A changed file stops the run, naming it and both SHA-256 values.

.. _pipeline_lock:

The run lock
------------

``run.lock`` in the run directory is created exclusively, after the run folder exists and before any other file is written. It is held for the whole invocation, so every algorithm of an ``--algo`` list runs under one lock, and it is released after the last one. A lock records the holder's pid, host and start time. ``--dry-run``, ``status`` and ``compare`` take no lock and write nothing.

- A live holder on this host, or any holder on another host, refuses the new command with ``refused: run directory is locked by pid <pid> on host <host>``. The lock cannot prove a holder on another host dead, so it always refuses. When the refused command had picked the run itself, with no ``--run-id`` and no ``--new-run``, the line continues ``. This command resumes the newest unfinished run, <run-id>. Pass --new-run to start a separate run instead``. A second bare command is refused because it picks the same unfinished run as the first, and ``--new-run`` starts a separate one. A command with ``--run-id`` gets the first part only.
- A holder on this host that is gone, or a lock file that cannot be read, is a stale lock. The command stops, and prints the exact command with ``--break-stale-lock`` added, until you pass ``--break-stale-lock``, which moves the lock aside to ``run.lock.stale-<YYYYmmdd-HHMMSS>`` and takes a new one.
- Ctrl-C stops the seeds, releases the lock and exits with code 130.

.. _pipeline_resume:

Resume and the named stops
--------------------------

A rerun resumes. Which run it resumes depends on the flags:

- With no ``--run-id`` and no ``--new-run``, the command looks under the results root, ``results/pipeline/`` or ``results/pipeline-smoke/`` for ``--smoke``, for a run whose ``run.json`` holds the SHA-256 of this config's text and the same smoke flag, and that is unfinished. A run is unfinished when at least one requested algorithm has no ``report.md``. The newest such run, by run id, is resumed. The first banner says ``resuming run <run-id> started <time>; pass --new-run to start a fresh run instead`` and the next line, ``resume command:``, gives the exact command that resumes it, with ``--run-id`` added. ``--dry-run`` says ``would resume`` instead.
- With ``--run-id ID``, the command resumes that run when it exists, and says ``resuming run <run-id> started <time>``. It creates the run when it does not exist. A run id that holds another config is refused, and so is one of the other kind, smoke or real.
- With ``--new-run``, the command never resumes. It always starts a fresh run. Combined with ``--run-id`` it is a usage error.
- A run whose requested algorithms all have a ``report.md`` is finished, so the same command then starts a new run. A run of another config, or of the other kind, is never picked.
- A new run id is made from the second the run starts. A command that makes an id already held by a run it did not pick is refused with ``run id <run-id> is already in use, by a run that started in this same second. Try again in a moment, or name the run with --run-id``.

Every message that talks about resuming, an interrupt, a stop or a stale lock prints the exact command: ``python train_pipeline.py --config C`` followed, each only when the original command had it, by ``--algo``, ``--smoke``, ``--priors-from``, ``--wandb-mode``, ``--workers``, ``--continue-on-unready-prior`` and ``--allow-continuous-adapter``, and ending with ``--run-id ID``. ``--from-stage``, ``--until-stage``, ``--dry-run``, ``--new-run`` and ``--break-stale-lock`` are left out, because a resume runs every stage that is not done. A refusal or stop inside an algorithm's run is followed by ``after the cause is fixed, resume with:`` and that command. A run started with ``--until-stage`` therefore needs it typed again on every resume. With ``entropy_schedules`` set, the printed line is refused with exit 2 until it is.

A stage is done when its ``selection.json`` exists, is registered in the manifest, matches the registered SHA-256, has the same smoke flag as the run, and carries the same inputs as today: the config SHA-256, the algorithm and every source digest. A record carries the inputs its stage started with, and a stage whose sources changed before its record was written stops and writes no record. A pair or joint stage is done only when the SHA-256 of each incoming actor also equals the one named by the record of the stage that produced it. A done stage is skipped. Nothing is overwritten.

- A record that exists but was never registered comes from a crash between the write and the registration. It is moved aside and written again, from the same verified inputs.
- A seed with a clean exit stays when its ``launch.json`` was written with the seed config the stage pins today, by ``config_sha256``. A seed with no clean exit, or one launched with another seed config, is moved aside whole to ``seed-N.aborted-<YYYYmmdd-HHMMSS>`` and trained again from scratch. A seed that is still running on this host, or was launched on another host, stops the stage and is never touched.
- Retraining a seed is not known to give the same weights as the first training. It was not measured, and threads, the GPU and the operating system can each change the arithmetic. What the pipeline guarantees is that every reported winner is replayed exactly from its saved actors before any figure of it is used, so a retrained seed can change which candidate wins, never the figures reported for the one that does.
- The final stage keeps ``final.lock``, created exclusively and never removed. An existing lock means the stage is resuming. Each arm, set and month is scored in its own process and written as its own record. A resume scores only the records that do not exist yet. A written record is never scored again. An output that exists but was not scored from the request the stage builds stops the stage, and a person sets it aside by hand.
- Preflight runs at the start of every real invocation.

The named stops, each ending the command with exit code 1:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Stop
     - Cause
   * - ``input source_digests differs from the one its record was written with``
     - A source file changed since the record was written. The line counts the files and names the first five.
   * - ``source files changed while the stage ran, so no record was written``
     - A source file changed between the start of the stage and the write of its record, a crosscheck or a verdict. The line counts the files and names the first five. Restore them and run the same command, or start a new run with ``--new-run``.
   * - ``a candidate report cannot be judged``
     - A seed's validation report does not cover exactly the configured validation months. The line names the seed, the event, the months found, the configured months, and what is missing, extra, repeated or on another init day. ``prior_bar`` is not met for the same reason.
   * - ``figures of the month scorer and of the transfer gate differ by a cent or more``
     - A pair or joint stage scored its frozen pair or frozen chain trio and its transfer gate simulated the same months, and a bill, adjusted bill or demand charge differs by a cent or more. The criteria judge the gate's copy and the report prints the scorer's, so the stage stops after the gate and before any seed trains. The report stops on a record where they differ, too. Less than a cent apart is the same figure.
   * - ``input config_sha256 differs from the one its record was written with``
     - The config that the stage sees is not the one the record was written with.
   * - ``input algo differs from the one its record was written with``
     - The record belongs to another algorithm.
   * - ``input config_file_sha256 differs from the one its record was written with``
     - Preflight found that the manifest froze another config text than ``run.json`` holds.
   * - ``input packages differs from the one its record was written with``
     - The version of torch, gymnasium, numpy, pettingzoo, wandb or python changed since the manifest froze it. The line names the ones that changed.
   * - ``input priors_from differs from the one its record was written with``
     - The run started with one ``--priors-from``, or none, and this command has another.
   * - ``input incoming differs from the one its record was written with``
     - A finished pair or joint stage started from a frozen incoming pair, or a frozen chain trio, that is not what the selection records fold to today, or one of its actor files does not verify. The final stage raises it too, when the joint record's frozen chain trio is not what the records fold to today. The line says which.
   * - ``gate failed, nothing was trained``
     - A gate check failed. The failed checks follow.
   * - ``no run winner meets the prior bar``
     - Every seed missed its bar, or has no eligible event.
   * - ``the replay of event N differs from the run's own report``
     - A replayed month did not reproduce the run's figures exactly.
   * - ``did not exit cleanly``
     - A seed ended without a clean exit. The seed and the reason follow.
   * - ``the warm-up report of event N does not reproduce the frozen incoming actors``
     - A warm-up report is further from the gate's bill than the tolerance. The line names the seed and the month, and gives the gap in cents.
   * - ``incoming actor files do not match the records that named them``
     - A pair stage is about to train and an incoming actor file changed, or is missing. A joint stage says ``incoming actor files do not match their records``. The final stage has its own text, ``actor files do not match the records that named them, so nothing was scored``, and the figures it names follow.
   * - ``the baselines record is missing``
     - A stage ran before the baselines stage. Run ``baselines`` first.

.. _pipeline_smoke:

Smoke
-----

The smoke run is a tiny pass through every stage that rehearses the whole chain. It uses the budgets in the config's ``smoke`` block and writes into ``results/pipeline-smoke/``. The command is:

.. code-block:: bash

   python train_pipeline.py --config harl/configs/pipeline/thesis.yaml --smoke

- Every record is marked ``smoke``. A smoke record can never feed a real run. A real invocation that names a smoke run id is refused with ``run <run-id> is a smoke run, and this invocation is a real run``, and the same rule applies the other way round.
- Smoke never scores a test set and never opens the held-out trace. ``run.json`` records ``null`` for the held-out SHA-256. The final stage rehearses its mechanics on the smoke months of the training trace, one validation month by default, as the set ``rehearsal``, and writes ``verdicts-rehearsal.json``. A smoke run directory holds no test-set figure.
- Preflight still checks that the held-out trace exists, with ``os.path.exists`` only. It does not open it.
- The gates stop each fixed-month check at ``smoke.episode_length`` intervals. The frozen months of the transfer gate and the month-length check always run whole months. The selection readout uses the first selection month.
- A smoke run turns an online ``wandb.mode`` into offline, unless ``--wandb-mode`` says otherwise.

A smoke run trains a few hundred steps, so its policy sits near initialization, drives the setpoint to a bound and clamps on every later step. A stage that no candidate can pass would prove nothing about the stage, so a smoke run relaxes three rules, and says so in the ``overrides`` of its records and in the report's Overrides section:

- The five ``require_zero_*`` gates of the fixed-month validation are off: ``require_zero_queue_overflow``, ``require_zero_overdue_steps``, ``require_zero_thermal_clamp_steps``, ``require_zero_capacity_exceeded_steps`` and ``require_zero_terminal_backlog`` (``_validation_block`` in ``pipeline/config.py``). A candidate that clamped is eligible, so the smoke arms table can show Eligible yes for an arm that clamped. A real run turns all five on.
- Criteria a to c of the pair and joint stages are relaxed. Criteria a and b hold whenever the result has months, and criterion c asks only that every month is strictly eligible. The best eligible winner goes forward whatever it bills.
- A prior that misses its bar goes forward anyway, as if ``--continue-on-unready-prior`` had been typed, and the override note is still written. ``train_pipeline.py`` sets it for every smoke run, so the printed resume command repeats the flag only when you typed it.

Strict eligibility is not relaxed. Every month must still report its four gate readings, queue overflow, overdue steps, clamp steps and capacity-exceeded steps, present and finite, before the rules above decide.

The HAPPO smoke run and its kill and resume rehearsal have passed on the lab, see "Where it stands". Keep the terminal output and ``pipeline.log`` of any smoke run you rely on.

.. _pipeline_heldout:

The held-out trace
------------------

The held-out trace is a real workload trace the agents never train on. It is named only by the config key ``traces.heldout``. Before the final stage, only the config and ``run.json`` name it.

- Preflight checks that it exists with ``os.path.exists`` and never opens, reads or hashes it. No message names the file, only the folder.
- A real run hashes it once, when the run id is created, and records the SHA-256 in ``run.json``. A config that sets ``entropy_schedules`` never reaches the final stage, so its real run records ``null`` instead, as smoke does, and never opens the file. The final stage hashes it once more, compares the digest with ``run.json``, and scores nothing when they differ: ``the held-out trace has SHA-256 <actual>, and run.json recorded <recorded>. It is not the trace the run was frozen with, so nothing was scored``.
- The source digests skip it. The seed configs always train on ``traces.train``. The report prints the SHA-256 digest ``run.json`` recorded and never names the trace.
- The final stage scores two sets, once each, on the test months March, June, September and December. The held-out trace carries the headline verdict. The same months on the training trace are reported beside it, labelled previously viewed, not held out, because training draws from those months and earlier stages scored them. The report never calls the second set held out.
- The rule floor, the cooling rule and the learner floor were picked on the training trace. They stay fixed on the held-out trace, which is part of what the test measures. The held-out trace tests unseen load only, because weather, carbon and tariff for those months appear in training.

Job-source runs
~~~~~~~~~~~~~~~

A run whose environment yaml sets ``workload.source`` to ``job_trace`` or ``job_generator`` (:doc:`jobworkload`) uses the same config schema. ``traces.train`` and ``traces.heldout`` then name the two portion files of a prepared dataset, bare names directly under ``data/Workload``, and ``pipeline_env_args`` puts the phase's portion in ``jobs.portion_file`` instead of ``workload_file``. ``traces.train`` must be the training portion the dataset manifest records, and ``traces.heldout`` must be named like one of the dataset's held-out portions, ``<dataset_id>-h-<12 hex digits>.csv.gz``. Preflight checks both names before any training and never opens the held-out file. The thesis config and its environment are utilization runs and do not change.

- Every rule above applies to the held-out portion unchanged: only ``traces.heldout`` and ``run.json`` name it, the source digests skip it, a real run hashes it once and the final stage hashes it again, smoke never opens it, and the report prints its SHA-256, never its name.
- The source digests also hash the dataset manifest (``jobs.dataset``), the power table (``jobs.power_table``) and, for a generated dataset, the spec file its manifest records.
- The run stops with a named reason, never naming the file, when ``jobs.portion_file`` or ``jobs.dataset`` in the environment yaml is the held-out portion, when any string in the manifest holds its name, when the manifest cannot be read, or when a job source has no ``jobs`` block or no ``jobs.dataset``.
- The gates check that each seed config trains on ``traces.train`` through ``jobs.portion_file``, and the gate record's ``workload_file`` field holds the portion's name.

The report adds one disclosure for a job source. A ``job_trace`` run says: "Job portions loop onto the simulator's calendar. The test jobs are unseen, but the four test months replay most of one held-out portion at different phases, under different weather, carbon and tariffs, so they are not four independent job samples." A ``job_generator`` run says instead: "The jobs come from the job-type generator, not an observed trace. The test jobs are new draws from the same generator spec as the training jobs. The 365-day held-out portion maps onto the calendar by second of the year, so each test month is scored on its own stretch of it, not on a replay at another phase."

TensorBoard and W&B
-------------------

Each training seed writes TensorBoard files and, when W&B is not disabled, mirrors every scalar to a W&B run. The project comes from ``wandb.project``, the group is the pipeline run id, the job type is the stage, and the run name is ``<stage>-<algo>-s<seed>``. At each validation event a run logs the per-month and four-month bill, largest grid peak, demand charge, clamp and capacity steps, and eligibility, with the stage's reference lines at the same steps so they overlay. A pair stage also logs its frozen incoming pair, and the joint stage its frozen chain trio.

A seed trained with ``entropy_schedules`` also logs ``train/update/actor/<agent>/entropy_coef`` at every update: the coefficient that update trained with, named by the learner, ``dc`` for the cooling agent. The other per-actor charts, ``train/update/actor/<name>/...``, take their names from the environment's ``agents`` list, which always holds all three agents, so actor ``i`` is labelled with the ``i``-th of them: a prior's one actor shows as ``ls``, whichever agent it is. ``train/agent0/...`` is the unambiguous series. A seed's ``logs/summary.json`` holds only ``add_scalars`` output (tensorboardX 2.6), so read these series from the event files or W&B.

The baselines stage logs two more runs in the same group, ``baseline-noop`` and ``baseline-rule``, with job type ``baseline``. They write the same validation metric names the learners write, so their constant values overlay every learning curve. The report stage logs a summary run with job type ``pipeline``, whose tables hold the scored sets. The pipeline's own TensorBoard files are in ``<algo>/tb/``.

W&B is a side channel. A failure at start, log, table or finish is reported once through the console and the log, and the run goes on with TensorBoard alone. It never changes training, selection or any local output. With ``--wandb-mode disabled`` W&B is never imported, and ``tests/test_pipeline_tracking.py`` checks that in a fresh interpreter. In ``online`` mode preflight stops when no login is found, with the exact text:

.. code-block:: text

   run `wandb login` on the lab

A login is found when ``WANDB_API_KEY`` is set, or the netrc file, ``~/.netrc``, has a ``machine`` entry for the host W&B is configured for. The configured host is the one in ``WANDB_BASE_URL``, else the ``base_url`` in W&B's global settings file (``$WANDB_CONFIG_DIR/settings``, by default ``~/.config/wandb/settings``), else the one in the working directory's ``wandb/settings``, the order W&B reads them in. With no configured host, an entry for either default host counts, ``api.wandb.ai`` or ``api.forge.coreweave.com`` (``wandb_hosts`` in ``pipeline/tracking.py``). The check only looks, and only in ``online`` mode. No credential is read into a log, a record or a config.

.. _pipeline_lr:

Learning rates
--------------

``lr`` and ``critic_lr`` are 3e-4 in every prior stage, for every algorithm. In the pair stages and the joint stage, ``pair_lr`` or ``joint_lr``, 1e-4, replaces ``lr`` for each algorithm whose ``lr`` drives its policy. ``critic_lr`` is never changed by them. Every other algorithm key stays at its yaml value, and each run's manifest holds the full resolved config of every seed. The table says where each rate lands, from reading the code, and what the algorithm yaml's own default was.

.. list-table::
   :header-rows: 1
   :widths: 12 26 24 18 20

   * - Algorithm
     - What ``lr`` sets
     - What ``critic_lr`` sets
     - Yaml default, lr and critic_lr
     - Pair and joint lr
   * - happo
     - Actor Adam, built in ``on_policy_base.py``, stepped in ``happo.py``
     - ``VCritic`` Adam
     - 3e-5 and 3e-5
     - 1e-4
   * - haa2c
     - Actor Adam, stepped in ``haa2c.py``
     - ``VCritic`` Adam
     - 5e-4 and 5e-4
     - 1e-4
   * - mappo
     - Actor Adam, stepped in ``mappo.py``
     - ``VCritic`` Adam
     - 3e-4 and 3e-4
     - 1e-4
   * - hatrpo
     - Builds the same Adam but never steps it. The policy moves by a conjugate gradient step and a line search in ``hatrpo.py``, sized by ``kl_threshold``.
     - ``VCritic`` Adam
     - 3e-4 and 3e-4
     - stays 3e-4, because ``lr`` never moves the policy, so changing it would have no effect
   * - hasac
     - Actor Adam, stepped in ``off_policy_ha_runner.py``
     - ``SoftTwinContinuousQCritic`` Adam
     - 5e-4 and 5e-4
     - 1e-4, with the entropy temperature ``alpha`` fixed at its yaml value 0.001
   * - had3qn
     - The Q-network is the policy, Adam in ``had3qn.py``
     - ``DiscreteQCritic`` Adam
     - 5e-4 and 1e-3
     - 1e-4
   * - haddpg, hatd3, maddpg, matd3
     - Actor Adam
     - ``ContinuousQCritic`` or ``TwinContinuousQCritic`` Adam
     - 5e-4 and 1e-3
     - 1e-4, opt-in only

``gamma`` is 0.995 for every algorithm. ``entropy_coef`` is 0.1 and is written only for happo, haa2c and mappo, because no other algorithm yaml has the key. hatrpo has no such key, and hasac keeps its fixed ``alpha``. ``use_linear_lr_decay`` is false in every one of these algorithm yaml files, so no decay moves these rates. With one learner, happo and mappo both reduce to PPO, so under the shared settings their priors differ only in the yaml keys those settings leave alone. The report says so. A config may also set ``entropy_schedules``, which replaces this fixed ``entropy_coef`` for a listed prior's learner with a falling one; see :ref:`pipeline_cooling_explore`.

.. _pipeline_cooling_explore:

The cooling exploration
-----------------------

``harl/configs/pipeline/thesis-cooling-explore.yaml`` trains the cooling agent alone, to see whether it learns a better policy than the rule when it explores early and commits late. It is ``thesis.yaml`` with three keys changed: ``env_config`` names ``harl/configs/envs_cfgs/sustaindc_pipeline_cooling_explore.yaml``, ``prior_order`` puts cooling first, and ``entropy_schedules: {cooling: {start: 0.1, end: 0.001}}`` lowers the cooling learner's coefficient linearly over its 100 updates. The environment is ``sustaindc_pipeline.yaml`` with one key added, ``cooling_plant.setpoint_step: fixed``. ``tests/test_pipeline_config.py`` pins both sets of differences, and that every prior-cooling seed config differs from the thesis run's only in ``algo.entropy_schedules`` (happo, haa2c and mappo) and ``env_args.cooling_plant.setpoint_step``. ``thesis.yaml`` and ``sustaindc_pipeline.yaml`` are unchanged.

``cooling_plant.setpoint_step`` chooses how a cooling action moves the CRAC setpoint. ``escalating``, the default, is upstream's: repeated up presses move it further each time, so the fourth up press in a row moves 2 degrees and the fifth 3, while a down press always moves 1. ``fixed`` moves it by exactly the action's delta, one degree per press. The rule and noop months score the same bill under both settings, which ``tests/test_setpoint_step.py`` checks on January.

Run it on the lab, in tmux, when no other run is live:

.. code-block:: bash

   python train_pipeline.py --config harl/configs/pipeline/thesis-cooling-explore.yaml \
     --algo happo --until-stage prior-cooling --new-run --continue-on-unready-prior

Its scope is the cooling prior. While ``entropy_schedules`` is set, every stage after ``prior-cooling`` is a usage error with exit code 2, before anything is written, so the printed resume line, which leaves ``--until-stage`` out, is refused. Resume by adding ``--until-stage prior-cooling --run-id <run-id>`` to the command. When no seed meets the prior bar, the rule in "Training, selection and criteria" above, ``--continue-on-unready-prior`` still lets prior-cooling write its selection record, with the best seed's winner as a headline below the bar, so the run ends with exit 0 and a record to compare. Nothing goes forward from it, because no later stage runs. When no seed has a strictly eligible event at all, the stage stops with exit 1 and writes no selection record, with or without the flag; that is still a valid outcome. ``--priors-from`` is not used: it marks every prior done, prior-cooling included, so nothing would train. A real run of this config never opens the held-out trace: ``run.json`` records its SHA-256 as ``null``, as a smoke run does, because the scope never reaches the final stage, the one stage that reads it.

.. _pipeline_ablation:

The ablation
------------

``--algo`` selects the algorithm. A comma list runs those algorithms one after another under one run id, and the config of a run id is frozen, so every algorithm of one run id uses the same config. A run id cannot be adapted after one algorithm's results have been seen. The baselines stage, the ``baseline-noop`` and ``baseline-rule`` chart runs and the all-noop and all-rule final arms run once per run id, in ``shared/``, and every algorithm reuses them. Each algorithm trains its own priors by default, because an actor cannot warm-start a different family.

Every algorithm of one run id must also run on the same source files. Each record holds the source digests: the SHA-256 of the pipeline code, the simulator, HARL, the environment yaml the config names in ``env_config`` and every data file that yaml names. A change to any of them stops the next stage of that run id with a source drift stop, and the shared baselines record is the first one an added algorithm meets. So any source change splits the ablation across run ids, and ``compare`` ranks the algorithms of one run id only. It never compares run ids, and no figure of one run id is ranked against another's. An algorithm can be added to an existing run id with ``--run-id`` only when no source file has changed since that run started. The real HAPPO run that started on 2026-12-12 runs on a checkout from before the water switch changed ``envs/dc_gym.py``, ``envs/sourced_cooling_plant.py``, ``utils/make_envs_pyenv.py`` and ``harl/envs/sustaindc/metrics.py``, so an algorithm on today's sources needs a run id of its own.

Off-policy memory at real budgets. These are estimates from the buffer code and one measurement of the pipeline environments, not measurements at real budgets. A joint seed of hasac or had3qn holds a 1,000,000-row replay buffer of about 3.7 GB, which fills by mid-stage, beside 16 environment workers of about 5.2 to 5.9 GB and a trainer of about 1 GB. Three joint seeds take about 30 to 33 GB with the environment workers included, a pair stage about 26 to 29 GB and a prior stage about 20 GB. The four continuous algorithms keep the same buffer on the host and put only their networks on the GPU. That fits the 61 GB lab machine when the run is alone on it, and does not fit beside another run. Run the off-policy algorithms one at a time, and never beside another run on the lab machine. Nothing in the code stops two run ids from running at once: ``run.lock`` holds one run id only. Watch the memory of the first real joint stage. An out-of-memory kill shows ``-9`` in the seed's ``exit.json`` and stops the stage by name, and a resume retrains only the seeds without a clean exit, so the cost is time, not a wrong figure.

Today the status is:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Algorithms
     - Status
   * - happo, hatrpo, haa2c, mappo
     - Ready. A real run and a smoke run accept them.
   * - hasac, had3qn
     - Run through the ported off-policy runner. A real run and a smoke run accept them. The lab smoke runs of both passed.
   * - haddpg, hatd3, maddpg, matd3
     - Run behind ``--allow-continuous-adapter``, through the three-bin adapter. A real run and a smoke run accept them with the flag. Only maddpg has a lab smoke run, and it passed. haddpg and hatd3 train in ``OffPolicyHARunner``, which no lab smoke has run with the adapter, and matd3 shares maddpg's runner class but not its algorithm. The Mac tests in ``tests/test_continuous_adapter.py`` cover all four.

What the six off-policy algorithms do differently from the on-policy four:

- **The runner.** hasac, had3qn, haddpg and hatd3 train in ``OffPolicyHARunner``, and maddpg and matd3 in ``OffPolicyMARunner``. They take current battery timing, fixed-month validation with candidate retention, ``init_actors`` warm start and ``actor_warmup_updates`` in the runner, and hasac and had3qn pass the same checks as the on-policy four. Only their render path still raises ``NotImplementedError`` under current timing.
- **Validation counts steps.** ``train.eval_interval`` is in environment steps of the training loop, ``eval_every_updates x episode_length x n_rollout_threads``, 163,840 with the shipped budget, where the on-policy runners count updates.
- **The warm-up counts steps too.** In a pair or joint stage the budget's 20 warm-up updates are held as 327,680 environment steps. During them only the critics and their targets train: hasac's actors and temperatures stay still, and so do the actors and target policies of haddpg, hatd3, maddpg and matd3. The validations in that window are warm-up records. had3qn takes no warm-up. A warm-started had3qn validates once before its first update, which is its one warm-up record, so all twelve scheduled validations of a pair or joint stage are candidates. hasac has ten candidates, so its ``models/last/last.json`` says event 10, and had3qn's says 12.
- **No legacy evaluation environments.** ``seed_config`` sets ``eval.use_eval`` to false for all six, real runs and smoke runs alike, because fixed-month validation replaces the legacy evaluation that is the only reader of those environments. Building them for nothing was measured at about 4 GB and 64 to 75 s per seed for hasac and had3qn. The four opt-in yamls ask for 20 evaluation threads, and were not measured. No on-policy config moves the key.
- **A random fill before training.** The runner fills the replay buffer with ``train.warmup_steps`` random environment steps, 10,000 in each of the six yamls, and a real seed config keeps that value. The fill comes on top of the budget, so an off-policy seed consumes 1,648,400 steps in a prior stage and 1,976,080 in a pair or joint stage, 0.6% and 0.5% more than the 1,638,400 and 1,966,080 of an on-policy seed. The report of an off-policy algorithm discloses it, with figures worked out from that run's own budget and algorithm yaml: a smoke run gets the smoke figures, and the report of an on-policy algorithm has no such sentence.
- **The smoke schedule.** The yaml's ``train_interval`` of 2,048 and ``warmup_steps`` of 10,000 are longer than a smoke stage, so a smoke stage would validate and never update. In a smoke seed config of the six only, ``train_interval`` is the smoke ``episode_length`` and ``warmup_steps`` is the smallest whole number of updates' worth of steps that holds one batch. A real seed config never moves either key.
- **The three-bin adapter, for haddpg, hatd3, maddpg and matd3.** A learner acts on ``Box(-1, 1, (1,))`` and ``three_bin`` in ``harl/utils/action_adapters.py`` plays the value as an action: 0 below -1/3, 2 above 1/3, and 1 otherwise, -1/3 and 1/3 included. A NaN raises ``ValueError``, a departure from the spec's "otherwise action 1", which would have played an undefined value as no action. The environment wrapper applies it with ``pipeline_lockstep.action_adapter: three_bin``, and validation, the transfer gate and the month scorer quantize in the actor (``ThreeBinActor``) on the environment without the adapter, so one function is the only rule that turns an action into a bin. The policy learns a continuous signal that the environment quantizes, a different control problem, so the report and ``compare`` keep these four in a table of their own and never rank them against the discrete algorithms.
- **The GPU.** The four opt-in yamls keep ``cuda: True``, so they train on the GPU. Fixed-month validation plays a CPU copy of each policy (``cpu_validation_agent``), so the runner, the gate and the scorer share CPU arithmetic.

Without ``--allow-continuous-adapter`` the four continuous algorithms are a usage error with exit code 2, in a dry run too. For haddpg the line is ``usage error: haddpg acts on continuous actions and runs only behind the three-bin adapter. Pass --allow-continuous-adapter to use it``. A ``--dry-run`` of any algorithm prints a plan and the seed configs.

``--priors-from`` reuses another run's priors when the actor classes match, and refuses otherwise. It reuses priors only. The report's Gates notes name the run the priors came from and say in plain words whether that run's config SHA-256 equals this run's and whether its physics source files do: ``envs/``, ``utils/``, ``harl/envs/``, ``data/``, the environment yamls, ``sustaindc_env.py``, and this run's environment yaml and data files wherever they sit. This run's side is the source digests its manifest froze. A difference is disclosed and never refuses the prior.

Troubleshooting
---------------

**A stale lock.** The line is ``refused: stale run lock in <run-id>, pid <pid> on host <host> is not running. Resume with:`` followed by the exact command with ``--break-stale-lock`` added, or it says the lock file cannot be read. Check that no ``train_pipeline.py`` for that run is alive, then run that command. The old lock is moved aside to ``run.lock.stale-<time>`` and nothing is deleted. A lock held by another host always refuses and ``--break-stale-lock`` does not apply to it. Confirm on that host that the process has ended, then move ``run.lock`` aside by hand. A live holder reads ``refused: run directory is locked by pid <pid> on host <host>``, followed, for a bare command, by ``. This command resumes the newest unfinished run, <run-id>. Pass --new-run to start a separate run instead``. Wait for it, stop that command, or pass ``--new-run`` to start a separate run.

**A source drift stop.** The line is ``input source_digests differs from the one its record was written with`` followed by the count and the first five files. A file the run depends on changed after the record was written, so the stage will not trust the record. Do not sync code to the lab while a run is in progress. Restore the files to what they were, check them against the ``source_digests`` in ``<algo>/manifest.json``, and resume. If the change is meant, start a new run with ``--new-run``, because the old records belong to the old sources. Without ``--new-run`` the bare command picks the unfinished run again and stops at the same place.

**An input mismatch.** ``input config_sha256 differs`` means the config differs from the one the record was written with. ``input algo differs`` means the record belongs to another algorithm. ``input packages differs`` means a package version, or the python version, changed since the manifest froze it. ``input incoming differs`` means a finished pair or joint stage, or the final stage reading the joint record, started from actors that are not what the selection records fold to today, or an actor file does not verify. ``input priors_from differs`` means the run started with one ``--priors-from`` and this command has another, and its line ends ``A resume keeps the original: pass the same --priors-from, or start a new run with --new-run``. For each, restore what the manifest froze, or start a new run with ``--new-run``.

**A different config under an existing run id.** The line is ``run <run-id> was created with a config whose SHA-256 is <a>, and the config given has SHA-256 <b>. A run id keeps its config: pass the original config, or start a new run with --new-run``. Pass the config the run was created with, or drop ``--run-id`` and add ``--new-run``. The frozen text is in ``run.json``. A command with no ``--run-id`` never meets this line, because it only resumes a run of its own config.

**A lineage refusal.** The line is exactly ``refused: <from-stage> needs <stage>, which has no record``, for example ``refused: pair-cooling-battery needs prior-workload, which has no record``. A pair or joint stage loads only the actors that the records of earlier stages name, and one of those records does not exist. Run the earlier stage, or start without ``--from-stage``. Other lineage errors print ``refused: <stage>: <error>``.

**A W&B login stop.** The line is ``stopped: preflight: run `wandb login` on the lab``. Run ``wandb login`` on the lab, or pass ``--wandb-mode offline`` or ``--wandb-mode disabled``.

**A smoke record in a real run.** Either the run id belongs to a smoke run, which reads ``run <run-id> is a smoke run, and this invocation is a real run``, or a record read as real input is a smoke record, which reads ``a smoke record cannot be used as real input``. A smoke record never feeds a real run. A real command with no ``--run-id`` never picks a smoke run. Start the real run without that run id and, for priors, name a real run in ``--priors-from``.

**Too few CPUs.** ``each seed runs N rollout threads, and this machine has K CPUs. Run on the lab, or lower the budget in the config``. A real run needs the lab. ``workers is W, and this machine has K CPUs. Pass --workers N with N at most K`` is the same check for the scoring processes.

**A seed that is still running or came from another host.** The stage stops, names the seed, its pid and its host, and touches nothing. Wait for the seed, or confirm on its host that it has ended and move its folder aside by hand.

**A locked record changed.** ``locked record <path> has SHA-256 <actual>, and the config pins <expected>. A locked record never changes``. Restore the file from its source. Do not edit the config's pin to match.

**The held-out trace changed.** The final stage stops before it scores anything, and the line is given in the held-out section above.

**A git note or warning.** ``git SHAs were not recorded for <repository>`` is a note, not a stop. A lab checkout may have no ``.git``. The run goes on, and the manifest records why. A line that starts ``warning:`` and says a repository's sha, dirty flag or note was one thing when the run started and is another today is also not a stop. The manifest keeps the first value, and the run continues. A new commit, or an untracked file that is not ignored, can cause it. A change to a source file the run depends on is a different thing, and does stop the stage.

**A ``problem`` row in status.** A record the stage table needs could not be read or does not verify. ``status`` prints it and never repairs it. The first lines of ``status`` say how many registered records do not verify, and name the first three.

Tests
-----

The pipeline tests are ``tests/test_pipeline_*.py``, ``tests/test_train_pipeline_cli.py`` and ``tests/test_validation_mixin.py``. The off-policy port and the adapter have their own modules, ``tests/test_off_policy_*.py`` and ``tests/test_continuous_adapter.py``, and the validation random-stream check is ``tests/test_validation_rng_isolation.py``. ``run_all.py pipeline`` picks up only the modules whose name contains ``pipeline``, so the others are run by name. Most of them use canned trainers and scorers, a few build real simulators and take minutes, and none reaches W&B. ``tests/README.md`` lists them and says how to run them. The lab smoke runs are described in "Where it stands".
