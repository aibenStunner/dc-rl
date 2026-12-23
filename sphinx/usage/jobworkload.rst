.. _jobworkload_ref:

==================
Job-Level Workload
==================

``workload.source`` chooses where the workload comes from. ``utilization``, the default, reads an hourly utilization
trace as |F| always has (:doc:`customworkload`). The two job sources replace that trace with atomic jobs. Each job
arrives at a whole second, needs a number of GPUs from a pool for a runtime, and carries a type, a priority class and
whether the workload agent may hold it. An event engine runs the jobs at one-second resolution. The agents decide, and
the meter bills, every 15 minutes as before.

- ``job_trace`` reads jobs prepared from a real cluster trace. The Helios adapter is included.
- ``job_generator`` reads jobs drawn from a job-type generator spec.

With ``workload.source`` absent or ``utilization``, every observation, reward, flag, info value and bill is the same,
bit for bit, as before the job sources existed. ``tests/test_utilization_golden.py`` pins it.

Server scope
------------

Job workloads model air-cooled servers, cooled by room air through CRAH units and the servers' own fans, on either
plant (``dry_cooler`` or ``cooling_tower``). Liquid-cooled (direct-to-chip) servers are out of scope: the simulator
has no server-side liquid cooling model.

Server fans are inside a job's power, so in job modes the inlet temperature does not change IT watts. The setpoint
still changes chiller efficiency, server airflow and CRAH fan power.

Configuring a job source
------------------------

.. code-block:: yaml

   workload:
     source: job_trace              # utilization | job_trace | job_generator
     mode: peak_limit               # legacy or peak_limit, as on the utilization path
   facility_sizing:
     mode: scaling                  # the job sources require it
   jobs:
     dataset: helios.manifest.yaml        # the dataset manifest, a bare file name under data/Workload
     portion_file: helios-train.csv.gz    # the portion this simulator reads; the pipeline sets it per phase
     pools:
       gpu: <GPUs>                        # the facility's units per pool; see the fleet check below
     power_table: data/Jobs/dgx_h100_h200_power.yaml   # relative to the dc-rl root
     warmup_days: 7                       # optional, whole days, default 7

- Only the job sources read ``jobs``. A config that names ``workload_file`` or ``flexible_load`` together with a job
  source is refused, so no setting is ever silently ignored.
- ``timezone_shift`` must be 0 with a job source. The weather, carbon, PV and time managers shift by it and the job
  portion does not, so a shift would move every job against those signals.
- Each pool's units must be above 0 and a whole number of thousandths, as the job table stores units.
- **The fleet check.** The fleet design IT power, the sum over pools of units times ``peak_w_per_unit`` plus
  ``it_overhead_w``, must be within 2% of the IT design power that ``facility_sizing: scaling`` chose for
  ``datacenter_capacity_mw``. Otherwise the config is refused, and the message names the matching unit counts. This
  keeps the plant, the power bounds and the battery sized for the IT they serve.
- A generated dataset is never scaled, so ``jobs.pools`` must equal its manifest's ``trace_units``.

The job table
-------------

Both sources write the same table, one row per job, as gzip CSV.

.. list-table::
   :header-rows: 1

   * - Column
     - Meaning
   * - ``job_id``
     - Job identifier
   * - ``submit_s``
     - Whole seconds on the portion's own timeline, local time of week preserved
   * - ``runtime_s``
     - Whole seconds, above 0
   * - ``pool``
     - The pool the job draws from
   * - ``units``
     - GPUs or nodes, in whole thousandths
   * - ``type``
     - Job type, the power table's key for its draw
   * - ``priority_class``
     - 0 is the highest, at most 5 classes
   * - ``deferrable``
     - Whether the workload agent may hold it
   * - ``max_delay_s``
     - The latest start is ``submit_s + max_delay_s``
   * - ``power_scale``
     - Multiplies the job's draw, 1.0 by default
   * - ``source_status``
     - The trace's status, for reporting only

A dataset is two disjoint portions, training and held-out. Its manifest, ``<dataset_id>.manifest.yaml``, records the
provenance (for a trace: url, licence, the raw files' SHA-256, adapter and version; for a generator: ``spec_file``,
``spec_sha256`` and ``seed`` as well), the rules that assigned type, priority and deferrability, ``trace_units`` per
pool, the trace's UTC offset, the training portion's file name, SHA-256, length and row count, the held-out portion's
length, and the rows dropped. **The manifest never names the held-out file.**

Preparing a dataset
-------------------

``utils/jobs/prepare.py`` prepares both kinds. Run it from ``dc-rl/``. It writes three files into ``--out-dir``,
usually ``data/Workload``: ``<dataset_id>.manifest.yaml``, ``<dataset_id>-train.csv.gz`` and the held-out portion,
``<dataset_id>-h-<first 12 hex digits of its SHA-256>.csv.gz``. Nothing is written if any of the three exists. The
tool prints the held-out file name once. Put that name only into a pipeline config's ``traces.heldout``, and only when
a job-source run is decided.

**Helios, for** ``job_trace``. The download is yours, never an agent's: ``data.zip`` from
https://github.com/S-Lab-System-Group/HeliosData.

1. Save it outside ``dc-rl/``, record its SHA-256 and unzip it into its own new, empty folder.
2. From the download and its README, check each cluster's GPU count, whether the timestamps are local or UTC, the
   trace's UTC offset, and that ``duration`` is in seconds.
3. Fill in a copy of ``data/Jobs/helios_adapter_template.yaml``: every ``null``, and your rules, which give each
   matching job its type, priority class and deferrability. The template's single example rule makes every job a
   non-deferrable class-0 ``gpu_job``, which leaves the workload agent nothing to defer.
4. Run, with one ``--raw`` per cluster:

   .. code-block:: bash

      $PY -I utils/jobs/prepare.py helios --config <filled copy> \
          --raw Earth=<folder>/<path to its cluster_log.csv> --out-dir data/Workload

The trace is split at whole weeks, the held-out portion last, so it is the future relative to training. The adapter
config's ``heldout_weeks`` (6 in the template) sets the held-out length, and each portion needs at least 6 whole weeks.
Rows that never ran, rows that request no GPU and rows outside the whole weeks are dropped, and each count goes into
the manifest.

**The generator, for** ``job_generator``. Copy ``data/Jobs/generator_example.yaml``. Every value in it except
``power_table`` is illustrative, not fitted to any trace. Set ``pools`` to the facility's units, so the scaling ratio
is 1, then ``target_utilization`` and the job classes. The spec must lie inside ``dc-rl/``, where runs hash it. Then:

.. code-block:: bash

   $PY -I utils/jobs/prepare.py generator --spec <your spec> --out-dir data/Workload

Each class arrives at the rate Little's law gives for its share of the pool's target unit-hours, shaped by its
hour-of-week profile. The command writes two 365-day portions drawn from two independent seed streams of the spec's
``seed``, and prints achieved against target utilization and the class shares for the training portion only.

Power
-----

IT power at second t is the sum over running jobs of units times ``active_w_per_unit`` of the job's type times
``power_scale``, plus each pool's idle units times ``idle_w_per_unit``, plus ``it_overhead_w``. A type's active draw may
not exceed its pool's ``peak_w_per_unit``.

Watts live only in the power table. Every figure carries a value, a status and a source. The shipped table,
``data/Jobs/dgx_h100_h200_power.yaml``, takes one GPU of an NVIDIA DGX H100 or H200 as the unit, carrying one eighth of
its server's power, host included:

.. list-table::
   :header-rows: 1

   * - Figure
     - Value
     - Status
   * - ``peak_w_per_unit``
     - 1,275 W, the server's 10,200 W maximum over its 8 GPUs
     - VERIFIED
   * - ``idle_w_per_unit``
     - 0 W, a lower bound: no vendor idle figure was found
     - CHOICE
   * - ``gpu_job`` ``active_w_per_unit``
     - 1,275 W, an upper bound: a running GPU draws the server's maximum per GPU
     - CHOICE
   * - ``it_overhead_w``
     - 0 W: storage and network are not modelled
     - CHOICE

Each value's source is a row of the job power sources report, ``reports/2026-12-17-job-power-sources.md`` in the
thesis repository: 9 rows, 5 VERIFIED, 1 TO_VERIFY and 3 CHOICE. Idle at 0 W understates idle-hour IT power and the
saving from idle GPUs.

The plant stays steady state per 15-minute interval. It sees the interval-average IT power, and server airflow comes
from the rack fan model at an airflow-equivalent utilization, u_air = min(1, IT power / fleet design IT power). Rack
outlet temperatures come from the job heat spread evenly over the racks. ``dc_total_power_kW`` is still IT plus HVAC
plus losses, so PV, the battery and the bill see an ordinary interval load. The interval's largest one-second IT power
is reported in ``ls_job_it_max_kw`` and never billed.

The workload agent's actions
----------------------------

The candidates for a hold are deferrable jobs that have not started and would start this interval: this interval's
deferrable arrivals and the deferrable jobs waiting for capacity. Holds take the lowest priority first, newest first.
Releases take the highest priority first, oldest first. θ is the peak context's cap, the same one the utilization
path's ``peak_limit`` mode uses.

.. list-table::
   :header-rows: 1

   * - Action
     - ``workload.mode: legacy``
     - ``workload.mode: peak_limit``
   * - 0 defer
     - Hold every candidate
     - Hold the fewest candidates, in hold order, that keep this interval's average net import (facility minus PV) at
       or below θ. If none suffices, hold every one
   * - 1 run
     - Admit arrivals as they come; held jobs stay held
     - Same
   * - 2 drain
     - Start held jobs in release order while units are free
     - Start the longest release-order prefix that keeps net import at or below θ, or none

- **The search.** The capped searches bisect the count. A defer tries holding none, then all, then halves the gap
  between a count that meets the cap and one that does not; a drain does the same from the other end. N jobs cost at
  most 2 + ⌈log₂ N⌉ dry runs. When holding one more job never raises facility power, this finds the fewest holds and
  the most releases that meet the cap. A hold can free units that a larger waiting job then takes, so power need not
  fall with the count; there the search still returns a count that meets the cap beside one that does not, or an end,
  but not always the fewest or the most.
- **The guard.** A held job that reaches its latest start is started at that second, whatever the cap. A deferrable
  type without its own ``max_delay_s`` waits at most 86,400 s, today's 24 hours.
- **Blocked holds.** A job may be held only if, started at its latest start, it still finishes by the episode's end.
  Otherwise a hold could push a long job's energy past the month, where it is never billed. ``defer_blocked`` in the
  peak context is true when no candidate can be held this interval.
- **Capacity.** It is the declared unit count, with no headroom. Freed units go first to due held jobs, then to
  waiting jobs by first fit in priority order. No job is ever dropped, so ``ls_tasks_dropped`` is always 0.
- **The rule partner.** ``peak_cap_action`` and ``planned_noop_kw`` keep their meanings: they plan the interval as
  scheduled (action 1 after the guard) in a dry run, which changes nothing.

Observations and info
---------------------

The observation keeps its size and slot positions. "Held" means held by the agent: jobs waiting because the facility
is full are not the agent's choice, so they appear in info, not in these slots. One unit-percent is 1% of the
facility's units.

.. list-table::
   :header-rows: 1

   * - Slot
     - Utilization path
     - Job modes
   * - current workload
     - the trace value this interval
     - as-scheduled interval-average IT power over the fleet design IT power
   * - queue fraction
     - tasks over the queue length
     - held units over the facility's units
   * - oldest task age
     - oldest age over 24 h
     - the largest held wait over its job's maximum delay; 1 is due, clipped at 2
   * - average task age
     - mean age over 24 h
     - the unit-weighted mean of the same ratio
   * - age histogram, 5 slots
     - shares by age bin
     - held units over the facility's units for priority classes 0 to 4; unused classes read 0

The cooling agent's next-workload feature is the as-scheduled IT fraction of the following interval, from a dry run.
The battery's week phase keeps ``day % 7``, and the calendar mapping puts the dataset's week anchor on phase 0.

Every existing ``ls_*`` info key is filled, in job units, so the metrics, loggers, validation and rewards work
unchanged:

.. list-table::
   :header-rows: 1

   * - Key
     - Job-mode content
   * - ``ls_original_workload``
     - as-scheduled IT fraction
   * - ``ls_shifted_workload``
     - delivered IT fraction
   * - ``ls_tasks_in_queue``
     - held unit-percent
   * - ``ls_overdue_penalty``
     - unit-percent of held jobs past their latest start, counted at decision time
   * - ``ls_tasks_dropped``
     - 0

``trio_lockstep`` therefore charges an overdue job by its size, so ``overdue_weight`` keeps its calibration. Only held
jobs count, so an agent that never holds cannot fail the pipeline's zero gates, however busy the trace. Once an agent
holds, a full pool can keep its held jobs, and the arrivals the guard holds behind them, waiting past their latest
start, and they count as overdue.

Job modes add ``ls_job_started``, ``ls_job_held``, ``ls_job_released``, ``ls_job_completed``, ``ls_job_overdue``,
``ls_job_capacity_waiting_units``, ``ls_job_longest_capacity_wait_s``, ``ls_job_it_energy_kwh``,
``ls_job_it_avg_kw``, ``ls_job_it_max_kw``, ``ls_job_busy_units`` (per pool) and ``ls_job_wraps``.

The calendar, scaling and warm-up
---------------------------------

The simulator's calendar (weather, carbon, the tariff season and month starts) is unchanged. Job portions are mapped
onto it.

- **A portion of 365 days or more**, as the generator writes: identity, by second of the year.
- **A shorter portion**, as every trace is: the portion is whole weeks long, and simulator time maps to portion time
  modulo that length, with the dataset's week anchor on simulator day 0 at 00:00, so hour of day and day of week are
  kept. Each calendar month sees a cyclic window at its own phase. ``ls_job_wraps`` counts the wraps.
- **Scaling.** The ratio r of the facility's units to the manifest's ``trace_units`` scales arrival volume, never job
  shape: a job keeps its units and runtime. The whole part of r overlays copies of the portion taken at whole-week
  offsets. The fractional part keeps a fixed, hash-selected share of the jobs. A ratio needing more copies than the
  portion has weeks is refused, and a job larger than its pool can never run, so loading refuses it.
- **Warm-up.** Each reset replays the preceding ``warmup_days`` of the portion as scheduled, with no agent, no bill
  and no reward, so a month does not start empty. Both pipeline simulators start from the same state.
- **The end.** Held jobs still waiting are the terminal backlog. Running jobs are cut off at the episode's end.

Nothing is random at step time: every random choice is fixed in the job table, so the pipeline's two simulators stay
identical under identical actions, and the gates' exact checks still hold.

The pipeline and the disclosures
--------------------------------

A job-source pipeline run uses the same config schema. ``traces.train`` and ``traces.heldout`` name portion files
directly under ``data/Workload``, and ``pipeline_env_args`` puts the phase's portion in ``jobs.portion_file``.
``traces.train`` must be the training portion the dataset manifest records, and ``traces.heldout`` must be named like
one of the dataset's held-out portions, ``<dataset_id>-h-<12 hex digits>.csv.gz``. Preflight checks both names before
any training and never opens the held-out file. The
held-out rules apply unchanged to the held-out portion, and the source digests also hash the manifest, the power
table and a generator's spec. See :ref:`the held-out trace <pipeline_heldout>`.

The report of a ``job_trace`` run says:

   Job portions loop onto the simulator's calendar. The test jobs are unseen, but the four test months replay most of
   one held-out portion at different phases, under different weather, carbon and tariffs, so they are not four
   independent job samples.

The report of a ``job_generator`` run says instead:

   The jobs come from the job-type generator, not an observed trace. The test jobs are new draws from the same
   generator spec as the training jobs. The 365-day held-out portion maps onto the calendar by second of the year, so
   each test month is scored on its own stretch of it, not on a replay at another phase.

Speed
-----

``tests/job_speed_probe.py`` times the pipeline environment over 192 steps (two days) of seeded random workload
actions after one reset at January 1, once on the utilization path and once on a generated job portion at Helios's
volume: 4,896 GPUs, jobs of 4 GPUs, 90 arrivals per 900 s and about 979 jobs running. It is a measurement, not a test,
so ``run_all.py`` never collects it. On the development Mac, on 2026-12-22, with other applications running, twice:

.. list-table::
   :header-rows: 1
   :widths: 30 25 25

   * - Workload source
     - ms per step, first run
     - ms per step, repeat
   * - ``utilization``
     - 36.77
     - 38.19
   * - ``job_generator``
     - 28.39
     - 29.13

A job step costs about three quarters of a utilization step (ratios 0.77 and 0.76), inside the design's target of at
most 2. Under the ``peak_limit`` workload mode, a defer or drain action searches for the hold count that keeps
facility import within the cap, and each count it tries runs the interval through the job engine and peeks the
plant's facility power. The probe's random actions build a backlog of hundreds of held jobs. Over its 192 steps the
bisected search tries 651 counts. Trying every count in turn, as the search did until 2026-12-22, tried 76,030 and
took 1,017.77 ms per job step on 2026-12-21. On this probe both searches choose the same count at every step, and the
two episodes match bit for bit. The plant peek runs the rack model once per group of identical racks, where the
utilization path runs it once per rack, and peeks each IT power at most once per decision; both give exactly the
values of the per-rack model. The lab machine has not been timed yet.

Limits
------

- ``evaluate_matched.py`` reads the utilization path's task queue, so it runs utilization configs only. Score job
  sources through the pipeline.
- Liquid-cooled servers are out of scope, as the server scope above says.
