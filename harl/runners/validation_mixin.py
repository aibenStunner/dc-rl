"""Fixed-month validation, candidate retention and export, shared by the runner families.

The eight validation methods moved here from ``OnPolicyBaseRunner`` with their bodies unchanged;
the two entry points, the candidate and the warm-up validation, are now wrapped to restore the random state.
They reach the runner's networks through two hooks each runner family
implements:

- ``_validation_actors()``: the actors to validate, in simulator order, each with
  the ``act`` interface ``validate_fixed_months`` drives;
- ``_write_checkpoint_files(directory)``: write the runner's checkpoint files
  into ``directory``.

With ``algo_args['logger']['pipeline_scalars']`` true, every candidate and
warm-up validation also logs its chart scalars, and the reference lines in
``algo_args['logger']['pipeline_reference_lines']``, through the runner's
writer at ``_total_env_steps()``, a third hook, because the runner families
count environment steps differently. The switch defaults to false, so a run
without it logs exactly what it logged before.

``eval.fixed_month_validation.cases``, a list of ``[name, init_day]`` pairs,
names the months to validate. Absent or null means fmv's ``DEFAULT_CASES``.

Every validation, the candidate one and the warm-up one, leaves the process-wide
random generators as it found them (``preserved_random_state``). Building and
resetting a validation environment calls ``SustainDC.seed``, which reseeds
Python's, NumPy's and torch's global generators, and CUDA's when CUDA is
available, to a state fixed by the validation seed. Training draws from those
generators (action sampling, agent order, minibatch shuffling), so without the
restore the training seeds would all resume from the same state after each
validation event and stop being independent, and a run with validation would
draw differently from the same run without it.
"""
from __future__ import annotations

import contextlib
import functools
import json
import random
import shutil
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from harl.envs.sustaindc.fixed_month_validation import (
    DEFAULT_CASES,
    ValidationCase,
    ValidationResult,
    eligible as validation_eligible,
    month_steps,
    ranking_key as validation_ranking_key,
    select_best as select_validation_best,
    validate_fixed_months,
)
from harl.utils.validation_scalars import reference_scalars, validation_scalars


@contextlib.contextmanager
def preserved_random_state():
    """Restore Python's, NumPy's and torch's global generators, and CUDA's, when the block ends, however it ends.

    The save comes first and the restore is in a ``finally``, so a validation that
    raises restores the generators too. CUDA's generators are saved only when CUDA is
    available and already started: a CPU run on a CUDA machine has no CUDA generator
    for training to have drawn from, and reading one would start CUDA in the process.
    """
    cuda = torch.cuda.is_available() and torch.cuda.is_initialized()
    saved = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if cuda else None,
    )
    try:
        yield
    finally:
        random.setstate(saved[0])
        np.random.set_state(saved[1])
        torch.set_rng_state(saved[2])
        if cuda:
            torch.cuda.set_rng_state_all(saved[3])


def _isolated(validation):
    """Run a validation entry point inside ``preserved_random_state``."""
    @functools.wraps(validation)
    def isolated(self, *args, **kwargs):
        with preserved_random_state():
            return validation(self, *args, **kwargs)
    return isolated


def validation_cases(rules: Mapping) -> tuple[ValidationCase, ...]:
    """The months ``rules['cases']`` names, or fmv's ``DEFAULT_CASES`` when absent or null."""
    configured = rules.get("cases")
    if configured is None:
        return DEFAULT_CASES
    label = "eval.fixed_month_validation.cases"
    if not isinstance(configured, (list, tuple)) or not configured:
        raise ValueError(f"{label} must be a non-empty list of [name, init_day] pairs, got {configured!r}")
    cases = []
    for index, entry in enumerate(configured):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"{label}[{index}] must be a [name, init_day] pair, got {entry!r}")
        name, init_day = entry
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label}[{index}] name must be a non-empty string, got {name!r}")
        if type(init_day) is not int:
            raise ValueError(f"{label}[{index}] init_day must be an integer, got {init_day!r}")
        try:
            month_steps(init_day)
        except ValueError as exc:
            raise ValueError(f"{label}[{index}]: {exc}") from exc
        cases.append(ValidationCase(name, init_day))
    names = [case.name for case in cases]
    if len(set(names)) != len(names):
        raise ValueError(f"{label} names must be unique, got {names}")
    return tuple(cases)


class ValidationMixin:
    """Fixed-month validation for a runner; the module docstring lists the hooks it calls."""

    def _validation_actors(self) -> list:
        raise NotImplementedError(f"{type(self).__name__} must implement _validation_actors")

    def _write_checkpoint_files(self, directory: Path) -> None:
        raise NotImplementedError(f"{type(self).__name__} must implement _write_checkpoint_files")

    def _total_env_steps(self) -> int:
        raise NotImplementedError(f"{type(self).__name__} must implement _total_env_steps")

    def in_actor_warmup(self):
        """True while the update in progress is a critic-only warm-up update."""
        return 0 < self.update_index <= self.actor_warmup_updates

    @_isolated
    def _run_warmup_validation(self):
        """Report the unchanged starting policies during warm-up, as a record only.

        A warm-up report is never a candidate: it saves no checkpoint, joins no
        manifest and exports no winner, and it does not advance the candidate
        event counter.
        """
        self.warmup_event += 1
        warmup_dir = Path(self.save_dir) / "warmup"
        report = validate_fixed_months(
            env_args=self.env_args,
            actors=self._validation_actors(),
            recurrent_n=self.recurrent_n,
            rnn_hidden_size=self.rnn_hidden_size,
            seed=int(self.fixed_validation.get("seed", self.algo_args["seed"]["seed"])),
            event=self.warmup_event,
            output_dir=warmup_dir / "traces",
            cases=validation_cases(self.fixed_validation),
        )
        event_dir = warmup_dir / f"event-{report.event}"
        event_dir.mkdir(parents=True, exist_ok=False)
        report_json = report.to_json()
        report_json["eligible"] = validation_eligible(report, self.fixed_validation)
        (event_dir / "validation.json").write_text(json.dumps(report_json, indent=2, allow_nan=False))
        self._log_validation_scalars(report)

    @_isolated
    def _run_fixed_month_validation(self):
        """Validate and retain objective-ranked complete-month candidates."""
        self.validation_event += 1
        self._save_last_snapshot()
        validation_dir = Path(self.save_dir) / "candidates"
        report = validate_fixed_months(
            env_args=self.env_args,
            actors=self._validation_actors(),
            recurrent_n=self.recurrent_n,
            rnn_hidden_size=self.rnn_hidden_size,
            seed=int(self.fixed_validation.get("seed", self.algo_args["seed"]["seed"])),
            event=self.validation_event,
            output_dir=validation_dir / "traces",
            cases=validation_cases(self.fixed_validation),
        )
        event_dir = validation_dir / f"event-{report.event}"
        event_dir.mkdir(parents=True, exist_ok=False)
        report_json = report.to_json()
        report_json["eligible"] = validation_eligible(report, self.fixed_validation)
        (event_dir / "validation.json").write_text(json.dumps(report_json, indent=2, allow_nan=False))
        if report_json["eligible"]:
            self._save_checkpoint_directory(event_dir)
        candidates = self._load_validation_candidates(validation_dir)
        candidates.append(report_json)
        retained = self._retain_validation_candidates(validation_dir, candidates)
        winner = select_validation_best(
            [ValidationResult(event=item["event"], cases=tuple(item["cases"]), aggregate=item["aggregate"])
             for item in retained], self.fixed_validation,
        )
        if winner is not None:
            self._export_validation_winner(validation_dir / f"event-{winner.event}")
        self._log_validation_scalars(report)

    def _load_validation_candidates(self, validation_dir):
        manifest = validation_dir / "manifest.json"
        if not manifest.is_file():
            return []
        return list(json.loads(manifest.read_text())["candidates"])

    def _retain_validation_candidates(self, validation_dir, candidates):
        results = [ValidationResult(event=item["event"], cases=tuple(item["cases"]), aggregate=item["aggregate"])
                   for item in candidates]
        ranked = sorted(
            (result for result in results if validation_eligible(result, self.fixed_validation)),
            key=validation_ranking_key,
        )
        retain_top_k = int(self.fixed_validation.get("retain_top_k", 5))
        if retain_top_k <= 0:
            raise ValueError("fixed_month_validation.retain_top_k must be positive")
        retained_events = {result.event for result in ranked[:retain_top_k]}
        # Every validation report remains auditable; the retention limit applies
        # only to eligible tensor snapshots, never to ineligible evidence.
        retained = [
            item for item in candidates
            if not item["eligible"] or item["event"] in retained_events
        ]
        preserved_events = {item["event"] for item in retained}
        for candidate in validation_dir.glob("event-*"):
            if candidate.is_dir() and int(candidate.name.removeprefix("event-")) not in preserved_events:
                shutil.rmtree(candidate)
        manifest = {
            "ranking": "eligible candidates: restoration-adjusted bill (aggregate tariff total "
                       "plus battery refill energy cost), then maximum monthly grid peak, then earlier event",
            "candidates": retained,
        }
        (validation_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
        return retained

    def _save_last_snapshot(self):
        """Keep the weights under validation, whatever the validation outcome.

        Written before validation runs, so an ineligible result or a validator
        failure never leaves the run without saved weights. This is not a
        selected model; selected weights are exported to the parent directory.
        """
        last_dir = Path(self.save_dir) / "last"
        partial_dir = Path(self.save_dir) / "last.partial"
        if partial_dir.exists():
            shutil.rmtree(partial_dir)
        partial_dir.mkdir(parents=True)
        self._save_checkpoint_directory(partial_dir)
        (partial_dir / "last.json").write_text(json.dumps({
            "validation_event": self.validation_event,
            "note": "weights evaluated at this validation event, saved before "
                    "validation and kept regardless of eligibility; not a selected model",
        }, indent=2))
        if last_dir.exists():
            shutil.rmtree(last_dir)
        partial_dir.rename(last_dir)

    def _save_checkpoint_directory(self, directory):
        self._write_checkpoint_files(directory)

    def _export_validation_winner(self, winner_dir):
        for checkpoint in winner_dir.glob("*.pt"):
            shutil.copy2(checkpoint, Path(self.save_dir) / checkpoint.name)

    def _log_validation_scalars(self, report):
        """Chart one report and the reference lines when ``logger.pipeline_scalars`` is on.

        A runner always has a logger block; reading it with a default keeps the
        moved methods needing no attribute they did not read before the move.
        """
        logger_args = self.algo_args.get("logger", {})
        if not logger_args.get("pipeline_scalars", False):
            return
        scalars = validation_scalars(report, self.fixed_validation)
        scalars.update(reference_scalars(logger_args.get("pipeline_reference_lines") or {}))
        step = self._total_env_steps()
        for name, value in scalars.items():
            self.writter.add_scalar(name, value, step)
