"""Job power: the sourced power table and the power model built from it (design 9.3).

A power table is YAML with ``schema_version: 1``::

    pools:  {<pool>: {idle_w_per_unit: FIGURE, peak_w_per_unit: FIGURE}}
    types:  {<type>: {pool: <pool>, active_w_per_unit: FIGURE}}
    it_overhead_w: FIGURE

Every FIGURE is ``{value, status, source}``: watts, one of ``STATUSES``, and where the figure comes from (a row of the
job power sources report). A unit is one GPU or one node and carries its share of the server's power, host included.

IT power at an instant is the running jobs' ``units x active_w_per_unit x power_scale``, plus every pool's idle units
at ``idle_w_per_unit``, plus ``it_overhead_w``. The fleet design IT power, ``units x peak_w_per_unit`` over the pools
plus the overhead, must be within ``FLEET_TOLERANCE`` of the facility's IT design power.
"""
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml

SCHEMA_VERSION = 1
STATUSES = ('VERIFIED', 'TO_VERIFY', 'CHOICE')
FLEET_TOLERANCE = 0.02
_TABLE_KEYS = {'schema_version', 'pools', 'types', 'it_overhead_w'}
_POOL_KEYS = {'idle_w_per_unit', 'peak_w_per_unit'}
_TYPE_KEYS = {'pool', 'active_w_per_unit'}
_FIGURE_KEYS = {'value', 'status', 'source'}


@dataclass(frozen=True)
class PowerFigure:
    """One watt figure with its status and source."""
    value: float
    status: str
    source: str


@dataclass(frozen=True)
class PowerTable:
    """``pools[pool]`` maps ``idle_w_per_unit`` and ``peak_w_per_unit`` to figures; ``types[type]`` is
    (pool, ``active_w_per_unit``)."""
    pools: Mapping[str, Mapping[str, PowerFigure]]
    types: Mapping[str, tuple[str, PowerFigure]]
    it_overhead: PowerFigure


@dataclass(frozen=True)
class PowerModel:
    """The facility's job power: unit counts in thousandths per pool and the watt figures, plain floats.

    ``peak_w`` is per pool; it sets ``design_w`` and nothing else.
    """
    units_milli: Mapping[str, int]
    idle_w: Mapping[str, float]
    peak_w: Mapping[str, float]
    active_w: Mapping[str, float]
    type_pool: Mapping[str, str]
    overhead_w: float

    @property
    def design_w(self) -> float:
        """The fleet design IT power: every unit at its pool's peak, plus the overhead."""
        return sum(milli * self.peak_w[pool] for pool, milli in self.units_milli.items()) / 1000.0 + self.overhead_w

    def job_w(self, type_name: str, units_milli: int, power_scale: float) -> float:
        """A running job's draw: units x its type's active draw x its power scale."""
        return units_milli * self.active_w[type_name] * power_scale / 1000.0

    def it_w(self, busy_milli: Mapping[str, int], running_w: float) -> float:
        """IT power: the running jobs' ``running_w``, every pool's idle units, and the overhead."""
        unknown = sorted(set(busy_milli) - set(self.units_milli))
        if unknown:
            raise ValueError(f'busy units name pools the facility does not have: {unknown}')
        idle = 0.0
        for pool, milli in self.units_milli.items():
            busy = busy_milli.get(pool, 0)
            if not 0 <= busy <= milli:
                raise ValueError(f'pool {pool!r}: {busy} busy thousandths of a unit, but it has {milli}')
            idle += (milli - busy) * self.idle_w[pool]
        return running_w + idle / 1000.0 + self.overhead_w


def _mapping(where: str, raw, keys: set | None = None) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f'{where} must be a mapping')
    if keys is not None and set(raw) != keys:
        raise ValueError(f'{where} must have exactly {sorted(keys)}; missing {sorted(keys - set(raw))}, '
                         f'unexpected {sorted(map(str, set(raw) - keys))}')
    return raw


def _named(where: str, raw) -> dict:
    """A non-empty mapping whose keys are non-empty text names."""
    _mapping(where, raw)
    if not raw:
        raise ValueError(f'{where} must name at least one entry')
    for name in raw:
        if not (isinstance(name, str) and name):
            raise ValueError(f'{where}: {name!r} is not a non-empty text name')
    return raw


def _figure(where: str, raw) -> PowerFigure:
    _mapping(where, raw, _FIGURE_KEYS)
    value, status, source = raw['value'], raw['status'], raw['source']
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{where}: value must be a finite number of watts, at least 0, not {value!r}')
    if status not in STATUSES:
        raise ValueError(f'{where}: status must be one of {STATUSES}, not {status!r}')
    if not (isinstance(source, str) and source.strip()):
        raise ValueError(f'{where}: source must name where the figure comes from')
    return PowerFigure(float(value), status, source)


def load_power_table(path: Path) -> PowerTable:
    """The power table at ``path``, refused if a figure lacks a known status or a source, a type names an unknown
    pool, or a draw is above its pool's peak."""
    raw = _mapping(str(path), yaml.safe_load(Path(path).read_text(encoding='utf-8')), _TABLE_KEYS)
    if raw['schema_version'] != SCHEMA_VERSION:
        raise ValueError(f'{path}: schema_version must be {SCHEMA_VERSION}, not {raw["schema_version"]!r}')
    pools = {}
    for name, spec in _named('pools', raw['pools']).items():
        _mapping(f'pools.{name}', spec, _POOL_KEYS)
        idle = _figure(f'pools.{name}.idle_w_per_unit', spec['idle_w_per_unit'])
        peak = _figure(f'pools.{name}.peak_w_per_unit', spec['peak_w_per_unit'])
        if peak.value <= 0:
            raise ValueError(f'pools.{name}.peak_w_per_unit: value must be above 0')
        if idle.value > peak.value:
            raise ValueError(f'pools.{name}: idle_w_per_unit {idle.value} W is above peak_w_per_unit {peak.value} W')
        pools[name] = {'idle_w_per_unit': idle, 'peak_w_per_unit': peak}
    types = {}
    for name, spec in _named('types', raw['types']).items():
        _mapping(f'types.{name}', spec, _TYPE_KEYS)
        pool = spec['pool']
        if pool not in pools:
            raise ValueError(f'types.{name}: pool {pool!r} is not one of the pools {sorted(pools)}')
        active = _figure(f'types.{name}.active_w_per_unit', spec['active_w_per_unit'])
        peak = pools[pool]['peak_w_per_unit'].value
        if active.value > peak:
            raise ValueError(f'types.{name}: active_w_per_unit {active.value} W is above pool {pool!r} '
                             f'peak_w_per_unit {peak} W')
        types[name] = (pool, active)
    return PowerTable(pools=pools, types=types, it_overhead=_figure('it_overhead_w', raw['it_overhead_w']))


def _units_milli(pool: str, units) -> int:
    if isinstance(units, bool) or not isinstance(units, (int, float)) or not math.isfinite(units):
        raise ValueError(f'pool {pool!r}: units must be a finite number, not {units!r}')
    milli = round(units * 1000)
    if abs(units * 1000 - milli) > 1e-6 or milli < 1:
        raise ValueError(f'pool {pool!r}: units must be a whole number of thousandths, at least 0.001, '
                         f'not {units!r}')
    return milli


def build_power_model(table: PowerTable, pools: Mapping[str, float], it_mw: float) -> PowerModel:
    """The facility's power model: ``pools`` gives the unit count of every table pool. Refused unless the fleet
    design IT power is within ``FLEET_TOLERANCE`` of ``it_mw``; the refusal names, per pool, the unit count that
    would match with the other pools fixed."""
    if set(pools) != set(table.pools):
        raise ValueError(f'the facility pools must be exactly the power table pools {sorted(table.pools)}; '
                         f'missing {sorted(set(table.pools) - set(pools))}, '
                         f'unexpected {sorted(set(pools) - set(table.pools))}')
    if isinstance(it_mw, bool) or not isinstance(it_mw, (int, float)) or not math.isfinite(it_mw) or it_mw <= 0:
        raise ValueError(f'it_mw must be a finite number above 0, not {it_mw!r}')
    model = PowerModel(
        units_milli={name: _units_milli(name, pools[name]) for name in table.pools},
        idle_w={name: figures['idle_w_per_unit'].value for name, figures in table.pools.items()},
        peak_w={name: figures['peak_w_per_unit'].value for name, figures in table.pools.items()},
        active_w={name: figure.value for name, (_, figure) in table.types.items()},
        type_pool={name: pool for name, (pool, _) in table.types.items()},
        overhead_w=table.it_overhead.value)
    target_w = it_mw * 1e6
    if abs(model.design_w - target_w) > FLEET_TOLERANCE * target_w:
        matching = []
        for name, peak in model.peak_w.items():
            others = sum(milli * model.peak_w[other] for other, milli in model.units_milli.items()
                         if other != name) / 1000.0
            count = round((target_w - model.overhead_w - others) / peak)
            matching.append(f'{name}: {count} units' if count >= 1
                            else f'{name}: none, the other pools and the overhead leave no room for one unit')
        raise ValueError(f'the fleet design IT power {model.design_w / 1e6:.4f} MW is '
                         f'{(model.design_w - target_w) / target_w:+.2%} from the facility IT design power '
                         f'{it_mw:.4f} MW; it must be within {FLEET_TOLERANCE:.0%}. With the other pools fixed, '
                         f'the matching unit counts are {", ".join(matching)}')
    return model
