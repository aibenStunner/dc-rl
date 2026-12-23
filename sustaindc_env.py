import bisect
import os
import sys
import random
import datetime
import copy
import copy
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import numpy as np
import gymnasium as gym

from gymnasium import spaces
from utils import reward_creator
from utils.base_agents import (BaseBatteryAgent, BaseHVACAgent,
                               BaseLoadShiftingAgent)
from utils.rbc_agents import RBCBatteryAgent
from utils.make_envs_pyenv import (make_bat_fwd_env, make_dc_pyeplus_env,
                                   make_ls_env)
from utils.managers import (CI_Manager, PV_Manager, Time_Manager, Weather_Manager,
                            Workload_Manager)
from utils.managers.weather_manager import WEATHER_CLOCKS
from utils.managers.carbon_intensity_manager import resolve_ci_clock
from utils.managers.pricing.contracts import PricingCharges
from utils.managers.pricing.loader import load_pricing_config
from utils.managers.pricing.manager import PriceManager
from utils.utils_cf import get_energy_variables, get_init_day, obtain_paths
from utils.managers.pricing.models.hydro_quebec import _MONTH_START_DAYS
from envs.sourced_cooling_plant import COOLING_PLANT_DEFAULTS, resolve_cooling_plant
from envs.electrical_losses import ELECTRICAL_DEFAULTS, resolve_electrical
from utils.jobs.config import JOB_SOURCES, SOURCES, validate_jobs_block
from utils.jobs.power import build_power_model, load_power_table
from utils.managers.job_manager import JobWorkloadManager
from envs.job_engine import INTERVAL_S
from envs.job_ls import JobLoadEnv

_REPO_ROOT = Path(__file__).resolve().parent

import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend suitable for servers without display
import matplotlib.pyplot as plt
import matplotlib.image as mpimg  # For reading images
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

from collections import deque

import threading
import queue
from harl.envs.sustaindc.dashboard_v2 import Dashboard  # Import the Dashboard class

class EnvConfig(dict):

    # Default configuration for this environment. New parameters should be
    # added here
    DEFAULT_CONFIG = {
        # Agents active
        'agents': ['agent_ls', 'agent_dc', 'agent_bat'],

        # Datafiles
        'location': 'ny',
        'cintensity_file': 'NYIS_NG_&_avgCI.csv',
        'weather_file': 'USA_NY_New.York-Kennedy.epw',
        'workload_file': 'Alibaba_CPU_Data_Hourly_1.csv',
        
        # Capacity (MW) of the datacenter
        'datacenter_capacity_mw': 1,
        'facility_sizing': {'mode': 'legacy'},
        # Chilled-water plant model. 'legacy' keeps the original HVAC terms;
        # 'sourced' uses envs/sourced_cooling_plant.py (default off).
        # server_airflow 'legacy' keeps the dc_config server fan curve;
        # the ASHRAE options use envs/server_airflow.py (default off).
        # setpoint_step 'escalating' keeps upstream's setpoint run scaling;
        # 'fixed' moves the setpoint by exactly each action's delta.
        'cooling_plant': dict(COOLING_PLANT_DEFAULTS),
        # Electrical distribution losses (UPS, PDU, wiring, switchgear,
        # generator, lighting). 'none' keeps the meter at IT plus cooling;
        # 'sourced' uses envs/electrical_losses.py (default off).
        'electrical': dict(ELECTRICAL_DEFAULTS),

        # Sample each episode's start day from the whole year instead of a
        # +/-7 day window around `month`. Required for HQ's winter period
        # (Dec 1 - Mar 31) to ever be reached -- the demand ratchet and
        # Rate L's overrun charge are unreachable without it.
        'sample_whole_year': False,

        # Pluggable electricity pricing model and its model-specific options.
        'pricing': {
            'model': 'hydro_quebec',
            'config_file': 'data/Pricing/hydro_quebec_2026.yaml',
            'options': {'tariff': 'auto', 'demand_floor_kw': 0.0},
        },

        # Weather trace controls. PV runs need the unperturbed EPW timeline
        # so irradiance and cooling temperature remain physically synchronized.
        'weather': {
            'randomize': True,
            # EPW rows are hour-ending readings; 'hour_ending' aligns them
            # with the Time_Manager clock, 'legacy' keeps the original grid.
            'clock': 'legacy',
        },

        # Carbon-intensity rows are hourly averages stamped at the start of
        # their UTC hour. 'utc_hour_beginning' maps them onto the local
        # standard time of the weather file, whose offset must match
        # utc_offset_hours; 'legacy' keeps the original grid.
        'carbon': {
            'clock': 'legacy',
            'utc_offset_hours': None,
        },

        # Roof-constrained fixed-tilt PV. AC output first serves the facility
        # bus; excess is explicitly curtailed (no export credit).
        'pv': {
            'enabled': True,
            'capacity_fraction_of_datacenter': 0.05,
            'surface_tilt_deg': 35.0,
            'surface_azimuth_deg': 180.0,
            'dc_ac_ratio': 1.20,
            'gamma_pdc_per_deg_c': -0.0037,
            'system_losses_fraction': 0.1408,
            'inverter_efficiency': 0.96,
            'temperature_model': 'close_mount_glass_glass',
            'export_policy': 'curtail',
        },

        # Workload actuator. 'legacy' is the original deferral/queue step.
        # 'peak_limit' hands the workload step a side-effect-free dry run of
        # the facility power (at this interval's cooling action), this
        # interval's PV and an import cap max(running peak, peak_floor_kw), so
        # deferral and queue service are sized against the cap. Rule 'peak_cap'
        # replaces the workload agent with the no-training rule that defers
        # only when the planned load would lift net import above that cap.
        # peak_floor_kw is a declared planning assumption (kW), never inferred.
        'workload': {
            # The workload: 'utilization', the hourly-utilization trace (this
            # path, unchanged), or a job source, 'job_trace' or 'job_generator',
            # which reads atomic jobs as the top-level jobs block names
            # (utils/jobs/config.py).
            'source': 'utilization',
            'mode': 'legacy',
            'rule': 'agent',
            'peak_floor_kw': None,
            # peak_limit only: the workload agent also observes the month
            # fraction, the main battery's SOC and the causal headroom
            # theta - (planned noop power - PV), as a fraction of the rating.
            'observe_peak_context': False,
            # observe_peak_context only: allow a learned cooling agent. The
            # headroom's dry run then reads the setpoint hold directly, the
            # action the cooling base agent returns when cooling does not learn.
            'peak_context_with_learned_cooling': False,
        },

        # Timezone shift
        'timezone_shift': 0,
        
        # Days per simulated episode
        'days_per_episode': 7,
        
        # Maximum battery capacity
        'max_bat_cap_Mw': 2,

        # Reduced-form battery physics. Degradation is reported in bat_info
        # but intentionally excluded from tariff cost and reward tuning.
        'battery': {
            'round_trip_efficiency': 0.90,
            'degradation_cost_c_per_kwh': 5.78,
            'initial_soc': 0.0,
            'peak_charge_headroom': False,
            # 'running_peak': charging may lift grid import up to the billing
            # running peak. 'tariff': up to the pricing model's
            # charge_import_limit_kw (on winter Rate L also the daily 110 %
            # contract-power threshold). Requires peak_charge_headroom.
            'peak_charge_headroom_basis': 'running_peak',
            'discharge_mode': 'fixed_rate',
            # peak_limit only: a declared expected monthly peak (kW). Discharge
            # holds import at max(running peak, this floor). None disables it;
            # no value is inferred.
            'discharge_peak_floor_kw': None,
            # 'previous': the battery observes the previous interval's gross
            # facility load. 'current': the battery decides after workload and
            # cooling act, seeing this interval's metered gross load
            # (SustainDC.begin_step must precede step).
            'observation_timing': 'previous',
            # True: the battery also observes cos and sin of its position in
            # the workload trace's 168-hour cycle, right after month_fraction
            # (32 values instead of 30). False keeps the 30-value observation.
            'observe_week_phase': False,
            'power_fraction': None,
            'duration_hours': None,
            'rated_power_mw': None,
            'capacity_mwh': None,
        },
        
        # Data center configuration file
        'dc_config_file': 'dc_config.json',
        
        # weight of the individual reward (1=full individual, 0=full collaborative, default=0.8)
        'individual_reward_weight': 0.8,

        # flexible load ratio of the total workload
        'flexible_load': 0.1,

        # Structured reward modes leave the legacy callable selection intact.
        'reward': {
            'mode': 'legacy',
        },

        # Legacy resets retain their random start policy. Experiment 1 uses a
        # valid midnight start so every independent billing episode fits the
        # annual source trace.
        'episode_start_policy': 'legacy_random',

        # Specify reward methods. These are defined in utils/reward_creator.
        'ls_reward': 'default_ls_reward',
        'dc_reward': 'default_dc_reward',
        'bat_reward': 'default_bat_reward',

        # Evaluation flag that is required by the load-shifting environment
        # To be set only during offline evaluation
        'evaluation': False,

        # Set this to True if an agent (like MADDPG) returns continuous actions,
        "actions_are_logits": False
    }

    def __init__(self, raw_config):
        removed = {"tariff_rate_override", "demand_floor_kw"}.intersection(raw_config)
        if removed:
            key = sorted(removed)[0]
            raise ValueError(
                f"{key} is no longer supported; use pricing.options."
                f"{'tariff' if key == 'tariff_rate_override' else key}"
            )
        if not isinstance(raw_config, EnvConfig):
            # An EnvConfig already holds every default, workload_file and
            # flexible_load included, and was checked when it was built.
            _refuse_utilization_keys_with_a_job_source(raw_config)
        dict.__init__(self, copy.deepcopy(self.DEFAULT_CONFIG))

        # Override defaults with the passed config. Nested battery options
        # merge onto their defaults so callers may override one parameter
        # without accidentally dropping the other physical assumption.
        for key, val in raw_config.items():
            if key in {"battery", "weather", "pv", "reward", "facility_sizing", "workload", "cooling_plant",
                       "electrical", "carbon"}:
                if not isinstance(val, dict):
                    raise ValueError(f"{key} must be a mapping")
                if key == "reward" and val.get("mode") == "team_tariff_targeted_safeguards":
                    self[key] = _targeted_reward_defaults()
                elif key == "reward" and val.get("mode") == "battery_tariff_delta":
                    self[key] = _battery_tariff_delta_reward_defaults()
                elif key == "reward" and val.get("mode") == "workload_lockstep":
                    self[key] = _workload_lockstep_reward_defaults()
                elif key == "reward" and val.get("mode") == "cooling_lockstep":
                    self[key] = _cooling_lockstep_reward_defaults()
                elif key == "reward" and val.get("mode") == "trio_lockstep":
                    self[key] = _trio_lockstep_reward_defaults()
                unknown = set(val) - set(self[key])
                if unknown:
                    raise ValueError(f"{key}.{min(unknown, key=repr)} is unknown")
                self[key].update(val)
            else:
                self[key] = val
        _validate_env_config(self)


def _targeted_reward_defaults():
    return {
        "mode": "team_tariff_targeted_safeguards",
        "scale": 0.01,
        "degradation_cost_weight": 0.0,
        "ls_overdue_penalty_weight": 0.50,
        "ls_dropped_penalty_weight": 0.25,
        "ls_backlog_penalty_weight": 0.20,
        "ls_terminal_backlog_penalty_weight": 0.0,
        "dc_thermal_penalty_weight": 0.75,
        "dc_constraint_penalty_weight": 0.40,
        "dc_max_rack_inlet_c": 0.0,
    }


def _battery_tariff_delta_reward_defaults():
    # Battery wear is charged at its full modeled cost unless overridden.
    return {
        "mode": "battery_tariff_delta",
        "scale": 0.01,
        "degradation_cost_weight": 1.0,
    }


def _workload_lockstep_reward_defaults():
    # Rewards in dollars; one overdue task-step costs more than it can save.
    return {
        "mode": "workload_lockstep",
        "scale": 0.01,
        "overdue_weight": 10000.0,
    }


def _cooling_lockstep_reward_defaults():
    # Rewards in dollars: $10 per clamped setpoint request and $1,000 per step
    # with the cooling load above the plant's available capacity.
    return {
        "mode": "cooling_lockstep",
        "scale": 0.01,
        "overdue_weight": 10000.0,
        "clamp_weight": 10.0,
        "capacity_weight": 1000.0,
    }


def _trio_lockstep_reward_defaults():
    # The cooling_lockstep terms and weights, paid to all three agents.
    return dict(_cooling_lockstep_reward_defaults(), mode="trio_lockstep")


def resolve_battery_sizing(config):
    """Resolve bus-side MW and cell-side MWh for the scaled BESS."""
    if config['facility_sizing']['mode'] == 'legacy':
        return None
    battery = config['battery']
    power = battery['rated_power_mw']
    if power is None:
        fraction = battery['power_fraction']
        power = config['datacenter_capacity_mw'] * (1.0 if fraction is None else fraction)
    energy = battery['capacity_mwh']
    if energy is None:
        duration = battery['duration_hours']
        energy = power * (2.0 if duration is None else duration)
    return float(power), float(energy)


def _refuse_utilization_keys_with_a_job_source(raw_config):
    """A job source never reads workload_file or flexible_load, so a raw config naming either is refused."""
    workload = raw_config.get('workload')
    source = workload.get('source') if isinstance(workload, dict) else None
    if source in JOB_SOURCES:
        for key in ('workload_file', 'flexible_load'):
            if key in raw_config:
                raise ValueError(f"{key} is not read with workload.source {source!r}; remove it")


def _validate_workload_source(config):
    source = config['workload']['source']
    if not isinstance(source, str) or source not in SOURCES:
        raise ValueError("workload.source must be one of 'utilization', 'job_trace', 'job_generator'")
    if source not in JOB_SOURCES:
        if 'jobs' in config:
            raise ValueError("the jobs block is read only by a job source, and workload.source is 'utilization'")
        return
    if 'jobs' not in config:
        raise ValueError(f"workload.source {source!r} requires a jobs block")
    if config['facility_sizing']['mode'] != 'scaling':
        raise ValueError(f"workload.source {source!r} requires facility_sizing.mode 'scaling'")
    if config.get('timezone_shift', 0) != 0:
        raise ValueError(f"workload.source {source!r} requires timezone_shift 0: the weather, carbon, PV and time "
                         "managers shift by it and the job portion does not, so every job would move against them")
    validate_jobs_block(config['jobs'])


def _validate_workload_config(config):
    _validate_workload_source(config)
    workload = config['workload']
    mode, rule, floor = workload['mode'], workload['rule'], workload['peak_floor_kw']
    if not isinstance(mode, str) or mode not in ('legacy', 'peak_limit'):
        raise ValueError("workload.mode must be 'legacy' or 'peak_limit'")
    if not isinstance(rule, str) or rule not in ('agent', 'peak_cap'):
        raise ValueError("workload.rule must be 'agent' or 'peak_cap'")
    if rule == 'peak_cap':
        if mode != 'peak_limit':
            raise ValueError("workload.rule 'peak_cap' requires workload.mode 'peak_limit'")
        if 'agent_ls' in config['agents']:
            raise ValueError(
                "workload.rule 'peak_cap' replaces the workload agent; remove agent_ls from agents")
    if floor is not None:
        if isinstance(floor, bool) or not isinstance(floor, (int, float, np.integer, np.floating)) \
                or not np.isfinite(float(floor)) or float(floor) < 0.0:
            raise ValueError('workload.peak_floor_kw must be None or finite and non-negative')
        if mode != 'peak_limit':
            raise ValueError("workload.peak_floor_kw requires workload.mode 'peak_limit'")
    observe = workload['observe_peak_context']
    if not isinstance(observe, bool):
        raise ValueError('workload.observe_peak_context must be a boolean')
    learned_cooling = workload['peak_context_with_learned_cooling']
    if not isinstance(learned_cooling, bool):
        raise ValueError('workload.peak_context_with_learned_cooling must be a boolean')
    if learned_cooling:
        if not observe:
            raise ValueError(
                'workload.peak_context_with_learned_cooling requires workload.observe_peak_context')
        if 'agent_dc' not in config['agents']:
            raise ValueError(
                'workload.peak_context_with_learned_cooling requires agent_dc in agents')
    if observe:
        if mode != 'peak_limit':
            raise ValueError("workload.observe_peak_context requires workload.mode 'peak_limit'")
        if 'agent_dc' in config['agents'] and not learned_cooling:
            # The headroom's dry run uses the cooling action, known in advance
            # only when the base HVAC agent holds it.
            raise ValueError(
                'workload.observe_peak_context requires the cooling hold (agent_dc not trained)')


def _validate_env_config(config):
    sizing_mode = config['facility_sizing']['mode']
    if sizing_mode not in {'legacy', 'scaling'}:
        raise ValueError('facility_sizing.mode must be legacy or scaling')
    resolve_cooling_plant(config['cooling_plant'])
    resolve_electrical(config['electrical'])
    clock = config['weather']['clock']
    if type(clock) is not str or clock not in WEATHER_CLOCKS:
        raise ValueError(f"weather.clock must be one of {WEATHER_CLOCKS}")
    resolve_ci_clock(config['carbon']['clock'], config['carbon']['utc_offset_hours'])
    battery = config['battery']
    if not isinstance(battery['peak_charge_headroom'], bool):
        raise ValueError('battery.peak_charge_headroom must be a boolean')
    if not isinstance(battery['observe_week_phase'], bool):
        raise ValueError('battery.observe_week_phase must be a boolean')
    if not isinstance(battery['discharge_mode'], str) or \
            battery['discharge_mode'] not in ('fixed_rate', 'peak_limit'):
        raise ValueError("battery.discharge_mode must be 'fixed_rate' or 'peak_limit'")
    basis = battery['peak_charge_headroom_basis']
    if not isinstance(basis, str) or basis not in ('running_peak', 'tariff'):
        raise ValueError("battery.peak_charge_headroom_basis must be 'running_peak' or 'tariff'")
    if basis == 'tariff' and not battery['peak_charge_headroom']:
        raise ValueError("battery.peak_charge_headroom_basis 'tariff' requires peak_charge_headroom")
    floor = battery['discharge_peak_floor_kw']
    if floor is not None:
        if isinstance(floor, bool) or not isinstance(floor, (int, float, np.integer, np.floating)) \
                or not np.isfinite(float(floor)) or float(floor) < 0.0:
            raise ValueError('battery.discharge_peak_floor_kw must be None or finite and non-negative')
        if battery['discharge_mode'] != 'peak_limit':
            raise ValueError("battery.discharge_peak_floor_kw requires discharge_mode 'peak_limit'")
    _validate_workload_config(config)
    timing = battery['observation_timing']
    if not isinstance(timing, str) or timing not in ('previous', 'current'):
        raise ValueError("battery.observation_timing must be 'previous' or 'current'")
    if timing == 'current' and (not config['agents'] or list(config['agents'])[-1] != 'agent_bat'):
        raise ValueError("battery.observation_timing 'current' requires agent_bat as the last agent")
    for key in ('power_fraction', 'duration_hours', 'rated_power_mw', 'capacity_mwh'):
        value = battery[key]
        if value is not None:
            if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f'battery.{key} must be finite and positive')
    if battery['rated_power_mw'] is not None and battery['power_fraction'] is not None:
        raise ValueError('battery.rated_power_mw conflicts with power_fraction')
    if battery['capacity_mwh'] is not None and battery['duration_hours'] is not None:
        raise ValueError('battery.capacity_mwh conflicts with duration_hours')
    if sizing_mode == 'legacy' and any(battery[k] is not None for k in
            ('power_fraction', 'duration_hours', 'rated_power_mw', 'capacity_mwh')):
        raise ValueError('explicit battery sizing requires facility_sizing.mode scaling')
    if sizing_mode == 'scaling':
        value = config['datacenter_capacity_mw']
        if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) <= 0:
            raise ValueError('datacenter_capacity_mw must be finite and positive')
    mode = config["reward"]["mode"]
    if mode not in {"legacy", "team_tariff_targeted_safeguards", "battery_tariff_delta",
                    "workload_lockstep", "cooling_lockstep", "trio_lockstep"}:
        raise ValueError(f"reward.mode {mode!r} is unsupported")
    if config["episode_start_policy"] not in {"legacy_random", "valid_midnight", "calendar_month"}:
        raise ValueError("episode_start_policy must be legacy_random, valid_midnight or calendar_month")
    _validate_fraction(config["flexible_load"], "flexible_load", upper_exclusive=0.9)
    if mode == "team_tariff_targeted_safeguards":
        if config["agents"] != ["agent_ls", "agent_dc", "agent_bat"]:
            raise ValueError(
                "team_tariff_targeted_safeguards requires agents in LS, DC, battery order"
            )
        if config["episode_start_policy"] not in {"valid_midnight", "calendar_month"}:
            raise ValueError(
                "team_tariff_targeted_safeguards requires valid_midnight or calendar_month"
            )
        for key, value in config["reward"].items():
            if key == "mode":
                continue
            if not np.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"reward.{key} must be finite and non-negative")
        if config["reward"]["scale"] == 0.0:
            raise ValueError("reward.scale must be positive")
    if mode == "battery_tariff_delta":
        # The no-battery counterfactual bill is exact only while battery
        # actions cannot change facility load, i.e. workload and cooling are
        # fixed rules and the battery is the only learner.
        if not config["agents"] or list(config["agents"]) != ["agent_bat"]:
            raise ValueError("battery_tariff_delta requires agents == ['agent_bat']")
        if config["episode_start_policy"] not in {"valid_midnight", "calendar_month"}:
            raise ValueError("battery_tariff_delta requires valid_midnight or calendar_month")
        for key, value in config["reward"].items():
            if key == "mode":
                continue
            if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"reward.{key} must be finite and non-negative")
        if config["reward"]["scale"] == 0.0:
            raise ValueError("reward.scale must be positive")
    if mode == "workload_lockstep":
        # The workload agent learns beside a frozen battery actor; cooling is a
        # fixed hold. The lockstep wrapper drives begin_step, so the battery
        # must see this interval's load.
        if not config["agents"] or list(config["agents"]) != ["agent_ls", "agent_bat"]:
            raise ValueError("workload_lockstep requires agents == ['agent_ls', 'agent_bat']")
        if config["episode_start_policy"] not in {"valid_midnight", "calendar_month"}:
            raise ValueError("workload_lockstep requires valid_midnight or calendar_month")
        if config["workload"]["mode"] != "peak_limit":
            raise ValueError("workload_lockstep requires workload.mode 'peak_limit'")
        if config["battery"]["observation_timing"] != "current":
            raise ValueError("workload_lockstep requires battery.observation_timing 'current'")
        for key, value in config["reward"].items():
            if key == "mode":
                continue
            if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"reward.{key} must be finite and non-negative")
        if config["reward"]["scale"] == 0.0:
            raise ValueError("reward.scale must be positive")
    if mode == "cooling_lockstep":
        # The cooling agent learns beside the in-environment workload rule and
        # a frozen battery actor. The lockstep wrapper drives begin_step, so
        # the battery must see this interval's load.
        if not config["agents"] or list(config["agents"]) != ["agent_dc", "agent_bat"]:
            raise ValueError("cooling_lockstep requires agents == ['agent_dc', 'agent_bat']")
        if config["episode_start_policy"] not in {"valid_midnight", "calendar_month"}:
            raise ValueError("cooling_lockstep requires valid_midnight or calendar_month")
        if config["workload"]["mode"] != "peak_limit":
            raise ValueError("cooling_lockstep requires workload.mode 'peak_limit'")
        if config["workload"]["rule"] != "peak_cap":
            raise ValueError("cooling_lockstep requires workload.rule 'peak_cap'")
        if config["battery"]["observation_timing"] != "current":
            raise ValueError("cooling_lockstep requires battery.observation_timing 'current'")
        for key, value in config["reward"].items():
            if key == "mode":
                continue
            if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"reward.{key} must be finite and non-negative")
        if config["reward"]["scale"] == 0.0:
            raise ValueError("reward.scale must be positive")
    if mode == "trio_lockstep":
        # Workload, cooling and battery agents learn together on one team
        # reward. The workload agent is present, so the workload rule is
        # 'agent'. The lockstep wrapper drives begin_step, so the battery must
        # see this interval's load.
        if not config["agents"] or list(config["agents"]) != ["agent_ls", "agent_dc", "agent_bat"]:
            raise ValueError(
                "trio_lockstep requires agents == ['agent_ls', 'agent_dc', 'agent_bat']")
        if config["episode_start_policy"] not in {"valid_midnight", "calendar_month"}:
            raise ValueError("trio_lockstep requires valid_midnight or calendar_month")
        if config["workload"]["mode"] != "peak_limit":
            raise ValueError("trio_lockstep requires workload.mode 'peak_limit'")
        if config["battery"]["observation_timing"] != "current":
            raise ValueError("trio_lockstep requires battery.observation_timing 'current'")
        for key, value in config["reward"].items():
            if key == "mode":
                continue
            if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"reward.{key} must be finite and non-negative")
        if config["reward"]["scale"] == 0.0:
            raise ValueError("reward.scale must be positive")


def _validate_fraction(value, name, upper_exclusive):
    if isinstance(value, bool) or not np.isfinite(float(value)) or not 0.0 <= float(value) < upper_exclusive:
        raise ValueError(f"{name} must be finite in [0, {upper_exclusive})")


class SustainDC(gym.Env):
    def __init__(self, env_config):
        '''
        Initialize the SustainDC environment.

        Args:
            env_config (dict): Dictionary containing parameters as defined in 
                               EnvConfig above.
        '''
        super().__init__()

        # Initialize the environment config
        env_config = EnvConfig(env_config)
        # A job source replaces the utilization trace: JobWorkloadManager stands in for Workload_Manager and JobLoadEnv
        # for the load-shifting environment. workload_file and flexible_load are then never read.
        self.workload_source = env_config['workload']['source']
        self._job_mode = self.workload_source in JOB_SOURCES

        # Create environments and agents
        self.agents = env_config['agents']
        self.rbc_agents = env_config.get('rbc_agents', [])
        
        self.location = env_config['location']
        
        self.ci_file = env_config['cintensity_file']
        self.weather_file = env_config['weather_file']
        self.workload_file = env_config['workload_file']
        
        self.max_bat_cap_Mw = env_config['max_bat_cap_Mw']
        self.battery_config = env_config['battery']
        self.workload_config = env_config['workload']
        self.observe_week_phase = self.battery_config['observe_week_phase']
        self.observe_peak_context = self.workload_config['observe_peak_context']
        self._pending_ls_dc_actions = None
        self.facility_sizing = env_config['facility_sizing']
        self.cooling_plant = env_config['cooling_plant']
        self.electrical = env_config['electrical']
        self.battery_sizing = resolve_battery_sizing(env_config)
        self.reward_config = env_config['reward']
        self.episode_start_policy = env_config['episode_start_policy']
        self.indv_reward = env_config['individual_reward_weight']
        self.collab_reward = (1 - self.indv_reward) / 2
        
        self.flexible_load = env_config['flexible_load']

        self.datacenter_capacity_mw = env_config['datacenter_capacity_mw']
        self.dc_config_file = env_config['dc_config_file']
        self.timezone_shift = env_config['timezone_shift']
        self.weather_config = env_config['weather']
        self.carbon_config = env_config['carbon']
        self.pv_config = env_config['pv']
        self.days_per_episode = env_config['days_per_episode']
        
        # Assign month according to worker index, if available
        if hasattr(env_config, 'worker_index'):
            self.month = int((env_config.worker_index - 1) % 12)
        else:
            self.month = env_config.get('month')

        self.evaluation_mode = env_config['evaluation']

        self._agent_ids = set(self.agents)

        ci_loc, wea_loc = obtain_paths(self.location)
        # An explicit carbon-intensity file selects a custom profile while
        # preserving the location-derived weather file.
        # CI_Manager uses its filename only when location is empty.
        # The data-centre factory still needs the scenario location, because
        # it selects the cooling-plant design ambient from it.
        dc_loc = ci_loc
        if self.ci_file:
            ci_loc = ""
        
        self._legacy_energy_history = deque(maxlen=10000)
        ls_reward_method = 'default_ls_reward' if not 'ls_reward' in env_config.keys() else env_config['ls_reward']
        self.ls_reward_method = reward_creator.get_reward_method(ls_reward_method)

        dc_reward_method =  'default_dc_reward' if not 'dc_reward' in env_config.keys() else env_config['dc_reward']
        self.dc_reward_method = reward_creator.get_reward_method(dc_reward_method)
        
        bat_reward_method = 'default_bat_reward' if not 'bat_reward' in env_config.keys() else env_config['bat_reward']
        self.bat_reward_method = reward_creator.get_reward_method(bat_reward_method)
        
        n_vars_energy, n_vars_battery = 0, 0  # For partial observability (for p.o.)
        self.n_vars_ci = 8
        n_vars_ci = self.n_vars_ci
        if not self._job_mode:
            self.ls_env = make_ls_env(month=self.month, test_mode=self.evaluation_mode, n_vars_ci=n_vars_ci,
                                      n_vars_energy=n_vars_energy, n_vars_battery=n_vars_battery,
                                      queue_max_len=1000,
                                      flexible_workload_ratio=self.flexible_load)
        self.dc_env, _ = make_dc_pyeplus_env(month=self.month + 1, location=dc_loc, max_bat_cap_Mw=self.max_bat_cap_Mw, use_ls_cpu_load=True,
                                             datacenter_capacity_mw=self.datacenter_capacity_mw, dc_config_file=self.dc_config_file, add_cpu_usage=False,
                                             facility_sizing_mode=self.facility_sizing['mode'],
                                             cooling_plant=self.cooling_plant,
                                             electrical=self.electrical)
        if self._job_mode:
            # Built once the facility is sized: the fleet must match its IT design power.
            self.workload_m = self._make_job_manager(env_config['jobs'])
            self.ls_env = JobLoadEnv(self.workload_m, mode=self.workload_config['mode'])
        battery_power, battery_energy = self.battery_sizing or (None, self.dc_env.ranges['max_battery_energy_Mwh'])
        self.bat_env = make_bat_fwd_env(month=self.month, max_bat_cap_Mwh=battery_energy,
                                        rated_power_mw=battery_power,
                                        max_dc_pw_MW=self.dc_env.ranges['Facility Total Electricity Demand Rate(Whole Building)'][1] / 1e6,
                                        dcload_max=self.dc_env.ranges['Facility Total Electricity Demand Rate(Whole Building)'][1],
                                        dcload_min=self.dc_env.ranges['Facility Total Electricity Demand Rate(Whole Building)'][0],
                                        n_fwd_steps=n_vars_ci,
                                        round_trip_efficiency=self.battery_config['round_trip_efficiency'],
                                        degradation_cost_c_per_kwh=self.battery_config['degradation_cost_c_per_kwh'],
                                        initial_soc=self.battery_config['initial_soc'],
                                        discharge_mode=self.battery_config['discharge_mode'],
                                        observe_week_phase=self.observe_week_phase)

        self.bat_env.dcload_max = self.dc_env.power_ub_kW / 4  # Assuming 15 minutes timestep. Kwh
        
        self.bat_env.dcload_min = self.dc_env.power_lb_kW / 4  # Assuming 15 minutes timestep. Kwh
        
        self._obs_space_in_preferred_format = True
        
        self.observation_space = []
        self.action_space = []
        
        # Do nothing controllers
        self.base_agents = {}
        
        flexible_load = 0
        
        # Create the observation/action space if the agent is used for training.
        # Otherwise, create the base agent for the environment.
        if "agent_ls" in self.agents:
            if self.observe_peak_context:
                self.observation_space.append(spaces.Box(
                    low=-2.0, high=2.0, shape=(self._LS_BASE_LEN + 3,), dtype=np.float32))
            else:
                self.observation_space.append(self.ls_env.observation_space)
            self.action_space.append(self.ls_env.action_space)
            flexible_load = self.flexible_load
        else:
            self.base_agents["agent_ls"] = BaseLoadShiftingAgent()
            
        if "agent_dc" in self.agents:
            self.observation_space.append(self.dc_env.observation_space)
            self.action_space.append(self.dc_env.action_space)
        else:
            self.base_agents["agent_dc"] = BaseHVACAgent()
            
        if "agent_bat" in self.agents:
            self.observation_space.append(self.bat_env.observation_space)
            self.action_space.append(self.bat_env.action_space)
        else:
            self.base_agents["agent_bat"] = BaseBatteryAgent()
            
        # ls_state[0:10]->10 variables
        # dc_state[4:9] & bat_state[5]->5+1 variables

        # Create the managers: date/hour/time manager, workload manager, weather manager, and CI manager.
        self.init_day = get_init_day(self.month)
        self.ranges_day = [max(0, self.init_day - 7), min(364, self.init_day + 7)]
        self.t_m = Time_Manager(self.init_day, timezone_shift=self.timezone_shift, days_per_episode=self.days_per_episode)
        if not self._job_mode:
            self.workload_m = Workload_Manager(init_day=self.init_day, workload_filename=self.workload_file, timezone_shift=self.timezone_shift)
        self.weather_m = Weather_Manager(init_day=self.init_day, location=wea_loc, filename=self.weather_file, timezone_shift=self.timezone_shift, randomize=self.weather_config['randomize'], clock=self.weather_config['clock'])
        self.pv_m = PV_Manager(
            epw_filename=wea_loc,
            datacenter_capacity_mw=self.datacenter_capacity_mw,
            timezone_shift=self.timezone_shift,
            init_day=self.init_day,
            **self.pv_config,
        )
        self.ci_m = CI_Manager(init_day=self.init_day, location=ci_loc, filename=self.ci_file, future_steps=n_vars_ci, timezone_shift=self.timezone_shift,
                               clock=self.carbon_config['clock'], utc_offset_hours=self.carbon_config['utc_offset_hours'])
        if self.carbon_config['clock'] != 'legacy' and \
                self.carbon_config['utc_offset_hours'] != self.weather_m.epw_utc_offset_hours:
            raise ValueError(
                f"carbon.utc_offset_hours {self.carbon_config['utc_offset_hours']!r} disagrees with the "
                f"weather file's UTC offset {self.weather_m.epw_utc_offset_hours!r}")
        self.sample_whole_year = env_config.get('sample_whole_year', False)
        self.pricing_config = load_pricing_config(env_config, _REPO_ROOT)
        self.price_m = PriceManager.from_config(
            self.pricing_config,
            datacenter_capacity_mw=self.datacenter_capacity_mw,
            future_steps=n_vars_ci,
        )
        # Battery-only reward: a second, independent pricing model meters the
        # same facility load with the battery idle. It feeds only the reward;
        # observations, billing and evaluation use price_m alone.
        self._counterfactual_price_m = (
            PriceManager.from_config(
                self.pricing_config,
                datacenter_capacity_mw=self.datacenter_capacity_mw,
                future_steps=n_vars_ci,
            )
            if self.reward_config["mode"] == "battery_tariff_delta" else None
        )

        # This actions_are_logits is True only for MADDPG if isscontinuous actions is used on the algorithm.
        self.actions_are_logits = env_config.get("actions_are_logits", False)
        
        # # Plots for the rendering
        # # Load and scale icons for the visualization using Matplotlib
        # self.datacenter_icon = mpimg.imread('/lustre/guillant/dc-rl/icons/data_center_icon2.png')
        # self.temperature_icon = mpimg.imread('/lustre/guillant/dc-rl/icons/thermostat_icon.png')
        # self.battery_icon = mpimg.imread('/lustre/guillant/dc-rl/icons/battery_icon.png')
        # self.background_image = mpimg.imread('/lustre/guillant/dc-rl/icons/background_v2.png')

        # # Resize images if necessary
        # from PIL import Image
        # self.datacenter_icon = self.resize_image(self.datacenter_icon, (1024, 1024))
        # self.temperature_icon = self.resize_image(self.temperature_icon, (50, 50))
        # self.battery_icon = self.resize_image(self.battery_icon, (50, 50))
        # self.background_image = self.resize_image(self.background_image, (1600, 900))  # Adjust the size as needed

        # self.BG_COLOR = (1.0, 1.0, 1.0)  # White background in normalized RGB
        # self.BAR_COLOR = (105/255, 179/255, 162/255)  # Normalize RGB values to [0,1]
        # self.FONT_COLOR = 'black'
        # self.fontsize = 20  # Default font size
        
        # self.carbon_intensity_history = deque(maxlen=96+1)  # Store the carbon intensity history for plotting
        # self.external_temperature_history = deque(maxlen=96+1)  # Store the carbon intensity history for plotting
        
        # # Initialize a thread-safe queue to share data
        # self.data_queue = queue.Queue()

        # Initialize the dashboard
        # Only launch this dashboard for the render environment
        self.is_render = env_config.get("is_render", False)
        if self.is_render:
            self.evaluation_render_dir = './results/evaluation_render'
            self.dashboard = Dashboard(self.evaluation_render_dir)
            self.dashboard.start()


    def seed(self, seed=None):
        """Set the random seed for the environment."""
        seed = seed or 1
        np.random.seed(seed)
        random.seed(seed)
        if torch is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self._seed_spaces()

    def _seed_spaces(self):
        """Seed the action and observation spaces."""
        if hasattr(self, 'action_space') and hasattr(self.action_space, 'seed'):
            self.action_space.seed(self.seed)
        if hasattr(self, 'observation_space') and hasattr(self.observation_space, 'seed'):
            self.observation_space.seed(self.seed)
    
    def normalize_ci(ci_values):
        ci_min = np.min(ci_values)
        ci_max = np.max(ci_values)
        ci_norm = (ci_values - ci_min) / (ci_max - ci_min + 1e-8)  # Add epsilon to avoid division by zero
        return ci_norm
    
    def extract_ci_features(self, ci_values, current_ci):
        # Calculate statistical measures
        ci_mean = np.mean(ci_values)
        ci_std = np.std(ci_values)
        ci_variance = ci_std ** 2

        # Calculate gradients
        ci_gradient = np.gradient(np.hstack((current_ci, ci_values)))
        # ci_second_derivative = np.gradient(ci_gradient)

        # Normalize gradients
        # ci_gradient_norm = ci_gradient / (np.max(np.abs(ci_gradient)) + 1e-8)
        # ci_second_derivative_norm = ci_second_derivative / (np.max(np.abs(ci_second_derivative)) + 1e-8)

        # Identify peaks and valleys
        peaks = np.where((ci_gradient[:-1] > 0) & (ci_gradient[1:] <= 0))[0]
        valleys = np.where((ci_gradient[:-1] < 0) & (ci_gradient[1:] >= 0))[0]

        # Time to next peak or valley
        time_to_next_peak = peaks[0] if len(peaks) > 0 else len(ci_values)
        time_to_next_valley = valleys[0] if len(valleys) > 0 else len(ci_values)

        # Relative CI position
        ci_percentile = np.clip((current_ci - ci_mean) / (ci_std + 1e-8), -2.0, 2.0)

        # Assemble features
        ci_features = np.array([
                                ci_mean,
                                ci_std,
                                ci_percentile,
                                time_to_next_peak/len(ci_values),
                                time_to_next_valley/len(ci_values),
                            ])

        return ci_features

    # --- Observation layout, single source of truth -------------------------
    # Every agent's state starts with the same prefix:
    #   t_i[:4]      cos_hour, sin_hour, cos_day, sin_day   (4)
    #   current_ci                                           (1)
    #   ci_features  2 slopes + extract_ci_features()'s 5    (7)
    # and ends with _price_feature_block()'s 3 slots. The per-agent middle
    # differs. harl/envs/sustaindc/harlsustaindc_env.py picks individual
    # features out of dc_state/bat_state by POSITION to build the critic's
    # shared observation, so those positions are published here rather than
    # hardcoded there -- changing the prefix once silently fed the critic the
    # wrong feature (normalized peak demand instead of battery SOC).
    OBS_PREFIX_LEN = 4 + 1 + 7          # time + current_ci + ci_features = 12

    # dc_state middle: current_workload, next_workload, current_out_temp, next_out_temp
    DC_IDX = {
        "current_workload": OBS_PREFIX_LEN + 0,
        "next_workload": OBS_PREFIX_LEN + 1,
        "current_out_temp": OBS_PREFIX_LEN + 2,
        "next_out_temp": OBS_PREFIX_LEN + 3,
        "setpoint_ratio": OBS_PREFIX_LEN + 4,
    }
    # bat_state middle: workload, temperature, SoC, gross DC load, billing
    # peak, month fraction.
    # The gross-load slot holds the previous interval's load in reset/step
    # observations; begin_step's decision observation ('current' timing)
    # replaces it with this interval's load, metered before battery dispatch.
    BAT_IDX = {
        "current_workload": OBS_PREFIX_LEN + 0,
        "current_temperature": OBS_PREFIX_LEN + 1,
        "battery_soc": OBS_PREFIX_LEN + 2,
        "previous_facility_load_ratio": OBS_PREFIX_LEN + 3,
        "billing_peak_ratio": OBS_PREFIX_LEN + 4,
        "month_fraction": OBS_PREFIX_LEN + 5,
    }
    # Present only with battery.observe_week_phase; kept out of BAT_IDX so
    # code that iterates BAT_IDX never meets a slot the 30-value form lacks.
    BAT_WEEK_IDX = {
        "week_phase_cos": OBS_PREFIX_LEN + 6,
        "week_phase_sin": OBS_PREFIX_LEN + 7,
    }

    @staticmethod
    def _week_phase_of(day_of_year, hour):
        """cos and sin of the decision interval's position in the workload
        trace's 168-hour cycle, each scaled to [0, 1]. The day wraps at 365
        like the trace index, so day 365 is trace day 0."""
        hours = (int(day_of_year) % 365 % 7) * 24.0 + float(hour)
        angle = 2.0 * np.pi * hours / 168.0
        return (float(np.cos(angle) * 0.5 + 0.5), float(np.sin(angle) * 0.5 + 0.5))

    @staticmethod
    def _month_fraction_of(day_of_year, hour):
        """Fraction of the decision interval's calendar month already elapsed,
        in [0, 1): 0.0 at the month's first interval, just under 1.0 at its
        last (non-leap calendar months, matching the billing period)."""
        day = int(day_of_year) % 365
        month_index = bisect.bisect_right(_MONTH_START_DAYS, day) - 1
        month_start = _MONTH_START_DAYS[month_index]
        month_end = (*_MONTH_START_DAYS[1:], 365)[month_index]
        return (((day - month_start) * 24.0 + float(hour))
                / ((month_end - month_start) * 24.0))

    def _pv_feature_block(self):
        """Current normalized PV AC plus the next eight interval forecasts."""
        return np.hstack((
            self.pv_m.get_current_ac_norm(),
            self.pv_m.get_forecast_ac_norm(),
        )).astype(np.float32)

    def _price_feature_block(self):
        """Return the normalized price, billing progress, and normalized peak.

        Values describe the next decision interval (the clock every other
        observation feature is on), after the just-finished interval has been
        billed. Computed once per step and shared by all three state builders,
        mirroring how the CI block is threaded through.
        """
        return np.array([
            self.price_m.get_decision_price(),
            self.price_m.get_decision_billing_progress_fraction(),
            self.price_m.get_decision_normalized_peak(),
        ], dtype=np.float32)

    def _create_ls_state(self, t_i, current_workload, queue_status, current_ci, ci_future, ci_past, next_workload, current_out_temperature, next_out_temperature, next_n_out_temperature, oldest_task_age, average_task_age, ls_task_age_histogram, pv_features, price_features):
        """
        Create the state of the load shifting environment.

        Returns:
            np.ndarray: State of the load shifting environment.
        """
        # cos_hour, sin_hour, cos_day, sin_day -- season included: HQ's winter
        # period (Dec 1 - Mar 31) drives the demand ratchet and Rate L's
        # overrun charge, so the agent must be able to tell the season.
        time_cos_sin = t_i[:4]

        # CI Trend analysis
        trend_smoothing_window = 4
        smoothed_ci_future = np.convolve(np.hstack((current_ci, ci_future[:16])), np.ones(trend_smoothing_window), 'valid') / trend_smoothing_window
        smoothed_ci_past = np.convolve(np.hstack((ci_past, current_ci)), np.ones(trend_smoothing_window), 'valid') / trend_smoothing_window
        
        # Slope the next 4 hours of CI and the previous 1 hour of CI
        ci_future_slope = np.polyfit(range(len(smoothed_ci_future)), smoothed_ci_future, 1)[0]
        ci_past_slope = np.polyfit(range(len(smoothed_ci_past)), smoothed_ci_past, 1)[0]

        # Extract features for future and past CI
        ci_future_features = self.extract_ci_features(ci_future, current_ci)
        # ci_past_features = self.extract_ci_features(ci_past, current_ci)

        # Assemble CI features
        ci_features = np.hstack([
                        ci_future_slope, ci_past_slope,
                        ci_future_features
                    ])

        # Weather trend analysis
        temperature_slope = np.polyfit(range(len(next_n_out_temperature) + 1), np.hstack([current_out_temperature, next_n_out_temperature]), 1)[0]
        
        # Extract features for the future temperature
        temperature_features = self.extract_ci_features(next_n_out_temperature, current_out_temperature)
        
        # Assemble temperature features
        temperature_features = np.hstack([
                                        temperature_slope, temperature_features
                                    ])
        
        # Combine all features into the state
        ls_state = np.float32(np.hstack((
                                        time_cos_sin,
                                        current_ci,
                                        ci_features,
                                        oldest_task_age,
                                        average_task_age,
                                        queue_status,
                                        current_workload,
                                        current_out_temperature,
                                        temperature_features,
                                        ls_task_age_histogram,
                                        pv_features,
                                        price_features
                                    )))
        if self.observe_peak_context:
            ls_state = np.hstack((ls_state, self._ls_peak_context_features()))
        expected = self._LS_BASE_LEN + (3 if self.observe_peak_context else 0)
        if len(ls_state) != expected:
            print(f'Error: {len(ls_state)}')
        return ls_state

    _LS_BASE_LEN = 40

    def _ls_peak_context_features(self):
        """Month fraction, main SOC and causal headroom for the decision interval.

        Built after every manager, the billing state, the clock and the workload
        ledger describe the decision interval, and before its workload runs.
        The headroom is theta - (planned noop power - PV) from the same context
        and plan the peak_limit actuator uses, under the cooling hold. A learned
        cooling agent has not acted yet, so the hold is read directly
        (workload.peak_context_with_learned_cooling).
        """
        if 'agent_dc' in self.agents:
            hold = np.int64(1)
        else:
            hold = self.base_agents['agent_dc'].act()
        context = self._workload_peak_context(hold)
        headroom_kw = context['theta_kw'] - (
            self.ls_env.planned_noop_kw(context) - context['pv_kw'])
        return np.array([
            self._decision_month_fraction,
            self.bat_env.get_battery_soc(),
            headroom_kw / (self.datacenter_capacity_mw * 1000.0),
        ], dtype=np.float32)

    def _create_dc_state(self, t_i, current_workload, next_workload, current_ci, ci_future, ci_past, current_out_temperature, next_out_temperature, pv_features, price_features):
        """
        Create the state of the data center environment.

        Returns:
            np.ndarray: State of the data center environment.
        """
        # cos_hour, sin_hour, cos_day, sin_day -- season included: HQ's winter
        # period (Dec 1 - Mar 31) drives the demand ratchet and Rate L's
        # overrun charge, so the agent must be able to tell the season.
        time_cos_sin = t_i[:4]
        
        # CI Trend analysis
        trend_smoothing_window = 4
        smoothed_ci_future = np.convolve(np.hstack((current_ci, ci_future[:16])), np.ones(trend_smoothing_window), 'valid') / trend_smoothing_window
        smoothed_ci_past = np.convolve(np.hstack((ci_past, current_ci)), np.ones(trend_smoothing_window), 'valid') / trend_smoothing_window
        
        # Slope the next 4 hours of CI and the previous 1 hour of CI
        ci_future_slope = np.polyfit(range(len(smoothed_ci_future)), smoothed_ci_future, 1)[0]
        ci_past_slope = np.polyfit(range(len(smoothed_ci_past)), smoothed_ci_past, 1)[0]

        # Extract features for future and past CI
        ci_future_features = self.extract_ci_features(ci_future, current_ci)

        # Assemble CI features
        ci_features = np.hstack([
                        ci_future_slope, ci_past_slope,
                        ci_future_features
                    ])


        dc_state = np.float32(np.hstack((time_cos_sin,
                                         current_ci,
                                         ci_features,
                                         current_workload,
                                         next_workload,
                                         current_out_temperature,
                                         next_out_temperature,
                                         self.dc_env.raw_curr_stpt / self.dc_env.max_temp,
                                         pv_features,
                                         price_features,
                                        )))

        return dc_state


    def _facility_load_ratio(self, load_kw):
        """Gross facility load as a fraction of the facility rating."""
        return load_kw / (self.datacenter_capacity_mw * 1000.0)

    def _create_bat_state(self, t_i, current_workload, battery_soc, current_ci, ci_future, ci_past, current_temperature, pv_features, price_features, previous_facility_load_kw):
        """
        Create the state of the battery environment.

        Returns:
            np.ndarray: State of the battery environment.
        """
        # cos_hour, sin_hour, cos_day, sin_day -- season included: HQ's winter
        # period (Dec 1 - Mar 31) drives the demand ratchet and Rate L's
        # overrun charge, so the agent must be able to tell the season.
        time_cos_sin = t_i[:4]
        
        # CI Trend analysis
        trend_smoothing_window = 4
        smoothed_ci_future = np.convolve(np.hstack((current_ci, ci_future[:16])), np.ones(trend_smoothing_window), 'valid') / trend_smoothing_window
        smoothed_ci_past = np.convolve(np.hstack((ci_past, current_ci)), np.ones(trend_smoothing_window), 'valid') / trend_smoothing_window
        
        # Slope the next 4 hours of CI and the previous 1 hour of CI
        ci_future_slope = np.polyfit(range(len(smoothed_ci_future)), smoothed_ci_future, 1)[0]
        ci_past_slope = np.polyfit(range(len(smoothed_ci_past)), smoothed_ci_past, 1)[0]

        # Extract features for future and past CI
        ci_future_features = self.extract_ci_features(ci_future, current_ci)

        # Assemble CI features
        ci_features = np.hstack([
                        ci_future_slope, ci_past_slope,
                        ci_future_features
                    ])


        week_phase = (self._decision_week_phase,) if self.observe_week_phase else ()
        bat_state = np.float32(np.hstack((time_cos_sin,
                                          current_ci,
                                          ci_features,
                                          current_workload,
                                          current_temperature,
                                          battery_soc,
                                          self._facility_load_ratio(previous_facility_load_kw),
                                          self.price_m.state.running_peak_kw / (self.datacenter_capacity_mw * 1000.0),
                                          self._decision_month_fraction,
                                          *week_phase,
                                          pv_features,
                                          price_features
                                        )))
        return bat_state


    def reset(self, *, seed=None, options=None):
        """
        Reset the environment.

        Args:
            seed (int, optional): Random seed.
            options (dict, optional): Environment options.

        Returns:
            states (dict): Dictionary of states.
            infos (dict): Dictionary of infos.
        """
        options = {} if options is None else options
        if not isinstance(options, dict):
            raise ValueError("reset options must be a dictionary")
        if set(options) - {"init_day", "init_hour"}:
            raise ValueError("unknown reset options")
        fixed = bool(options)
        if fixed:
            if set(options) != {"init_day", "init_hour"}:
                raise ValueError("fixed reset requires init_day and init_hour")
            day, hour = options["init_day"], options["init_hour"]
            if (isinstance(day, bool) or not isinstance(day, (int, np.integer))
                    or isinstance(hour, bool) or not isinstance(hour, (int, np.integer))
                    or not 0 <= day < 365 or not 0 <= hour < 24):
                raise ValueError("init_day and init_hour must be valid integer clock values")
            if self.episode_start_policy == "calendar_month":
                if hour != 0 or day not in _MONTH_START_DAYS:
                    raise ValueError("calendar_month reset requires a month-start midnight")
                days = (*_MONTH_START_DAYS[1:], 365)[_MONTH_START_DAYS.index(day)] - day
            else:
                days = self.days_per_episode
            end_step = (day + days) * 96 + hour * 4
            workload_length = (self.workload_m.n_intervals if self._job_mode
                               else len(self.workload_m.original_data))
            source_lengths = (365 * 96, workload_length,
                              len(self.weather_m.original_temp_data),
                              len(self.ci_m.original_data), len(self.pv_m.ac_kw))
            # Managers advance even on the terminal step, so the endpoint itself
            # must be addressable without wrapping.
            if (end_step > min(source_lengths) if self.episode_start_policy == "calendar_month"
                    else end_step >= min(source_lengths)):
                raise ValueError("fixed episode must fit within the source year")
        if seed is not None:
            self.seed(seed)

        # Reset termination and reward flags for all agents
        self.ls_terminated = self.dc_terminated = self.bat_terminated = False
        self.ls_truncated = self.dc_truncated = self.bat_truncated = False
        self._legacy_energy_history.clear()
        self.ls_reward = self.dc_reward = self.bat_reward = 0

        # Reset the managers. Ordinary resets intentionally start independent
        # billing episodes; price state is never implicitly carried.
        if fixed:
            random_init_day, random_init_hour = int(day), int(hour)
        elif self.episode_start_policy == "calendar_month":
            random_init_day = random.choice(_MONTH_START_DAYS)
            random_init_hour = 0
        elif self.episode_start_policy == "valid_midnight":
            random_init_day = random.randint(0, 365 - self.days_per_episode)
            random_init_hour = 0
        elif self.sample_whole_year:
            # Sample the episode's start day from the whole year for legacy
            # configurations, which retain their existing source-wrap behavior.
            random_init_day = random.randint(0, 364)
            random_init_hour = random.randint(0, 23)
        else:
            random_init_day = random.randint(max(0, self.ranges_day[0]), min(364, self.ranges_day[1]))
            random_init_hour = random.randint(0, 23)
        self.current_hour = random_init_hour
        self._decision_month_fraction = self._month_fraction_of(
            random_init_day, random_init_hour)
        self._decision_week_phase = self._week_phase_of(random_init_day, random_init_hour)
        if self.episode_start_policy == "calendar_month":
            month_index = _MONTH_START_DAYS.index(random_init_day)
            month_end = (*_MONTH_START_DAYS[1:], 365)[month_index]
            self.t_m.simulated_total_timesteps = (month_end - random_init_day) * 96
        else:
            self.t_m.simulated_total_timesteps = self.days_per_episode * 96

        t_i = self.t_m.reset(init_day=random_init_day, init_hour=random_init_hour)
        workload = self.workload_m.reset(init_day=random_init_day, init_hour=random_init_hour)  # Workload manager
        temp, norm_temp, wet_bulb, norm_wet_bulb = self.weather_m.reset(init_day=random_init_day, init_hour=random_init_hour)  # Weather manager
        pv_ac_kwh, pv_forecast_kwh = self.pv_m.reset(init_day=random_init_day, init_hour=random_init_hour, future_steps=self.n_vars_ci)
        ci_i, ci_i_future, ci_i_denorm = self.ci_m.reset(init_day=random_init_day, init_hour=random_init_hour)  # CI manager. ci_i -> CI in the current timestep.
        # Preserve model-neutral billing state across normal resets.
        self.price_m.reset(init_day=random_init_day, init_hour=random_init_hour)
        # Pending winter overrun charge at the last reward, for the lockstep modes.
        self._previous_pending_additional_c = (
            self.price_m.get_pending_additional_c()
            if self.reward_config["mode"] in {"workload_lockstep", "cooling_lockstep",
                                              "trio_lockstep"} else 0.0
        )
        if self._counterfactual_price_m is not None:
            self._counterfactual_price_m.reset(init_day=random_init_day, init_hour=random_init_hour)

        # Set the external ambient temperature to data center environment
        self.dc_env.set_ambient_temp(temp, wet_bulb)
        
        # Update the workload of the load shifting environment
        self.ls_env.update_workload(workload)
        self.ls_env.update_current_date(random_init_day, random_init_hour)
        if self._job_mode:
            start_s = self.workload_m.interval[0]
            self.ls_env.set_episode_bounds(start_s, start_s + self.t_m.simulated_total_timesteps * INTERVAL_S)
        
        # Reset all the environments
        ls_s, self.ls_info = self.ls_env.reset()
        self.dc_state, self.dc_info = self.dc_env.reset()
        bat_s, self.bat_info = self.bat_env.reset()
        self._episode_start_soc = self.bat_env.get_battery_soc()
        self._terminal_soc_settled = False
        self._previous_facility_load_kw = 0.0
        self._pending_ls_dc_actions = None

        current_workload = self.workload_m.get_current_workload()
        next_workload = self.workload_m.get_next_workload()
        
        current_out_temperature = self.weather_m.get_current_temperature()
        next_out_temperature = self.weather_m.get_next_temperature()
        next_n_out_temperature = self.weather_m.get_n_next_temperature(n=16)
        
        # ls_state -> [time (sine/cosine enconded), original ls observation, current+future normalized CI]
        queue_status = self.ls_info['ls_norm_tasks_in_queue']
        ci_i_past = self.ci_m.get_n_past_ci(n=16)
        oldest_task_age = self.ls_info['ls_oldest_task_age']
        average_task_age = self.ls_info['ls_average_task_age']
        ls_task_age_histogram = self.ls_info['ls_task_age_histogram']
        pv_features = self._pv_feature_block()
        price_features = self._price_feature_block()
        self.ls_state = self._create_ls_state(t_i, workload, queue_status, ci_i, ci_i_future, ci_i_past, next_workload, current_out_temperature, next_out_temperature, next_n_out_temperature, oldest_task_age, average_task_age, ls_task_age_histogram, pv_features, price_features)

        self.dc_state = self._create_dc_state(t_i, current_workload, next_workload,  ci_i, ci_i_future, ci_i_past, current_out_temperature, next_out_temperature, pv_features, price_features)
        # bat_state -> [time (sine/cosine enconded), battery SoC, current+future normalized CI]
        # self.bat_state = np.float32(np.hstack((t_i, bat_s, ci_i_future)))
        battery_soc = self.bat_env.get_battery_soc()
        self.bat_state = self._create_bat_state(t_i, current_workload, battery_soc, ci_i, ci_i_future, ci_i_past, current_out_temperature, pv_features, price_features, self._previous_facility_load_kw)

        # Update ci in the battery environment
        self.bat_env.update_ci(ci_i_denorm, ci_i_future[0])

        # States should be a dictionary with agent names as keys and their observations as values
        states = {}
        self.infos = {}
        # Update states and infos considering the agents defined in the environment config self.agents.
        if "agent_ls" in self.agents:
            states["agent_ls"] = self.ls_state
        if "agent_dc" in self.agents:
            states["agent_dc"] = self.dc_state
        if "agent_bat" in self.agents:
            states["agent_bat"] = self.bat_state

        # Prepare the infos dictionary with common and individual agent information
        self.infos = {
            'agent_ls': self.ls_info,
            'agent_dc': self.dc_info,
            'agent_bat': self.bat_info,
            '__common__': {
                'time': t_i,
                'workload': workload,
                'weather': temp,
                'ci': ci_i,
                'ci_future': ci_i_future,
                'pv_ac_kwh': self.pv_m.get_current_ac_kwh(),
                'pv_forecast_ac_kwh': self.pv_m.get_forecast_ac_kwh(),
                'pv_ac_kwh': self.pv_m.get_current_ac_kwh(),
                'pv_forecast_ac_kwh': self.pv_m.get_forecast_ac_kwh(),
                'states': {
                    'agent_ls': self.ls_state,
                    'agent_dc': self.dc_state,
                    'agent_bat': self.bat_state
                }
            }
        }
        
        # available_actions = None
        
        return states
    
    def step(self, action_dict):
        """
        Step the environment.

        Args:
            action_dict: Dictionary of actions of each agent defined in self.agents.
  
        Returns:
            obs (dict): Dictionary of observations/states.
            rews (dict): Dictionary of rewards.
            terminated (dict): Dictionary of terminated flags.
            truncated (dict): Dictionary of truncated flags.
            infos (dict): Dictionary of infos.
        """
        obs, rew, terminateds, truncateds, info = {}, {}, {}, {}, {}
        terminateds["__all__"] = False
        truncateds["__all__"] = False
        
        # The actions below consume this state and the resulting meter energy
        # belongs to this clock interval. Capture it before Time_Manager moves
        # to the next state so prices are not shifted one interval.
        billed_day, billed_hour = self.t_m.day, self.current_hour

        # Perform actions for each agent and update their respective environments
        if self.battery_config['observation_timing'] == 'current':
            pending = self._pending_ls_dc_actions
            if pending is None:
                raise RuntimeError("battery.observation_timing 'current' requires begin_step before step")
            for agent, action in pending.items():
                if agent not in action_dict or \
                        not np.array_equal(np.asarray(action_dict[agent]), np.asarray(action)):
                    raise ValueError(f'step action for {agent} differs from begin_step')
            self._pending_ls_dc_actions = None
            self._perform_battery_action(action_dict)
        else:
            self._perform_actions(action_dict)
        self._previous_facility_load_kw = self.dc_info['dc_total_power_kW']

        # Step the managers (time, workload, weather, CI) (t+1)
        day, hour, t_i, terminal = self.t_m.step()
        workload = self.workload_m.step()
        temp, norm_temp, wet_bulb, norm_wet_bulb = self.weather_m.step()
        pv_ac_kwh, pv_forecast_kwh = self.pv_m.step(future_steps=self.n_vars_ci)
        ci_i, ci_i_future, ci_i_denorm = self.ci_m.step()
        # Price manager bills the energy that was consumed during the action
        # interval against the PRE-advance clock. The managers below now
        # describe the next decision state; using their day/hour here would
        # shift TOU/time-series prices one interval and misclassify a reading
        # at midnight or a winter boundary.
        step_charges = self.price_m.step(
            metered_energy_kwh=self.bat_info['bat_total_energy_with_battery_KWh'],
            day_of_year=billed_day,
            hour=billed_hour,
        )
        counterfactual_charges = None
        if self._counterfactual_price_m is not None:
            # The same facility load and PV with the battery idle; like the
            # real meter, PV surplus is curtailed, never exported.
            counterfactual_charges = self._counterfactual_price_m.step(
                metered_energy_kwh=max(
                    0.0,
                    self.bat_info['bat_total_energy_without_battery_KWh']
                    - self.bat_info['pv_ac_kwh'],
                ),
                day_of_year=billed_day,
                hour=billed_hour,
            )
        # Agents act next on the advanced clock; observe its price there
        # without touching the charges above.
        self.price_m.observe_decision_clock(day_of_year=day, hour=hour)

        self.current_hour = hour
        self._decision_month_fraction = self._month_fraction_of(day, hour)
        self._decision_week_phase = self._week_phase_of(day, hour)

        # Update environment states with new values from managers
        self._update_environments(workload, temp, wet_bulb, ci_i_denorm, ci_i_future, day, hour)

        # Create observations for the next step based on updated environment states
        next_workload = self.workload_m.get_next_workload()
        next_out_temperature = self.weather_m.get_next_temperature()

        queue_status = self.ls_info['ls_norm_tasks_in_queue']
        ci_i_past = self.ci_m.get_n_past_ci(n=16)
        oldest_task_age = self.ls_info['ls_oldest_task_age']
        average_task_age = self.ls_info['ls_average_task_age']
        ls_task_age_histogram = self.ls_info['ls_task_age_histogram']
        
        next_n_out_temperature = self.weather_m.get_n_next_temperature(n=16)

        
        pv_features = self._pv_feature_block()
        price_features = self._price_feature_block()
        self.ls_state = self._create_ls_state(t_i, workload, queue_status, ci_i, ci_i_future, ci_i_past, next_workload, norm_temp, next_out_temperature, next_n_out_temperature, oldest_task_age, average_task_age, ls_task_age_histogram, pv_features, price_features)
        self.dc_state = self._create_dc_state(t_i, workload, next_workload,  ci_i, ci_i_future, ci_i_past, norm_temp, next_out_temperature, pv_features, price_features)

        battery_soc = self.bat_env.get_battery_soc()
        self.bat_state = self._create_bat_state(t_i, workload, battery_soc, ci_i, ci_i_future, ci_i_past, norm_temp, pv_features, price_features, self._previous_facility_load_kw)

        # Populate observation dictionary based on updated states
        obs = self._populate_observation_dict()

        # A truncation can end before the model reaches its calendar boundary;
        # settle any pending billing-period charge before forming reward/info.
        settlement = self.price_m.settle_pending_period() if terminal else PricingCharges(0.0, 0.0, 0.0)
        counterfactual_settlement = (
            self._counterfactual_price_m.settle_pending_period()
            if terminal and self._counterfactual_price_m is not None
            else PricingCharges(0.0, 0.0, 0.0)
        )

        # Calculate rewards for all agents based on the updated state
        terminal_soc_settlement = self._terminal_soc_settlement(terminal)
        reward_params = self._calculate_reward_params(
            workload, temp, ci_i, ci_i_future, day, hour, terminal,
            step_charges, settlement, terminal_soc_settlement,
            billed_day=billed_day, billed_hour=billed_hour,
            counterfactual_charges=counterfactual_charges,
            counterfactual_settlement=counterfactual_settlement,
        )
        self.ls_reward, self.dc_reward, self.bat_reward = self.calculate_reward(reward_params)

        # Update rewards, terminations, and truncations for each agent
        self._update_reward_and_termination(rew, terminateds, truncateds)

        # Populate info dictionary with additional information
        info = self._populate_info_dict(reward_params)

        # Update the self.infos dictionary, similar to how it's done in the reset method
        self.infos = {
            'agent_ls': self.ls_info,
            'agent_dc': self.dc_info,
            'agent_bat': self.bat_info,
            '__common__': {
                'time': t_i,
                'workload': workload,
                'weather': temp,
                'ci': ci_i,
                'ci_future': ci_i_future,
                'states': {
                    'agent_ls': self.ls_state,
                    'agent_dc': self.dc_state,
                    'agent_bat': self.bat_state
                }
            }
        }


        # Handle termination if the episode ends
        if terminal:
            self._handle_terminal(terminateds, truncateds)

        return obs, rew, terminateds, truncateds, info


    def begin_step(self, action_dict):
        """Run this interval's workload and cooling; return the battery decision observation.

        Only for battery.observation_timing 'current'. The returned array equals
        the battery observation from the last reset/step except that the
        gross-load slot holds this interval's facility load, metered after
        workload and cooling act and before battery dispatch. The clock,
        prices, billing peak and battery are not advanced; step() must follow
        with the same workload and cooling actions plus the battery action.
        """
        if self.battery_config['observation_timing'] != 'current':
            raise RuntimeError("begin_step requires battery.observation_timing 'current'")
        if self._pending_ls_dc_actions is not None:
            raise RuntimeError('begin_step already called for this interval; call step next')
        expected = [agent for agent in self.agents if agent != 'agent_bat']
        if set(action_dict) != set(expected):
            raise ValueError(f'begin_step expects actions for exactly {expected}')
        bat_obs = np.array(self.bat_state, dtype=np.float32, copy=True)
        pending = {agent: copy.deepcopy(action_dict[agent]) for agent in expected}
        self._perform_ls_dc_actions(pending)
        self._pending_ls_dc_actions = pending
        bat_obs[self.BAT_IDX['previous_facility_load_ratio']] = np.float32(
            self._facility_load_ratio(self.dc_info['dc_total_power_kW']))
        return bat_obs

    def _perform_actions(self, action_dict):
        """Execute actions for each agent and update their respective environments."""
        self._perform_ls_dc_actions(action_dict)
        self._perform_battery_action(action_dict)

    def _perform_ls_dc_actions(self, action_dict):
        """Run the workload-shifting and cooling sub-environments for this interval."""
        # The cooling action is resolved first and exactly once: the workload
        # peak_limit actuator needs it for its dry run of the facility power.
        if "agent_dc" in self.agents:
            dc_action = action_dict["agent_dc"]
        else:
            dc_action = self.base_agents["agent_dc"].act()
            print(f'Warning, using base agent for agent_dc: {dc_action}')

        # Load shifting agent
        if "agent_ls" in self.agents:
            action = action_dict["agent_ls"]
        else:
            action = self.base_agents["agent_ls"].do_nothing_action()

        # call step method of the load shifting environment with the action and the workload for the rest of the day
        if self._job_mode:
            workload_rest_day = 0
        else:
            workload_rest_day = self.workload_m.get_n_next_workloads(n=int((24 - self.current_hour) / 0.25))
        peak_context = self._workload_peak_context(dc_action)
        if peak_context is None:
            self.ls_state, _, self.ls_terminated, self.ls_truncated, self.ls_info = self.ls_env.step(action, workload_rest_day)
        else:
            if self.workload_config['rule'] == 'peak_cap':
                action = self.ls_env.peak_cap_action(peak_context)
            self.ls_state, _, self.ls_terminated, self.ls_truncated, self.ls_info = self.ls_env.step(
                action, workload_rest_day, peak_context=peak_context)

        # Data center agent
        if self._job_mode:
            it_w = self.ls_env.delivered_it_w
            self.dc_env.set_job_it_power(it_w, self._job_u_air(it_w))
        else:
            self.dc_env.set_shifted_wklds(self.ls_info['ls_shifted_workload'])
        self.dc_state, _, self.dc_terminated, self.dc_truncated, self.dc_info = self.dc_env.step(dc_action)

    def _workload_peak_context(self, dc_action):
        """What the workload peak_limit actuator needs this interval, or None when legacy.

        The import cap is the billing running peak before this interval, held up
        to the declared floor. Deferral is blocked in the last 97 intervals of
        the episode so a deferred task can still be served before it ends.
        In job modes power_kw takes IT watts, and deferral is blocked when no
        candidate job could still finish by the episode end.
        """
        if self.workload_config['mode'] != 'peak_limit':
            return None
        theta_kw = self.price_m.state.running_peak_kw
        floor_kw = self.workload_config['peak_floor_kw']
        if floor_kw is not None:
            theta_kw = max(theta_kw, float(floor_kw))
        if self._job_mode:
            peeked = {}

            def power_kw(it_w):
                # A peek restores the plant, so within this context it depends only on the IT watts: each value
                # (by its exact bits, so 0.0 and -0.0 stay apart) is peeked once.
                key = float(it_w).hex()
                if key not in peeked:
                    peeked[key] = self.dc_env.peek_job_power_kw(dc_action, it_w, self._job_u_air(it_w))
                return peeked[key]

            defer_blocked = self.ls_env.holds_blocked()
        else:
            remaining = self.t_m.total_timesteps - self.t_m.current_timestep
            power_kw = lambda utilization: self.dc_env.peek_total_power_kw(dc_action, utilization)
            defer_blocked = remaining <= 97
        return {
            'power_kw': power_kw,
            'pv_kw': self.pv_m.get_current_ac_kwh() / self.bat_env.STEP_HOURS,
            'theta_kw': theta_kw,
            'defer_blocked': defer_blocked,
        }

    def _make_job_manager(self, raw_jobs):
        """The job workload manager for the jobs block. Its power model is refused unless the fleet design IT power
        is within 2% of the IT design power the facility sizing chose."""
        jobs = validate_jobs_block(raw_jobs)
        power = build_power_model(load_power_table(_REPO_ROOT / jobs.power_table), jobs.pools,
                                  it_mw=self.dc_env.sizing_metadata['it_mw'])
        return JobWorkloadManager(jobs, power, source=self.workload_source)

    def _job_u_air(self, it_w):
        """The rack-fan utilization for ``it_w`` IT watts: the fleet design fraction, clipped at 1."""
        return min(1.0, it_w / self.workload_m.power.design_w)

    def _perform_battery_action(self, action_dict):
        """Dispatch the battery against the gross load metered for this interval."""
        # Battery agent
        if "agent_bat" in self.agents:
            action = action_dict["agent_bat"]
        else:
            action = self.base_agents["agent_bat"].do_nothing_action()
            print(f'Warning, using base agent for agent_bat: {action}')
            
        self.bat_env.set_dcload(self.dc_info['dc_total_power_kW'] / 1e3)
        self.bat_env.set_pv_ac_energy_kwh(self.pv_m.get_current_ac_kwh())
        if self.battery_config['peak_charge_headroom']:
            if self.battery_config['peak_charge_headroom_basis'] == 'tariff':
                charge_limit_kw = self.price_m.get_charge_import_limit_kw()
            else:
                charge_limit_kw = self.price_m.state.running_peak_kw
            self.bat_env.set_grid_import_peak_kw(charge_limit_kw)
        if self.battery_config['discharge_mode'] == 'peak_limit':
            discharge_target_kw = self.price_m.state.running_peak_kw
            floor_kw = self.battery_config['discharge_peak_floor_kw']
            if floor_kw is not None:
                discharge_target_kw = max(discharge_target_kw, float(floor_kw))
            self.bat_env.set_discharge_peak_target_kw(discharge_target_kw)
        self.bat_state, _, self.bat_terminated, self.bat_truncated, self.bat_info = self.bat_env.step(action)


    def _update_environments(self, workload, temp, wet_bulb, ci_i_denorm, ci_i_future, current_day, current_hour):
        """Update the environment states based on the manager's outputs."""
        self.ls_env.update_workload(workload)
        self.ls_env.update_current_date(current_day, current_hour)
        self.dc_env.set_ambient_temp(temp, wet_bulb)
        self.bat_env.update_ci(ci_i_denorm, ci_i_future[0])


    def _populate_observation_dict(self):
        """Generate the observation dictionary for all agents."""
        obs = {}
        if "agent_ls" in self.agents:
            obs['agent_ls'] = self.ls_state
        if "agent_dc" in self.agents:
            obs['agent_dc'] = self.dc_state
        if "agent_bat" in self.agents:
            obs['agent_bat'] = self.bat_state
        return obs


    def _terminal_soc_settlement(self, terminal):
        if self.reward_config["mode"] not in {"team_tariff_targeted_safeguards", "battery_tariff_delta",
                                              "workload_lockstep", "cooling_lockstep",
                                              "trio_lockstep"}:
            return {
                "bat_terminal_soc_penalty_component": 0.0,
                "bat_terminal_soc_start": self._episode_start_soc,
                "bat_terminal_soc_end": self.bat_env.get_battery_soc(),
                "bat_terminal_soc_restore_grid_kwh": 0.0,
                "bat_terminal_soc_reference_price_c_per_kwh": 0.0,
            }
        if not terminal or self._terminal_soc_settled:
            return {
                "bat_terminal_soc_penalty_component": 0.0,
                "bat_terminal_soc_start": self._episode_start_soc,
                "bat_terminal_soc_end": self.bat_env.get_battery_soc(),
                "bat_terminal_soc_restore_grid_kwh": 0.0,
                "bat_terminal_soc_reference_price_c_per_kwh": 0.0,
            }
        self._terminal_soc_settled = True
        terminal_soc = self.bat_env.get_battery_soc()
        soc_deficit = max(0.0, self._episode_start_soc - terminal_soc)
        restore_grid_kwh = (
            soc_deficit * self.bat_env.max_bat_cap * 1000.0
            / self.bat_env.battery.eff_c
        )
        terminal_price = self.price_m.get_current_price_denorm()
        penalty = self.reward_config["scale"] * restore_grid_kwh * terminal_price
        return {
            "bat_terminal_soc_penalty_component": penalty,
            "bat_terminal_soc_start": self._episode_start_soc,
            "bat_terminal_soc_end": terminal_soc,
            "bat_terminal_soc_restore_grid_kwh": restore_grid_kwh,
            "bat_terminal_soc_reference_price_c_per_kwh": terminal_price,
        }

    def _calculate_reward_params(
        self, workload, temp, ci_i, ci_i_future, day, hour, terminal,
        step_charges=None, settlement=PricingCharges(0.0, 0.0, 0.0),
        terminal_soc_settlement=None, billed_day=None, billed_hour=None,
        counterfactual_charges=None,
        counterfactual_settlement=PricingCharges(0.0, 0.0, 0.0),
    ):
        """Create the parameters needed to calculate rewards."""
        if step_charges is None:
            step_charges = PricingCharges(
                self.price_m.get_energy_cost_this_step_c(),
                self.price_m.get_demand_charge_increment_c(),
                self.price_m.get_additional_charge_increment_c(),
            )
        energy_cost = step_charges.energy_cost_c + settlement.energy_cost_c
        demand_cost = step_charges.demand_cost_increment_c + settlement.demand_cost_increment_c
        additional_cost = step_charges.additional_cost_increment_c + settlement.additional_cost_increment_c
        total_cost = energy_cost + demand_cost + additional_cost
        if terminal_soc_settlement is None:
            terminal_soc_settlement = self._terminal_soc_settlement(False)
        counterfactual = {}
        if counterfactual_charges is not None:
            # Summed exactly as the actual bill above, so an idle battery's
            # two bills agree bit for bit.
            counterfactual_energy = (
                counterfactual_charges.energy_cost_c
                + counterfactual_settlement.energy_cost_c
            )
            counterfactual_demand = (
                counterfactual_charges.demand_cost_increment_c
                + counterfactual_settlement.demand_cost_increment_c
            )
            counterfactual_additional = (
                counterfactual_charges.additional_cost_increment_c
                + counterfactual_settlement.additional_cost_increment_c
            )
            counterfactual["counterfactual_cost_this_step_c"] = (
                counterfactual_energy + counterfactual_demand + counterfactual_additional
            )
        return {
            **self.bat_info, **self.ls_info, **self.dc_info, **terminal_soc_settlement,
            **counterfactual,
            "outside_temp": temp, "day": day, "hour": hour,
            "norm_CI": ci_i_future[0], "forecast_CI": ci_i_future,
            "isterminal": terminal,
            "norm_price": self.price_m.get_current_price(),
            "price_denorm_c_per_kwh": self.price_m.get_current_price_denorm(),
            "energy_cost_this_step_c": energy_cost,
            "demand_charge_increment_c": demand_cost,
            "additional_charge_increment_c": additional_cost,
            "total_price_cost_this_step_c": total_cost,
            "billed_day": billed_day if billed_day is not None else day,
            "billed_hour": billed_hour if billed_hour is not None else hour,
            "next_state_day": day,
            "next_state_hour": hour,
            "billing_running_peak_kw": self.price_m.state.running_peak_kw,
            "billing_period_energy_kwh": self.price_m.state.billing_period_energy_kwh,
            "billing_progress_fraction": self.price_m.get_billing_progress_fraction(),
            "selected_tariff": getattr(self.price_m.model, "tariff", None),
        }


    def _update_reward_and_termination(self, rew, terminateds, truncateds):
        """Update the rewards, termination, and truncation flags for all agents."""
        if "agent_ls" in self.agents:
            rew["agent_ls"] = self.ls_reward
            terminateds["agent_ls"] = self.ls_terminated
            truncateds["agent_ls"] = self.ls_truncated
        if "agent_dc" in self.agents:
            rew["agent_dc"] = self.dc_reward
            terminateds["agent_dc"] = self.dc_terminated
            truncateds["agent_dc"] = self.dc_truncated
        if "agent_bat" in self.agents:
            rew["agent_bat"] = self.bat_reward
            terminateds["agent_bat"] = self.bat_terminated
            truncateds["agent_bat"] = self.bat_truncated


    def _populate_info_dict(self, reward_params):
        """Generate the info dictionary for all agents and common info."""
        info = {
            "agent_ls": {**self.dc_info, **self.ls_info, **self.bat_info, **reward_params},
            "agent_dc": {**self.dc_info, **self.ls_info, **self.bat_info, **reward_params},
            "agent_bat": {**self.dc_info, **self.ls_info, **self.bat_info, **reward_params},
            "__common__": reward_params
        }
        return info


    def _handle_terminal(self, terminateds, truncateds):
        """Handle the terminal state of the environment."""
        terminateds["__all__"] = False
        truncateds["__all__"] = True
        for agent in self.agents:
            truncateds[agent] = True
    
    
    def calculate_reward(self, params):
        """
        Calculate the individual reward for each agent.

        Args:
            params (dict): Dictionary of parameters to calculate the reward.

        Returns:
            ls_reward (float): Individual reward for the load shifting agent.
            dc_reward (float): Individual reward for the data center agent.
            bat_reward (float): Individual reward for the battery agent.
        """

        if self.reward_config["mode"] == "team_tariff_targeted_safeguards":
            rewards, components = reward_creator.team_tariff_targeted_safeguards(
                params, self.reward_config
            )
            params.update(components)
            params.update({
                "agent_ls_reward": rewards["agent_ls"],
                "agent_dc_reward": rewards["agent_dc"],
                "agent_bat_reward": rewards["agent_bat"],
            })
            return (
                rewards["agent_ls"],
                rewards["agent_dc"],
                rewards["agent_bat"],
            )

        if self.reward_config["mode"] in {"workload_lockstep", "cooling_lockstep", "trio_lockstep"}:
            # Read after this step's billing and any terminal settlement, so
            # the pending charge is zero once the open day has settled.
            pending = self.price_m.get_pending_additional_c()
            params["pending_additional_c"] = pending
            params["previous_pending_additional_c"] = self._previous_pending_additional_c
            reward_fn = {
                "workload_lockstep": reward_creator.workload_lockstep,
                "cooling_lockstep": reward_creator.cooling_lockstep,
                "trio_lockstep": reward_creator.trio_lockstep,
            }[self.reward_config["mode"]]
            rewards, components = reward_fn(params, self.reward_config)
            self._previous_pending_additional_c = pending
            params.update(components)
            params.update({
                "agent_ls_reward": rewards["agent_ls"],
                "agent_dc_reward": rewards["agent_dc"],
                "agent_bat_reward": rewards["agent_bat"],
            })
            return (
                rewards["agent_ls"],
                rewards["agent_dc"],
                rewards["agent_bat"],
            )

        if self.reward_config["mode"] == "battery_tariff_delta":
            rewards, components = reward_creator.battery_tariff_delta(
                params, self.reward_config
            )
            params.update(components)
            params.update({
                "agent_ls_reward": rewards["agent_ls"],
                "agent_dc_reward": rewards["agent_dc"],
                "agent_bat_reward": rewards["agent_bat"],
            })
            return (
                rewards["agent_ls"],
                rewards["agent_dc"],
                rewards["agent_bat"],
            )

        history = self._legacy_energy_history
        if any(method is default for method, default in (
            (self.ls_reward_method, reward_creator.default_ls_reward),
            (self.dc_reward_method, reward_creator.default_dc_reward),
            (self.bat_reward_method, reward_creator.default_bat_reward),
        )):
            reward_creator.update_energy_history(
                params['bat_total_energy_with_battery_KWh'], history
            )
        if self.ls_reward_method is reward_creator.default_ls_reward:
            ls_reward = self.ls_reward_method(params, history)
        else:
            ls_reward = self.ls_reward_method(params)
        if self.dc_reward_method is reward_creator.default_dc_reward:
            dc_reward = self.dc_reward_method(params, history)
        else:
            dc_reward = self.dc_reward_method(params)
        if self.bat_reward_method is reward_creator.default_bat_reward:
            bat_reward = self.bat_reward_method(params, history)
        else:
            bat_reward = self.bat_reward_method(params)
        return ls_reward, dc_reward, bat_reward
        
    def close(self):
        """
        Close the environment.
        """
        self.env.close()  # pylint: disable=no-member
        
    def get_avail_actions(self):
        """
        Get the available actions for the agents.

        Returns:
            list: List of available actions for each agent.
        """
        if self.discrete:  # pylint: disable=no-member
            avail_actions = []
            for agent_id in range(self.n_agents):  # pylint: disable=no-member
                avail_agent = self.get_avail_agent_actions(agent_id)
                avail_actions.append(avail_agent)
            return avail_actions
        else:
            return None

    def get_avail_agent_actions(self, agent_id):
        """
        Get the available actions for a specific agent.

        Args:
            agent_id (int): Agent ID.

        Returns:
            list: List of available actions for the agent.
        """
        return [1] * self.action_space[agent_id].n
    
    def state(self):
        """
        Get the state of the environment.

        Returns:
            np.ndarray: State of the environment.
        """
        states = tuple(
            self.scenario.observation(  # pylint: disable=no-member
                self.world.agents[self._index_map[agent]], self.world  # pylint: disable=no-member
            ).astype(np.float32)
            for agent in self.possible_agents  # pylint: disable=no-member
        )
        return np.concatenate(states, axis=None)
    
    # def get_soc_color(self, value):
    #     """
    #     Compute the color for the battery SoC bar, interpolating from red to green.
        
    #     Args:
    #         value (float): Battery SoC percentage (0 to 100).
        
    #     Returns:
    #         tuple: RGB color tuple.
    #     """
    #     # Normalize the value to [0, 1]
    #     normalized_value = value / 100.0
    #     red = 1 - normalized_value    # Red decreases as SoC increases
    #     green = normalized_value      # Green increases as SoC increases
    #     blue = 0                      # Blue remains constant
    #     return (red, green, blue)

    # def draw_bar(self, ax, label, value, position, max_value=100, color=None):
    #     bar_width = 1.5  # Matplotlib uses relative widths for bars
    #     filled_width = (value / max_value)
        
    #     # Draw the empty bar to indicate the complete range
    #     ax.barh(position, 1, height=bar_width, color='lightgray', edgecolor='black', align='center')
        
    #     # Use the provided color or the default bar color
    #     if color is None:
    #         color = self.BAR_COLOR  # Default color
        
    #     # Draw the filled portion of the bar to indicate the value
    #     ax.barh(position, filled_width, height=bar_width, color=color, edgecolor='black', align='center')
    #     ax.set_xlim(0, 1)
    #     ax.set_ylim(-0.5, 1.5)
    #     ax.axis('off')  # Hide axes
        
    #     # Add label and value
    #     ax.text(-0.1, position, f"{label}:", fontsize=14, va='center', ha='right', color=self.FONT_COLOR, weight='bold')
    #     ax.text(1.1, position, f"{value:.1f}%", fontsize=14, va='center', ha='left', color=self.FONT_COLOR, weight='bold')


    def render(self, mode='human'):
        """
        Render the environment using Matplotlib, incorporating logos.
        """
        pass

        # # Prepare data for plotting
        # agent_ls_info = self.infos.get('agent_ls', {})
        # agent_bat_info = self.infos.get('agent_bat', {})
        # agent_dc_info = self.infos.get('agent_dc', {})
        # common_info = self.infos.get('__common__', {})

        # # Extract necessary data
        # original_workload = agent_ls_info.get('ls_original_workload', 0) * 100  # Convert to percentage
        # shifted_workload = agent_ls_info.get('ls_shifted_workload', 0) * 100
        # temp = common_info.get('weather', 0)
        # bat_soc = agent_bat_info.get('bat_SOC', 0) * 100  # Convert to percentage
        # cooling_setpoint = agent_dc_info.get('dc_crac_setpoint', 0)
        # energy_consumption = agent_bat_info.get('dc_total_power_kW', 0)
        # carbon_footprint = agent_bat_info.get('bat_CO2_footprint', 0)
        # water_usage = agent_bat_info.get('dc_water_usage', 0)
        # carbon_intensity = agent_bat_info.get('bat_avg_CI', 320)  # Example default value
        
        # day = agent_ls_info.get('day', 0)
        # hour = agent_ls_info.get('hour', 0)

        # # Create a figure and axes
        # fig = plt.figure(figsize=(16, 9))
        # ax = fig.add_axes([0, 0, 1, 1])
        # ax.axis('off')

        # # Display the background image
        # ax.imshow(self.background_image, extent=[0, 1, 0, 1], aspect='auto')

        # # Draw workload bars with improved positioning
        # ax_workload = fig.add_axes([0.40, 0.85, 0.2, 0.05])
        # self.draw_bar(ax_workload, 'Original Workload', original_workload, 0)
        # ax_computed_workload = fig.add_axes([0.40, 0.80, 0.2, 0.05])
        # self.draw_bar(ax_computed_workload, 'Computed Workload', shifted_workload, 0)
        
        # # Draw a bar for the battery SoC
        # ax_battery = fig.add_axes([0.40, 0.17, 0.2, 0.05])

        # # Compute the color based on the battery SoC
        # color = self.get_soc_color(bat_soc)

        # # Draw the bar with the computed color
        # self.draw_bar(ax_battery, 'Battery SoC', bat_soc, 0, color=color)


        # # Overlay the dynamic text at appropriate positions
        # # Adjust the positions (x, y) based on your background layout
        
        # ax.text(0.675, 0.641, f'External Temp (°C)', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        # ax.text(0.66, 0.55, f'{temp:.1f}', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)

        # ax.text(0.59, 0.415,  f'Cooling Setpoint (°C)', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        # ax.text(0.582, 0.346, f'{cooling_setpoint:.1f}', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        
        # ax.text(0.280, 0.637, f'Energy Grid Carbon Intensity', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        # ax.text(0.295, 0.500, f'{carbon_intensity/1000:.1f} gCO2/Wh', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)

        # # ax.text(0.35, 0.327, f'Battery SoC', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        # # ax.text(0.35, 0.265, f'{bat_soc:.1f} (%)', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        
        # # Prin the day and hour at the top right corner
        # ax.text(0.95, 0.95, f'Day: {day}', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        # ax.text(0.95, 0.90, f'Hour: {hour}', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)

        # # Display final metrics at the bottom
        # metrics_text = (
        #     f'Energy Consumption: {energy_consumption:.2f} MWh\n'
        #     f'Carbon Footprint: {carbon_footprint:.2f} KgCO2\n'
        #     f'Water Usage: {water_usage:.2f} L'
        # )
        
        # ax.text(0.176, 0.085, f'Energy Consumption:', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        # ax.text(0.176, 0.055, f'{energy_consumption/1000:.2f} MWh', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        
        # ax.text(0.5, 0.085, f'Carbon Footprint:', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        # ax.text(0.5, 0.055, f'{carbon_footprint/1000:.2f} KgCO2', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        
        # ax.text(0.824, 0.085, f'Water Usage:', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)
        # ax.text(0.824, 0.055, f'{water_usage:.2f} L', fontsize=14, ha='center', va='center', weight='bold', color=self.FONT_COLOR)        

        
        # # Add a small plot for carbon intensity history
        # N = len(self.carbon_intensity_history)  # Total number of timesteps
        # timestep_duration_minutes  = 15  # Duration of each timestep in minutes
        # timestep_duration_hours = timestep_duration_minutes / 60  # Convert to hours

        # # max_minutes_ago = (N - 1) * timestep_duration  # Total time span in minutes
        
        # # Generate 5 equally spaced indices
        # indices = np.linspace(0, N - 1, num=5).astype(int)

        # # Ensure indices are within valid range
        # indices = np.clip(indices, 0, N - 1)
        
        # # Time steps in minutes ago (from oldest to most recent)
        # time_steps_minutes_ago = [(N - i - 1) * timestep_duration_hours  for i in range(N)]  # e.g., [60, 45, 30, 15, 0]

        # # Select time steps for x-ticks
        # xticks_to_show = [time_steps_minutes_ago[i] for i in indices]

        # xlabels = [str(int(t)) if t != 0 else 'Now' for t in xticks_to_show]

        # # Create the plot
        # ax_history = fig.add_axes([0.1, 0.20, 0.15, 0.125])  # Adjust position and size
        # ax_history.plot(time_steps_minutes_ago, np.array(self.carbon_intensity_history)/1000, color='tab:blue')

        # # Select x-ticks every 4 timesteps
        # ax_history.set_xticks(xticks_to_show)
        # ax_history.set_xticklabels(xlabels, fontsize=8)

        # # Invert x-axis so 'Now' is at the right
        # ax_history.invert_xaxis()

        # # Set labels and title
        # ax_history.set_title('Carbon Intensity History', fontsize=10)
        # ax_history.set_xlabel('Hours Ago', fontsize=8)
        # ax_history.set_ylabel('CI (gCO₂/Wh)', fontsize=8)
        # ax_history.tick_params(axis='both', which='major', labelsize=8)
        # ax_history.grid(True)
        # ax_history.set_facecolor((0.95, 0.95, 0.95, 0.5))  # Semi-transparent background
        
        # # Add a small plot for the external weather history
        # # Create the plot
        # ax_weather = fig.add_axes([0.75, 0.4, 0.15, 0.125])
        # ax_weather.plot(time_steps_minutes_ago, self.external_temperature_history, color='tab:red')
        
        # # Select x-ticks every 4 timesteps
        # ax_weather.set_xticks(xticks_to_show)
        # ax_weather.set_xticklabels(xlabels, fontsize=8)

        # # Invert x-axis so 'Now' is at the right
        # ax_weather.invert_xaxis()
        
        # # Set labels and title
        # ax_weather.set_title('External Temp History', fontsize=10)
        # ax_weather.set_xlabel('Hours Ago', fontsize=8)
        # ax_weather.set_ylabel('Temp (°C)', fontsize=8)
        # ax_weather.tick_params(axis='both', which='major', labelsize=8)
        # ax_weather.grid(True)
        # ax_weather.set_facecolor((0.95, 0.95, 0.95, 0.5))
            
        # # Save the figure to a file
        # if not hasattr(self, 'render_step'):
        #     self.render_step = 0
        # else:
        #     self.render_step += 1

        # filename = f'evaluation_render/render_{self.render_step:04d}.png'
        # plt.savefig(filename, dpi=100, bbox_inches='tight', pad_inches=0)
        # plt.close(fig)

