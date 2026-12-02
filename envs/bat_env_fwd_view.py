import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import envs.battery_model as batt


class BatteryEnvFwd(gym.Env):
    """Battery controller environment with explicit bus/cell energy flows."""

    STEP_HOURS = 0.25

    def __init__(self, env_config) -> None:
        super().__init__()
        n_fwd_steps = env_config['n_fwd_steps']
        max_bat_cap = env_config['max_bat_cap']
        self.round_trip_efficiency = _validate_rte(env_config['round_trip_efficiency'])
        self.degradation_cost_c_per_kwh = _validate_degradation_cost(
            env_config['degradation_cost_c_per_kwh']
        )
        self.initial_soc = _validate_initial_soc(env_config.get('initial_soc', 0.0))
        self.discharge_mode = _validate_discharge_mode(
            env_config.get('discharge_mode', 'fixed_rate')
        )
        # 30 values; 32 with the weekly-phase pair after month_fraction.
        n_obs = 32 if env_config.get('observe_week_phase', False) else 30
        observation_high = np.ones(n_obs, dtype=np.float32)
        observation_high[15:17] = 10.0
        self.observation_space = spaces.Box(low=np.float32(-1.0 * np.ones(n_obs)),
                                            high=observation_high)
        self.max_dc_pw_MW = env_config['max_dc_pw_MW']
        self.action_space = spaces.Discrete(3)
        self._action_to_direction = {0: 'charge', 1: 'discharge', 2: 'idle'}
        self.observation_max = np.array([self.max_dc_pw_MW, max_bat_cap])
        self.observation_min = np.array([0.0, 0.0])
        self.delta = self.observation_max - self.observation_min
        self.battery = batt.Battery2(
            capacity=max_bat_cap,
            current_load=0.0,
            round_trip_efficiency=self.round_trip_efficiency,
            rated_power_mw=env_config.get('rated_power_mw'),
            c_lim=env_config.get('c_lim'),
            d_lim=env_config.get('d_lim'),
        )
        self.n_fwd_steps = n_fwd_steps
        self.charging_rate = env_config['charging_rate']
        self.spot_CI = None
        self.ma_CI = None
        self.dataset_end = True
        self.dcload = 0.0
        self.temp_state = None
        self.max_bat_cap = max_bat_cap
        self.total_energy_with_battery = 0.0
        self.ci = 0.0
        self.ci_n = []
        self.dcload_max = env_config['dcload_max']
        self.dcload_min = env_config['dcload_min']
        self.grid_import_peak_kw = None
        self.discharge_peak_target_kw = None
        self._reset_episode_metrics()

    def _reset_episode_metrics(self):
        self.last_flow = batt.BatteryFlow()
        self.last_requested_power_mw = 0.0
        self.total_energy_with_battery = 0.0
        self.CO2_total = 0.0
        self.pv_ac_kwh = 0.0
        self.pv_self_consumed_kwh = 0.0
        self.pv_curtailed_kwh = 0.0
        self.cumulative_cell_throughput_kwh = 0.0
        self.cumulative_degradation_cost_c = 0.0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.battery.reset(initial_soc=self.initial_soc)
        self._reset_episode_metrics()
        self.dcload = self.dcload_min
        self.grid_import_peak_kw = None
        self.discharge_peak_target_kw = None
        self.raw_obs = self._hist_data_collector()
        self.temp_state = self._process_obs(self.raw_obs)
        return self.temp_state, self._info(action_id=-1, action_name='idle')

    def step(self, action_id):
        action_name = self._action_to_direction[action_id]
        self.last_flow = self._simulate_battery_operation(self.battery, action_name)
        self.CO2_total = self._update_grid_meter_and_co2(self.last_flow)
        self._record_degradation(self.last_flow)
        self.raw_obs = self._hist_data_collector()
        self.temp_state = self._process_obs(self.raw_obs)
        return self.temp_state, 0.0, False, False, self._info(action_id, action_name)

    def _info(self, action_id, action_name):
        base_kwh = self.dcload * 1000.0 * self.STEP_HOURS
        flow = self.last_flow
        return {
            'bat_action': action_id,
            'bat_requested_action': action_name,
            'bat_requested_power_mw': self.last_requested_power_mw,
            'bat_delivered_bus_power_mw': (
                (flow.charge_bus_mwh - flow.discharge_bus_mwh) / self.STEP_HOURS
            ),
            'bat_SOC': self.get_battery_soc(),
            'bat_CO2_footprint': self.CO2_total,
            'bat_avg_CI': self.ci,
            'bat_total_energy_without_battery_KWh': base_kwh,
            'bat_total_energy_with_battery_KWh': self.total_energy_with_battery,
            'bat_grid_import_kwh': self.total_energy_with_battery,
            'bat_dc_load_kwh': base_kwh,
            'pv_ac_kwh': self.pv_ac_kwh,
            'pv_self_consumed_kwh': self.pv_self_consumed_kwh,
            'pv_curtailed_kwh': self.pv_curtailed_kwh,
            'bat_charge_bus_KWh': flow.charge_bus_mwh * 1000.0,
            'bat_discharge_bus_KWh': flow.discharge_bus_mwh * 1000.0,
            'bat_charge_cell_KWh': flow.charge_cell_mwh * 1000.0,
            'bat_discharge_cell_KWh': flow.discharge_cell_mwh * 1000.0,
            'bat_cell_throughput_KWh': self._cell_throughput_kwh(flow),
            'bat_cumulative_cell_throughput_KWh': self.cumulative_cell_throughput_kwh,
            'bat_degradation_cost_c': self._degradation_cost_c(flow),
            'bat_cumulative_degradation_cost_c': self.cumulative_degradation_cost_c,
            'bat_round_trip_efficiency': self.round_trip_efficiency,
            'bat_charge_efficiency': self.battery.eff_c,
            'bat_discharge_efficiency': self.battery.eff_d,
            'bat_max_bat_cap': self.max_bat_cap,
            'bat_capacity_mwh': self.max_bat_cap,
            'bat_rated_power_mw': self.battery.rated_power_mw,
            'bat_a_t': action_name,
            'bat_dcload_min': self.dcload_min,
            'bat_dcload_max': self.dcload_max,
        }

    def update_ci(self, ci, ci_n):
        self.ci = ci
        self.ci_n = ci_n

    def _process_obs(self, state):
        return np.float32((state - self.observation_min) / self.delta)

    def set_dcload(self, dc_load):
        self.dcload = dc_load

    def set_grid_import_peak_kw(self, peak_kw):
        if isinstance(peak_kw, bool) or not math.isfinite(float(peak_kw)) or float(peak_kw) < 0.0:
            raise ValueError('peak_kw must be finite and non-negative')
        self.grid_import_peak_kw = float(peak_kw)

    def set_discharge_peak_target_kw(self, target_kw):
        """Grid-import level that peak_limit discharge shaves down to."""
        if isinstance(target_kw, bool) or not math.isfinite(float(target_kw)) or float(target_kw) < 0.0:
            raise ValueError('target_kw must be finite and non-negative')
        self.discharge_peak_target_kw = float(target_kw)

    def set_pv_ac_energy_kwh(self, pv_ac_kwh):
        if isinstance(pv_ac_kwh, bool) or not math.isfinite(float(pv_ac_kwh)) or float(pv_ac_kwh) < 0.0:
            raise ValueError("pv_ac_kwh must be finite and non-negative")
        self.pv_ac_kwh = float(pv_ac_kwh)

    def get_battery_soc(self):
        return self.battery.get_battery_soc()

    def _hist_data_collector(self):
        return np.array([self.dcload, self.battery.current_load])

    def _simulate_battery_operation(self, battery, action_name):
        self.last_requested_power_mw = 0.0
        if action_name == 'charge':
            requested_power = self.charging_rate_modifier(battery)
            if self.grid_import_peak_kw is not None:
                base_kw = self.dcload * 1000.0
                pv_kw = self.pv_ac_kwh / self.STEP_HOURS
                headroom_kw = max(0.0, self.grid_import_peak_kw - base_kw + pv_kw)
                requested_power = min(requested_power, headroom_kw / 1000.0)
            if battery.rated_power_mw is not None:
                requested_power = min(requested_power, battery.rated_power_mw)
            self.last_requested_power_mw = requested_power
            return battery.charge(requested_power, self.STEP_HOURS)
        if action_name == 'discharge':
            requested_power = self.discharging_rate_modifier(battery)
            if self.discharge_mode == 'peak_limit':
                if self.discharge_peak_target_kw is None:
                    raise ValueError('peak_limit discharge requires a target; '
                                     'call set_discharge_peak_target_kw first')
                net_kw = self.dcload * 1000.0 - self.pv_ac_kwh / self.STEP_HOURS
                excess_kw = max(0.0, net_kw - self.discharge_peak_target_kw)
                requested_power = min(requested_power, excess_kw / 1000.0)
            if battery.rated_power_mw is not None:
                requested_power = min(requested_power, battery.rated_power_mw)
            self.last_requested_power_mw = requested_power
            return battery.discharge(requested_power, self.STEP_HOURS, self.dcload)
        return batt.BatteryFlow()

    def _update_grid_meter_and_co2(self, flow):
        base_kwh = self.dcload * 1000.0 * self.STEP_HOURS
        net_bus_kwh = (
            base_kwh + flow.charge_bus_mwh * 1000.0
            - flow.discharge_bus_mwh * 1000.0 - self.pv_ac_kwh
        )
        grid_import_kwh = max(0.0, net_bus_kwh)
        self.pv_curtailed_kwh = max(0.0, -net_bus_kwh)
        self.pv_self_consumed_kwh = self.pv_ac_kwh - self.pv_curtailed_kwh
        self.total_energy_with_battery = grid_import_kwh
        self.energy_added_removed = getattr(self, 'energy_added_removed', [])
        self.energy_added_removed.append(grid_import_kwh - base_kwh)
        return grid_import_kwh * self.ci

    def _cell_throughput_kwh(self, flow):
        return (flow.charge_cell_mwh + flow.discharge_cell_mwh) * 1000.0

    def _degradation_cost_c(self, flow):
        return self._cell_throughput_kwh(flow) * self.degradation_cost_c_per_kwh

    def _record_degradation(self, flow):
        throughput = self._cell_throughput_kwh(flow)
        cost = self._degradation_cost_c(flow)
        self.cumulative_cell_throughput_kwh += throughput
        self.cumulative_degradation_cost_c += cost

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def charging_rate_modifier(self, battery):
        scaled_soc = battery.current_load / battery.capacity
        if battery.rated_power_mw is not None:
            return battery.rated_power_mw * 2 * (1 - self.sigmoid(10 * (scaled_soc - 0.5)))
        return np.round(0.5 * (1 - self.sigmoid(10 * (scaled_soc - 0.5))), 4)

    def discharging_rate_modifier(self, battery):
        scaled_soc = battery.current_load / battery.capacity
        if battery.rated_power_mw is not None:
            return battery.rated_power_mw * max(0.125, 2 * self.sigmoid(10 * (scaled_soc - 0.25)))
        return max(0.5, 4 * self.sigmoid(10 * (scaled_soc - 0.25)))


def _validate_rte(value):
    if isinstance(value, bool) or not math.isfinite(float(value)) or not 0.0 < float(value) <= 1.0:
        raise ValueError('round_trip_efficiency must be finite in (0, 1]')
    return float(value)


def _validate_degradation_cost(value):
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError('degradation_cost_c_per_kwh must be finite and non-negative')
    return float(value)


def _validate_discharge_mode(value):
    if not isinstance(value, str) or value not in ('fixed_rate', 'peak_limit'):
        raise ValueError("discharge_mode must be 'fixed_rate' or 'peak_limit'")
    return value


def _validate_initial_soc(value):
    if isinstance(value, bool) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError('initial_soc must be finite in [0, 1]')
    return float(value)
