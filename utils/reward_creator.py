# File where the rewards are defined
import numpy as np
from collections import deque

def update_energy_history(value: float, history: deque):
    """Append an energy reading to the owning environment's history."""
    history.append(value)


def normalize_energy(value: float, history: deque):
    """
    Normalize the energy value based on the energy history, clipping outliers.

    Args:
        value (float): The energy value to normalize.

    Returns:
        float: The normalized energy value.
    """
    if len(history) < 2:  # Avoid division by zero with too few samples
        return 0.0  # Default normalized value when history is insufficient

    # Convert history to a numpy array for processing
    history_array = np.array(history)

    # Clip outliers (e.g., values beyond 1.5 times the interquartile range)
    q1 = np.percentile(history_array, 25)
    q3 = np.percentile(history_array, 75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    # Apply clipping
    clipped_history = np.clip(history_array, lower_bound, upper_bound)

    # Calculate mean and std from clipped values
    mean = np.mean(clipped_history)
    std = np.std(clipped_history)
    return (value - mean) / (std if std > 0 else 1)  # Prevent division by zero


def default_ls_reward(params: dict, history: deque = None) -> float:
    """
    Calculates a reward value based on normalized load shifting.

    Args:
        params (dict): Dictionary containing parameters:
            norm_load_left (float): Normalized load left.
            out_of_time (bool): Indicator (alarm) whether the agent is in the last hour of the day.
            penalty (float): Penalty value.

    Returns:
        float: Reward value.
    """
    # Energy part of the reward
    total_energy = params['bat_total_energy_with_battery_KWh']
    norm_total_energy = normalize_energy(total_energy, history or ())
    norm_ci = params['norm_CI']
    
    footprint_reward = -1.0 * (norm_ci * norm_total_energy / 0.50)  # Mean and std reward. Negate to maximize reward and minimize energy consumption
    
    # Overdue Tasks Penalty (scaled)
    overdue_penalty_scale = 0.3  # Adjust this scaling factor as needed
    overdue_penalty_bias = 0.3
    # tasks_overdue_penalty = -overdue_penalty_scale * np.log(params['ls_overdue_penalty'] + 1) # +1 to avoid log(0) and be always negative
    tasks_overdue_penalty = -overdue_penalty_scale * np.sqrt(params['ls_overdue_penalty']) + overdue_penalty_bias # To have a +1 if the number of overdue tasks is 0, and a negative value otherwise
    # Oldest Task Age Penalty
    age_penalty_scale = 0.1  # Adjust this scaling factor as needed
    tasks_age_penalty = -age_penalty_scale * params['ls_oldest_task_age']  # Assume normalized between 0 and 1

    # Total Reward
    total_reward = footprint_reward + tasks_overdue_penalty + tasks_age_penalty
    clipped_reward = np.clip(total_reward, -10, 10)

    return clipped_reward


def default_dc_reward(params: dict, history: deque = None) -> float:
    """
    Calculates a reward value based on the data center's total ITE Load and CT Cooling load.

    Args:
        params (dict): Dictionary containing parameters:
            data_center_total_ITE_Load (float): Total ITE Load of the data center.
            CT_Cooling_load (float): CT Cooling load of the data center.
            energy_lb (float): Lower bound of the energy.
            energy_ub (float): Upper bound of the energy.

    Returns:
        float: Reward value.
    """
    # Energy part of the reward
    total_energy = params['bat_total_energy_with_battery_KWh']
    norm_total_energy = normalize_energy(total_energy, history or ())
    norm_ci = params['norm_CI']
    
    footprint_reward = -1.0 * (norm_ci * norm_total_energy / 0.50)  # Mean and std reward. Negate to maximize reward and minimize energy consumption
    
    return footprint_reward


def default_bat_reward(params: dict, history: deque = None) -> float:
    """
    Calculates a reward value based on the battery usage.

    Args:
        params (dict): Dictionary containing parameters:
            total_energy_with_battery (float): Total energy with battery.
            norm_CI (float): Normalized Carbon Intensity.
            dcload_min (float): Minimum DC load.
            dcload_max (float): Maximum DC load.

    Returns:
        float: Reward value.
    """
    # Energy part of the reward
    total_energy = params['bat_total_energy_with_battery_KWh']
    norm_total_energy = normalize_energy(total_energy, history or ())
    norm_ci = params['norm_CI']
    
    footprint_reward = -1.0 * (norm_ci * norm_total_energy / 0.50)  # Mean and std reward. Negate to maximize reward and minimize energy consumption
    
    return footprint_reward


def default_price_reward(params: dict) -> float:
    """
    Cost-based reward from the model-neutral total price charged this step.

    The pricing manager owns the decomposition into energy, demand, and
    additional charges; reward code consumes only the aggregate.
    """
    return -0.01 * params["total_price_cost_this_step_c"]


def team_tariff_targeted_safeguards(
    params: dict, reward_config: dict
) -> tuple[dict[str, float], dict[str, float]]:
    """Build Experiment 1's shared tariff and targeted safeguards."""
    required_params = (
        "total_price_cost_this_step_c",
        "ls_overdue_penalty",
        "ls_tasks_dropped",
        "ls_norm_tasks_in_queue",
        "dc_int_temperature",
        "dc_thermal_limit_c",
        "dc_constraint_violation",
        "bat_terminal_soc_penalty_component",
        "bat_degradation_cost_c",
    )
    required_config = (
        "scale",
        "degradation_cost_weight",
        "ls_overdue_penalty_weight",
        "ls_dropped_penalty_weight",
        "ls_backlog_penalty_weight",
        "dc_thermal_penalty_weight",
        "dc_constraint_penalty_weight",
    )
    values = {
        key: _finite_nonnegative(params[key], key)
        for key in required_params
    }
    config = {
        key: _finite_nonnegative(reward_config[key], f"reward.{key}")
        for key in required_config
    }
    if config["scale"] == 0.0:
        raise ValueError("reward.scale must be positive")

    shared_tariff_cost_reward = (
        -config["scale"] * values["total_price_cost_this_step_c"]
    )
    ls_overdue_penalty = (
        config["ls_overdue_penalty_weight"] * values["ls_overdue_penalty"]
    )
    ls_dropped_penalty = (
        config["ls_dropped_penalty_weight"] * values["ls_tasks_dropped"]
    )
    ls_backlog_penalty = (
        config["ls_backlog_penalty_weight"]
        * values["ls_norm_tasks_in_queue"]
    )
    terminal_backlog_weight = _finite_nonnegative(
        reward_config.get("ls_terminal_backlog_penalty_weight", 0.0),
        "reward.ls_terminal_backlog_penalty_weight",
    )
    terminal_backlog_tasks = _finite_nonnegative(
        params.get("ls_tasks_in_queue", 0.0), "ls_tasks_in_queue"
    )
    ls_terminal_backlog_penalty = (
        terminal_backlog_weight * terminal_backlog_tasks
        if params.get("isterminal", False) else 0.0
    )
    inlet_limit = _finite_nonnegative(
        reward_config.get("dc_max_rack_inlet_c", 0.0), "reward.dc_max_rack_inlet_c"
    )
    if inlet_limit:
        inlet_temperature = _finite_nonnegative(
            params["dc_max_rack_inlet_c"], "dc_max_rack_inlet_c"
        )
        thermal_excess = max(0.0, inlet_temperature - inlet_limit)
    else:
        thermal_excess = max(
            0.0, values["dc_int_temperature"] - values["dc_thermal_limit_c"]
        )
    dc_thermal_penalty = config["dc_thermal_penalty_weight"] * thermal_excess
    dc_constraint_penalty = (
        config["dc_constraint_penalty_weight"]
        * values["dc_constraint_violation"]
    )
    bat_degradation_penalty = (
        config["degradation_cost_weight"]
        * config["scale"]
        * values["bat_degradation_cost_c"]
    )
    bat_terminal_soc_penalty = values["bat_terminal_soc_penalty_component"]

    components = {
        "shared_facility_cost_c": values["total_price_cost_this_step_c"],
        "shared_tariff_cost_reward": shared_tariff_cost_reward,
        "ls_overdue_penalty_component": ls_overdue_penalty,
        "ls_dropped_penalty_component": ls_dropped_penalty,
        "ls_backlog_penalty_component": ls_backlog_penalty,
        "ls_terminal_backlog_tasks": terminal_backlog_tasks if params.get("isterminal", False) else 0.0,
        "ls_terminal_backlog_penalty_component": ls_terminal_backlog_penalty,
        "dc_thermal_penalty_component": dc_thermal_penalty,
        "dc_constraint_penalty_component": dc_constraint_penalty,
        "bat_terminal_soc_penalty_component": bat_terminal_soc_penalty,
        "bat_degradation_penalty_component": bat_degradation_penalty,
    }
    rewards = {
        "agent_ls": (
            shared_tariff_cost_reward
            - ls_overdue_penalty
            - ls_dropped_penalty
            - ls_backlog_penalty
            - ls_terminal_backlog_penalty
        ),
        "agent_dc": (
            shared_tariff_cost_reward
            - dc_thermal_penalty
            - dc_constraint_penalty
        ),
        "agent_bat": (
            shared_tariff_cost_reward
            - bat_terminal_soc_penalty
            - bat_degradation_penalty
        ),
    }
    return rewards, components


def battery_tariff_delta(
    params: dict, reward_config: dict
) -> tuple[dict[str, float], dict[str, float]]:
    """Battery-only reward against the facility's no-battery bill.

    The battery earns the scaled bill saving against the bill the same
    facility load would pay with the battery idle, minus its weighted,
    scaled degradation cost and the scaled cost of refilling it to its
    starting charge (non-zero only at episode end). Summed over an episode,
    this equals the scaled refill-adjusted bill saving minus the weighted,
    scaled degradation cost. Workload and cooling are fixed rules in this
    mode and earn no reward.
    """
    required_params = (
        "total_price_cost_this_step_c",
        "counterfactual_cost_this_step_c",
        "bat_degradation_cost_c",
        "bat_terminal_soc_penalty_component",
    )
    values = {
        key: _finite_nonnegative(params[key], key)
        for key in required_params
    }
    config = {
        key: _finite_nonnegative(reward_config[key], f"reward.{key}")
        for key in ("scale", "degradation_cost_weight")
    }
    if config["scale"] == 0.0:
        raise ValueError("reward.scale must be positive")

    bill_delta_c = (
        values["total_price_cost_this_step_c"]
        - values["counterfactual_cost_this_step_c"]
    )
    tariff_delta_reward = -config["scale"] * bill_delta_c
    degradation_penalty = (
        config["degradation_cost_weight"]
        * config["scale"]
        * values["bat_degradation_cost_c"]
    )
    terminal_soc_penalty = values["bat_terminal_soc_penalty_component"]

    components = {
        "bat_bill_delta_c": bill_delta_c,
        "bat_tariff_delta_reward_component": tariff_delta_reward,
        "bat_degradation_penalty_component": degradation_penalty,
        "bat_terminal_soc_penalty_component": terminal_soc_penalty,
    }
    rewards = {
        "agent_ls": 0.0,
        "agent_dc": 0.0,
        "agent_bat": (
            tariff_delta_reward - degradation_penalty - terminal_soc_penalty
        ),
    }
    return rewards, components


def workload_lockstep(
    params: dict, reward_config: dict
) -> tuple[dict[str, float], dict[str, float]]:
    """One environment's half of the lockstep workload reward.

    The environment's month-cost increment is ``J_t = c̃_t + w_t + ρ_t``. c̃ is
    the step's bill cost plus the change in the pending winter overrun charge,
    ``c_t + Π_t − Π_{t−1}``, so the charge is booked when the peak causes it.
    w is battery wear and ρ the refill cost, which is non-zero only at month
    end. The workload reward is ``−scale·J_t − overdue_weight·o_t``, where o is
    this step's overdue task count. Π is zero at the start and end of every
    episode, so c̃ sums to the bill. A lockstep wrapper pays the training
    environment's reward minus that of a reference run with the noop
    workload. Cooling is a fixed hold and earns nothing here. When the battery
    is a frozen actor it earns nothing either. When the battery learns beside
    the workload agent (``lockstep.learn_battery``), the lockstep wrapper pays
    both learners this same team reward, so each is judged on the facility
    bill and overdue tasks and neither has a reward of its own.
    """
    required_params = (
        "total_price_cost_this_step_c",
        "pending_additional_c",
        "previous_pending_additional_c",
        "bat_degradation_cost_c",
        "bat_terminal_soc_restore_grid_kwh",
        "bat_terminal_soc_reference_price_c_per_kwh",
        "ls_overdue_penalty",
    )
    values = {key: _finite_nonnegative(params[key], key) for key in required_params}
    config = {
        key: _finite_nonnegative(reward_config[key], f"reward.{key}")
        for key in ("scale", "overdue_weight")
    }
    if config["scale"] == 0.0:
        raise ValueError("reward.scale must be positive")

    shaped_bill_c = (
        values["total_price_cost_this_step_c"]
        + values["pending_additional_c"]
        - values["previous_pending_additional_c"]
    )
    wear_c = values["bat_degradation_cost_c"]
    refill_c = (
        values["bat_terminal_soc_restore_grid_kwh"]
        * values["bat_terminal_soc_reference_price_c_per_kwh"]
    )
    cost_c = shaped_bill_c + wear_c + refill_c
    overdue_tasks = values["ls_overdue_penalty"]
    cost_reward = -config["scale"] * cost_c
    overdue_penalty = config["overdue_weight"] * overdue_tasks

    components = {
        "lockstep_shaped_bill_c": shaped_bill_c,
        "lockstep_wear_c": wear_c,
        "lockstep_refill_c": refill_c,
        "lockstep_cost_c": cost_c,
        "lockstep_overdue_tasks": overdue_tasks,
        "lockstep_cost_reward_component": cost_reward,
        "lockstep_overdue_penalty_component": overdue_penalty,
    }
    rewards = {
        "agent_ls": cost_reward - overdue_penalty,
        "agent_dc": 0.0,
        "agent_bat": 0.0,
    }
    return rewards, components


def cooling_lockstep(
    params: dict, reward_config: dict
) -> tuple[dict[str, float], dict[str, float]]:
    """One environment's half of the lockstep cooling reward.

    The cost and overdue terms are those of ``workload_lockstep``. The cooling
    reward adds two penalties: ``clamp_weight·k_t``, where k is 1 when the
    requested setpoint fell outside the allowed band and was clamped, and
    ``capacity_weight·q_t``, where q is 1 when the cooling load exceeded the
    plant's available capacity. The workload is the in-environment rule and the
    battery a frozen actor, so both earn nothing here. A lockstep wrapper pays
    the training environment's reward minus that of a reference run in which
    cooling holds the setpoint.
    """
    base_rewards, components = workload_lockstep(params, reward_config)
    clamp_steps = _finite_nonnegative(
        params["dc_constraint_violation"], "dc_constraint_violation"
    )
    capacity_steps = _finite_nonnegative(
        params["dc_cooling_capacity_exceeded"], "dc_cooling_capacity_exceeded"
    )
    weights = {
        key: _finite_nonnegative(reward_config[key], f"reward.{key}")
        for key in ("clamp_weight", "capacity_weight")
    }
    clamp_penalty = weights["clamp_weight"] * clamp_steps
    capacity_penalty = weights["capacity_weight"] * capacity_steps
    components.update({
        "lockstep_clamp_steps": clamp_steps,
        "lockstep_capacity_steps": capacity_steps,
        "lockstep_clamp_penalty_component": clamp_penalty,
        "lockstep_capacity_penalty_component": capacity_penalty,
    })
    rewards = {
        "agent_ls": 0.0,
        "agent_dc": base_rewards["agent_ls"] - clamp_penalty - capacity_penalty,
        "agent_bat": 0.0,
    }
    return rewards, components


def trio_lockstep(
    params: dict, reward_config: dict
) -> tuple[dict[str, float], dict[str, float]]:
    """One environment's half of the lockstep reward when all three agents learn.

    The terms are those of ``cooling_lockstep``: cost, overdue, clamp and
    capacity. Workload, cooling and battery share one team reward, so each
    agent receives the same value. A lockstep wrapper pays the training
    environment's reward minus that of a reference run with the workload noop,
    the setpoint hold and a frozen battery.
    """
    cooling_rewards, components = cooling_lockstep(params, reward_config)
    shared = cooling_rewards["agent_dc"]
    return {"agent_ls": shared, "agent_dc": shared, "agent_bat": shared}, components


def _finite_nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def custom_agent_reward(params: dict) -> float:
    """
    A template for creating a custom agent reward function.

    Args:
        params (dict): Dictionary containing custom parameters for reward calculation.

    Returns:
        float: Custom reward value. Currently returns 0.0 as a placeholder.
    """
    # read reward input parameters from dict object
    # custom reward calculations 
    custom_reward = 0.0 # update with custom reward shaping 
    return custom_reward

# Example of ToU reward based on energy usage and price of electricity
# ToU reward is based on the ToU (Time of Use) of the agent, which is the amount of the energy time
# the agent spends on the grid times the price of the electricity.
# This example suppose that inside the params there are the following keys:
#   - 'energy_usage': the energy usage of the agent
#   - 'hour': the hour of the day
def tou_reward(params: dict) -> float:
    """
    Calculates a reward value based on the Time of Use (ToU) of energy.

    Args:
        params (dict): Dictionary containing parameters:
            energy_usage (float): The energy usage of the agent.
            hour (int): The current hour of the day (24-hour format).

    Returns:
        float: Reward value.
    """
    
    # ToU dict: {Hour, price}
    tou = {0: 0.25,
           1: 0.25,
           2: 0.25,
           3: 0.25,
           4: 0.25,
           5: 0.25,
           6: 0.41,
           7: 0.41,
           8: 0.41,
           9: 0.41,
           10: 0.41,
           11: 0.30,
           12: 0.30,
           13: 0.30,
           14: 0.30,
           15: 0.30,
           16: 0.27,
           17: 0.27,
           18: 0.27,
           19: 0.27,
           20: 0.27,
           21: 0.27,
           22: 0.25,
           23: 0.25,
           }
    
    # Obtain the price of electricity at the current hour
    current_price = tou[params['hour']]
    # Obtain the energy usage
    energy_usage = params['bat_total_energy_with_battery_KWh']
    
    # The reward is negative as the agent's objective is to minimize energy cost
    tou_reward = -1.0 * energy_usage * current_price

    return tou_reward


def renewable_energy_reward(params: dict) -> float:
    """
    Calculates a reward value based on the usage of renewable energy sources.

    Args:
        params (dict): Dictionary containing parameters:
            renewable_energy_ratio (float): Ratio of energy coming from renewable sources.
            total_energy_consumption (float): Total energy consumption of the data center.

    Returns:
        float: Reward value.
    """
    assert params.get('renewable_energy_ratio') is not None, 'renewable_energy_ratio is not defined. This parameter should be included using some external dataset and added to the reward_info dictionary'
    renewable_energy_ratio = params['renewable_energy_ratio'] # This parameter should be included using some external dataset
    total_energy_consumption = params['bat_total_energy_with_battery_KWh']
    factor = 1.0 # factor to scale the weight of the renewable energy usage

    # Reward = maximize renewable energy usage - minimize total energy consumption
    reward = factor * renewable_energy_ratio  -1.0 * total_energy_consumption
    return reward


def energy_efficiency_reward(params: dict) -> float:
    """
    Calculates a reward value based on energy efficiency.

    Args:
        params (dict): Dictionary containing parameters:
            ITE_load (float): The amount of energy spent on computation (useful work).
            total_energy_consumption (float): Total energy consumption of the data center.

    Returns:
        float: Reward value.
    """
    it_equipment_power = params['dc_ITE_total_power_kW']  
    total_power_consumption = params['dc_total_power_kW']  
    
    reward = it_equipment_power / total_power_consumption
    return reward


def energy_PUE_reward(params: dict) -> float:
    """
    Calculates a reward value based on Power Usage Effectiveness (PUE).

    Args:
        params (dict): Dictionary containing parameters:
            total_energy_consumption (float): Total energy consumption of the data center.
            it_equipment_energy (float): Energy consumed by the IT equipment.

    Returns:
        float: Reward value.
    """
    total_power_consumption = params['dc_total_power_kW']  
    it_equipment_power = params['dc_ITE_total_power_kW']  
    
    # Calculate PUE
    pue = total_power_consumption / it_equipment_power if it_equipment_power != 0 else float('inf')
    
    # We aim to get PUE as close to 1 as possible, hence we take the absolute difference between PUE and 1
    # We use a negative sign since RL seeks to maximize reward, but we want to minimize PUE
    reward = -abs(pue - 1)
    
    return reward


def temperature_efficiency_reward(params: dict) -> float:
    """
    Calculates a reward value based on the efficiency of cooling in the data center.

    Args:
        params (dict): Dictionary containing parameters:
            current_temperature (float): Current temperature in the data center.
            optimal_temperature_range (tuple): Tuple containing the minimum and maximum optimal temperatures for the data center.

    Returns:
        float: Reward value.
    """
    assert params.get('optimal_temperature_range') is not None, 'optimal_temperature_range is not defined. This parameter should be added to the reward_info dictionary'
    current_temperature = params['dc_int_temperature'] 
    optimal_temperature_range = params['optimal_temperature_range']
    min_temp, max_temp = optimal_temperature_range
    
    if min_temp <= current_temperature <= max_temp:
        reward = 1.0
    else:
        if current_temperature < min_temp:
            reward = -abs(current_temperature - min_temp)
        else:
            reward = -abs(current_temperature - max_temp)
    return reward

def water_usage_efficiency_reward(params: dict) -> float:
    """
    Calculates a reward value based on the efficiency of water usage in the data center.
    
    A lower value of water usage results in a higher reward, promoting sustainability
    and efficiency in water consumption.

    Args:
        params (dict): Dictionary containing parameters:
            dc_water_usage (float): The amount of water used by the data center in a given period.

    Returns:
        float: Reward value. The reward is higher for lower values of water usage, 
        promoting reduced water consumption.
    """
    dc_water_usage = params['dc_water_usage']
    
    # Calculate the reward. This is a simple inverse relationship; many other functions could be applied.
    # Adjust the scalar as needed to fit the scale of your rewards or to emphasize the importance of water savings.
    reward = -0.01 * dc_water_usage
    
    return reward

# Other reward methods can be added here.

REWARD_METHOD_MAP = {
    'default_dc_reward' : default_dc_reward,
    'default_bat_reward': default_bat_reward,
    'default_ls_reward' : default_ls_reward,
    # Add custom reward methods here
    'custom_agent_reward' : custom_agent_reward,
    'tou_reward' : tou_reward,
    'default_price_reward' : default_price_reward,
    'renewable_energy_reward' : renewable_energy_reward,
    'energy_efficiency_reward' : energy_efficiency_reward,
    'energy_PUE_reward' : energy_PUE_reward,
    'temperature_efficiency_reward' : temperature_efficiency_reward,
    'water_usage_efficiency_reward' : water_usage_efficiency_reward,
}

def get_reward_method(reward_method : str = 'default_dc_reward'):
    """
    Maps the string identifier to the reward function

    Args:
        reward_method (string): Identifier for the reward function.

    Returns:
        function: Reward function.
    """
    assert reward_method in REWARD_METHOD_MAP.keys(), f"Specified Reward Method {reward_method} not in REWARD_METHOD_MAP"
    
    return REWARD_METHOD_MAP[reward_method]

