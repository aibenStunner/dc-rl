from typing import Optional, Tuple
import numpy as np
import pandas as pd

import gymnasium as gym
from gymnasium import spaces

import envs.datacenter as DataCenter
import envs.sourced_cooling_plant as sourced_cooling_plant
import envs.water_cooled_plant as water_cooled_plant
import envs.electrical_losses as electrical_losses
from utils import reward_creator

class dc_gymenv(gym.Env):
    
    def __init__(self, observation_variables : list,
                       observation_space : spaces.Box,
                       action_variables: list,
                       action_space : spaces.Discrete,
                       action_mapping: dict,
                       ranges : dict,  # this data frame should be time indexed for the code to work
                       add_cpu_usage : bool,
                       min_temp : float,
                       max_temp : float,
                       action_definition : dict,
                       DC_Config : dict,
                       seed : int = 123,
                       episode_length_in_time : pd.Timedelta = None,  # can be 1 week in minutes eg pd.Timedelta('7days')
                       setpoint_step : str = 'escalating',
                       ):
        """Creates the data center environment

        Args:
            observation_variables (list[str]): The partial list of variables that will be evaluated inside this evironment.The actual
                                                gym space may include other variables like sine cosine of hours, day of year, cpu usage,
                                                carbon intensity and battery state of charge.
            observation_space (spaces.Box): The gym observations space following gymnasium standard
            action_variables (list[str]): The list of action variables for the environment. It is used to create the info dict returned by
                                        the environment
            action_space (spaces.Discrete): The gym action space following gymnasium standard
            action_mapping (dict): A mapping from agent discrete action choice to actual delta change in setpoint. The mapping is defined in
                                    utils.make_pyeplus_env.py
            ranges (dict[str,list]): The upper and lower bounds on the observation_variables
            max_temp (float): The maximum temperature allowed for the CRAC setpoint
            min_temp (float): The minimum temperature allowed for the CRAC setpoint
            action_definition (dict): A mapping of the action name to the default or initialized value. Specified in utils.make_pyeplus_env.py
            episode_length_in_time (pd.Timedelta, optional): The maximum length after which the done flag should be True. Defaults to None. 
                                                            Setting none causes done to be True after data set is exausted.
        """
        
        self.observation_variables = observation_variables
        self.observation_space = observation_space
        self.action_variables = action_variables
        self.action_space = action_space
        self.action_mapping = action_mapping
        self.ranges = ranges
        self.seed = seed
        self.add_cpu_usage = add_cpu_usage
        self.ambient_temp = 20
        # Outdoor wet bulb, set with the dry bulb by set_ambient_temp; only the cooling-tower
        # plant reads it.
        self.wet_bulb = None
        self.scale_obs = False
        self.obs_max = []
        self.obs_min = []
        self.DC_Config = DC_Config
                
        # similar to reset
        self.dc = DataCenter.DataCenter_ITModel(num_racks=self.DC_Config.NUM_RACKS,
                                                rack_supply_approach_temp_list=self.DC_Config.RACK_SUPPLY_APPROACH_TEMP_LIST,
                                                rack_CPU_config=self.DC_Config.RACK_CPU_CONFIG,
                                                max_W_per_rack=self.DC_Config.MAX_W_PER_RACK,
                                                DC_ITModel_config=self.DC_Config)
        
        
        self.CRAC_Fan_load, self.CRAC_cooling_load, self.Compressor_load, self.CW_pump_load, self.CT_pump_load = None, None, None, None, None
        self.HVAC_load = self.ranges['Facility Total HVAC Electricity Demand Rate(Whole Building)'][0]
        self.rackwise_cpu_pwr, self.rackwise_itfan_pwr, self.rackwise_outlet_temp = [], [], []
        self.cpu_load_frac = 0.5
        # Job modes: (IT watts, rack-fan utilization) set by set_job_it_power; None is the utilization path.
        self._job_it = None
        self.bat_SoC = 300*1e3  # all units are SI
        
        self.raw_curr_state = None
        self.raw_next_state = None
        self.initial_setpoint = action_definition['cooling setpoints']['initial_value']
        self.raw_curr_stpt = self.initial_setpoint
        self.max_temp = max_temp
        self.min_temp = min_temp
        modes = sourced_cooling_plant.SETPOINT_STEP_MODES      # the resolver's list, so the two never disagree
        if setpoint_step not in modes:
            raise ValueError(f"setpoint_step must be {' or '.join(map(repr, modes))}, not {setpoint_step!r}")
        self.setpoint_step = setpoint_step
        
        self.consecutive_actions = 0
        self.last_action = None
        self.action_scaling_factor = 1  # Starts with a scale factor of 1
        
        # IT + HVAC
        self.power_lb_kW = (self.ranges['Facility Total Building Electricity Demand Rate(Whole Building)'][0] + self.ranges['Facility Total HVAC Electricity Demand Rate(Whole Building)'][0]) / 1e3
        self.power_ub_kW = (self.ranges['Facility Total Building Electricity Demand Rate(Whole Building)'][1] + self.ranges['Facility Total HVAC Electricity Demand Rate(Whole Building)'][1]) / 1e3
        # Present only with an electrical loss model, which the meter includes.
        overhead_range = self.ranges.get('Facility Electrical Overhead Rate')
        if overhead_range is not None:
            self.power_lb_kW = (self.ranges['Facility Total Building Electricity Demand Rate(Whole Building)'][0] + self.ranges['Facility Total HVAC Electricity Demand Rate(Whole Building)'][0] + overhead_range[0]) / 1e3
            self.power_ub_kW = (self.ranges['Facility Total Building Electricity Demand Rate(Whole Building)'][1] + self.ranges['Facility Total HVAC Electricity Demand Rate(Whole Building)'][1] + overhead_range[1]) / 1e3

        super().__init__()
    
    def reset(self, *, seed=None, options=None):

        """
        Reset `dc_gymenv` to initial state.

        Args:
            seed (int, optional): Random seed.
            options (dict, optional): Environment options.

        Returns:
            raw_curr_state (List[float]): Current state of the environmment
            {} (dict): A dictionary that containing additional information about the environment state
        """

        super().reset(seed=self.seed)

        self.CRAC_Fan_load, self.CRAC_cooling_load, self.Compressor_load, self.CW_pump_load, self.CT_pump_load = None, None, None, None, None
        self.HVAC_load = self.ranges['Facility Total HVAC Electricity Demand Rate(Whole Building)'][0]
        self.rackwise_cpu_pwr, self.rackwise_itfan_pwr, self.rackwise_outlet_temp = [], [], []
        self.water_usage = None
        self.raw_curr_stpt = self.initial_setpoint

        self.raw_curr_state = self.get_obs()
        
        self.consecutive_actions = 0
        self.last_action = None
        self.action_scaling_factor = 1  # Starts with a scale factor of 1
        

        
        self.info = {
            'dc_ITE_total_power_kW': 0,
            'dc_CT_total_power_kW': 0,
            'dc_Compressor_total_power_kW': 0,
            'dc_HVAC_total_power_kW': 0,
            'dc_total_power_kW': 0,
            'dc_crac_setpoint_delta': 16,
            'dc_crac_setpoint': 16,
            'dc_cpu_workload_fraction': 1,
            'dc_int_temperature': 16,
            'dc_exterior_ambient_temp': 16,
            'dc_power_lb_kW': self.power_lb_kW,
            'dc_power_ub_kW': self.power_ub_kW,
            'dc_CW_pump_power_kW': 0,
            'dc_CT_pump_power_kW': 0,
            'dc_water_usage': 0,
        }
        
        
        if self.scale_obs:
            return self.normalize(self.raw_curr_state), self.info
    
    def step(self, action):

        """
        Makes an environment step in`dc_gymenv.

        Args:
            action_id (int): Action to take.

        Returns:
            observations (List[float]): Current state of the environmment
            reward (float): reward value.
            done (bool): A boolean value signaling the if the episode has ended.
            info (dict): A dictionary that containing additional information about the environment state
        """
        # Change the action for a random action
        # action = np.random.randint(self.action_space.n)
        # print(f'Warning, using random action {action} in the dc environment')
        
        (crac_setpoint_delta, self.consecutive_actions, self.action_scaling_factor,
         requested_setpoint, self.raw_curr_stpt) = self._next_setpoint(action)

        if self._job_it is None:
            (self.rackwise_cpu_pwr, self.rackwise_itfan_pwr, self.rackwise_outlet_temp,
             data_center_total_ITE_Load, hvac_loads, plant) = self._evaluate_plant(self.raw_curr_stpt, self.cpu_load_frac)
            workload_fraction = self.cpu_load_frac
        else:
            (self.rackwise_cpu_pwr, self.rackwise_itfan_pwr, self.rackwise_outlet_temp,
             data_center_total_ITE_Load, hvac_loads, plant) = self._evaluate_plant_job(self.raw_curr_stpt, *self._job_it)
            workload_fraction = self._job_it[1]
        (self.CRAC_Fan_load, self.CT_Cooling_load, self.CRAC_Cooling_load,
         self.Compressor_load, self.CW_pump_load, self.CT_pump_load) = hvac_loads
        self.HVAC_load = (self.CRAC_Fan_load + self.CT_Cooling_load + self.Compressor_load
                          + self.CW_pump_load + self.CT_pump_load)
        if plant is None:
            available_cooling_w = DataCenter.chiller_available_cooling_capacity(
                self.DC_Config.CHILLER_NOMINAL_COOLING_CAPACITY_W, self.ambient_temp
            )
            unmet_cooling_w = max(0.0, self.CRAC_Cooling_load - available_cooling_w)
        else:
            available_cooling_w = plant.available_cooling_w
            unmet_cooling_w = plant.unmet_cooling_w
        capacity_exceeded = float(unmet_cooling_w > 1e-6 * max(self.CRAC_Cooling_load, 1.0))

        # The air-cooled plant has no evaporative cooling-tower water use. The cooling-tower
        # plant reports its makeup water, evaporation plus drift plus blowdown, in litres per step.
        water = getattr(plant, 'water', None)
        self.water_usage = 0.0 if water is None else water.makeup_l

        # calculate reward
        self.reward = 0
                
        # calculate self.raw_next_state
        self.raw_next_state = self.get_obs()
        
        # Update the last action
        self.last_action = crac_setpoint_delta
        
        # add info dictionary 
        self.info = {
            'dc_ITE_total_power_kW': data_center_total_ITE_Load / 1e3,
            'dc_CT_total_power_kW': self.CT_Cooling_load / 1e3,
            'dc_Compressor_total_power_kW': self.Compressor_load / 1e3,
            'dc_chiller_available_cooling_kW': available_cooling_w / 1e3,
            'dc_unmet_cooling_kW': unmet_cooling_w / 1e3,
            'dc_cooling_capacity_exceeded': capacity_exceeded,
            'dc_steady_state_thermal_valid': 1.0 - capacity_exceeded,
            'dc_HVAC_total_power_kW': self.HVAC_load / 1e3,
            'dc_total_power_kW': (data_center_total_ITE_Load + self.HVAC_load) / 1e3,
            'dc_crac_setpoint_delta': crac_setpoint_delta,
            'dc_crac_setpoint': self.raw_curr_stpt,
            'dc_thermal_limit_c': self.max_temp,
            'dc_constraint_violation': float(
                requested_setpoint < self.min_temp or requested_setpoint > self.max_temp
            ),
            'dc_cpu_workload_fraction': workload_fraction,
            'dc_int_temperature': np.mean(self.rackwise_outlet_temp),
            'dc_max_rack_inlet_c': max(self.dc.rackwise_inlet_temp),
            'dc_exterior_ambient_temp': self.ambient_temp,
            'dc_power_lb_kW': self.power_lb_kW,
            'dc_power_ub_kW': self.power_ub_kW,
            'dc_CW_pump_power_kW': self.CW_pump_load / 1e3,
            'dc_CT_pump_power_kW': self.CT_pump_load / 1e3,
            'dc_water_usage': self.water_usage,
        }
        if plant is not None:
            # In sourced mode the CT slot holds the heat-rejection fan: the dry-cooler economizer
            # fan, or the cooling tower's fan (and the CT pump slot its condenser pump).
            tower = isinstance(plant, water_cooled_plant.WaterCooledPlantResult)
            heat_rejection_fan_w = plant.tower_fan_w if tower else plant.dry_cooler_fan_w
            self.info.update({
                'dc_crah_fan_power_kW': plant.crah_fan_w / 1e3,
                'dc_economizer_fan_power_kW': heat_rejection_fan_w / 1e3,
                'dc_economizer_on': plant.economizer_on,
                'dc_free_cooling_fraction': plant.free_cooling_fraction,
                'dc_crah_flow_fraction': plant.crah_flow_fraction,
                'dc_crah_flow_clamped': plant.crah_flow_clamped,
                'dc_chillers_running': plant.chillers_running,
                'dc_chiller_plr': plant.chiller_plr,
                'dc_chw_supply_temp_c': plant.chw_supply_c,
                'dc_chw_return_temp_c': plant.chw_return_c,
                'dc_chw_flow_fraction': plant.chw_flow_fraction,
            })
            if tower:
                # dc_water_usage above is the makeup water; these are its parts, in litres.
                self.info.update({
                    'dc_heat_rejected_kW': plant.heat_rejected_w / 1e3,
                    'dc_wet_bulb_temp_c': plant.wet_bulb_c,
                    'dc_tower_leaving_water_temp_c': plant.tower_leaving_c,
                    'dc_condenser_leaving_water_temp_c': plant.condenser_leaving_c,
                    'dc_water_evaporation_l': plant.water.evaporation_l,
                    'dc_water_drift_l': plant.water.drift_l,
                    'dc_water_blowdown_l': plant.water.blowdown_l,
                })
        loss = self._electrical_loss(data_center_total_ITE_Load)
        if loss is not None:
            # The meter also carries the electrical distribution losses.
            self.info.update({
                'dc_total_power_kW': (data_center_total_ITE_Load + self.HVAC_load + loss.total_w) / 1e3,
                'dc_electrical_overhead_kW': loss.total_w / 1e3,
                'dc_ups_loss_kW': loss.ups_w / 1e3,
                'dc_pdu_loss_kW': loss.pdu_w / 1e3,
                'dc_wiring_loss_kW': loss.wiring_w / 1e3,
                'dc_switchgear_loss_kW': loss.switchgear_w / 1e3,
                'dc_generator_loss_kW': loss.generator_w / 1e3,
                'dc_lighting_kW': loss.lighting_w / 1e3,
            })

        #Done and truncated are managed by the main class, implement individual function if needed
        truncated = False
        done = False 
        # return processed/unprocessed state to agent
        if self.scale_obs:
            return self.normalize(self.raw_next_state), self.reward, done, truncated, self.info

    def _next_setpoint(self, action):
        """Setpoint bookkeeping the action would produce, without changing any state.

        Returns (setpoint delta, consecutive-action count, scaling factor,
        requested setpoint, clamped setpoint). Under setpoint_step 'fixed' the
        scaling factor stays 1, so every action moves the setpoint by its own delta.
        """
        crac_setpoint_delta = self.action_mapping[action]

        # Check if the current action is in the same direction as the last one
        if crac_setpoint_delta == self.last_action and action != 0:
            consecutive_actions = self.consecutive_actions + 1
            action_scaling_factor = self.action_scaling_factor
        else:
            consecutive_actions = 1
            action_scaling_factor = 1  # Reset scaling factor if the direction changes

        # Adjust the scaling factor based on consecutive actions
        if consecutive_actions > 3:
            action_scaling_factor += 1  # Increase the scale factor after every 3 consecutive actions
        if self.setpoint_step == 'fixed':
            action_scaling_factor = 1

        requested_setpoint = self.raw_curr_stpt + crac_setpoint_delta * action_scaling_factor
        setpoint = max(min(requested_setpoint, self.max_temp), self.min_temp)
        return crac_setpoint_delta, consecutive_actions, action_scaling_factor, requested_setpoint, setpoint

    def _evaluate_plant(self, setpoint, cpu_load_frac):
        """IT and HVAC power for a setpoint and CPU load fraction.

        Returns (rackwise CPU power, rackwise IT-fan power, rackwise outlet
        temperature, total IT load in W, HVAC loads, plant result). The plant
        result is the sourced plant's PlantResult, or None for the legacy HVAC
        model. The only state it writes is the data-center model's rack inlet
        temperatures and rack fan flows.
        """
        ITE_load_pct_list = [cpu_load_frac*100 for i in range(self.DC_Config.NUM_RACKS)]

        rackwise_cpu_pwr, rackwise_itfan_pwr, rackwise_outlet_temp = \
            self.dc.compute_datacenter_IT_load_outlet_temp(ITE_load_pct_list=ITE_load_pct_list, CRAC_setpoint=setpoint)

        data_center_total_ITE_Load = sum(rackwise_cpu_pwr) + sum(rackwise_itfan_pwr)

        return self._plant_loads(setpoint, rackwise_cpu_pwr, rackwise_itfan_pwr, rackwise_outlet_temp,
                                 data_center_total_ITE_Load)

    def _evaluate_plant_job(self, setpoint, it_load_w, u_air):
        """IT and HVAC power for a job-mode interval: ``it_load_w`` watts of IT, rack fans at ``u_air``.

        The rack model runs at utilization ``u_air`` only for its fan flows and inlet temperatures; its server power
        is discarded. Every rack carries an equal share of ``it_load_w`` as CPU power, with no separate IT-fan
        power, and its outlet is its inlet plus that share over its air flow. Returns the same six values as
        ``_evaluate_plant``, with the total IT load exactly ``it_load_w``, and writes the same state.

        The rack model's result depends only on a rack's parameters, its inlet and the utilization, so it runs once
        for each group of identical racks at each inlet, and the other racks of the group take a copy of that fan
        flow. Every value is bit for bit what running the model on every rack gives.
        """
        n = self.DC_Config.NUM_RACKS
        load_pct = u_air * 100
        rack_w = it_load_w / n
        evaluated = {}
        rackwise_inlet_temp, rackwise_outlet_temp, rack_airflows = [], [], []
        for rack, approach, group in zip(self.dc.racks_list, self.dc.rack_supply_approach_temp_list,
                                         self._job_rack_groups()):
            inlet = rack.clamp_supply_approach_temp(approach) + setpoint
            key = (group, inlet)
            if key in evaluated:
                fan_v, airflow_m3_s, outlet = evaluated[key]
                rack.v_fan_rack = fan_v.copy()
            else:
                rack.compute_instantaneous_pwr_vecd(inlet, load_pct)
                airflow_m3_s = rack.get_total_rack_fan_v()
                if airflow_m3_s <= 0:
                    raise ValueError('rack airflow must be positive')
                outlet = inlet + rack_w / (self.DC_Config.RHO_AIR * self.DC_Config.C_AIR * airflow_m3_s)
                evaluated[key] = (rack.v_fan_rack, airflow_m3_s, outlet)
            rackwise_inlet_temp.append(inlet)
            rackwise_outlet_temp.append(outlet)
            rack_airflows.append(airflow_m3_s)
        self.dc.rackwise_inlet_temp = rackwise_inlet_temp
        return self._plant_loads(setpoint, [rack_w] * n, [0.0] * n, rackwise_outlet_temp, it_load_w,
                                 rack_airflows=rack_airflows)

    def _job_rack_groups(self):
        """Each rack's group: racks in one group hold identical parameters (every attribute but the fan flow and the
        server objects, whose values the parameter arrays carry, with the rack configuration compared by identity).
        Built once for the rack list; rack parameters never change after the racks are built."""
        racks = self.dc.racks_list
        cached = getattr(self, '_rack_groups_cache', None)
        if cached is None or cached[0] is not racks or len(cached[1]) != len(racks):
            def param(name, value):
                if isinstance(value, np.ndarray):
                    return (value.dtype.str, value.shape, value.tobytes())
                return id(value) if name == 'rack_config' else value

            index = {}
            groups = [index.setdefault(tuple(sorted((name, param(name, value)) for name, value in vars(rack).items()
                                                    if name not in ('v_fan_rack', 'CPU_list'))), len(index))
                      for rack in racks]
            self._rack_groups_cache = (racks, groups)
        return self._rack_groups_cache[1]

    def _plant_loads(self, setpoint, rackwise_cpu_pwr, rackwise_itfan_pwr, rackwise_outlet_temp,
                     data_center_total_ITE_Load, rack_airflows=None):
        """The HVAC loads and plant result for rack powers and outlets already computed at ``setpoint``, with the
        rack fan flows the data-center model holds. Returns the six values of ``_evaluate_plant``.
        ``rack_airflows``, when given, is each rack's total fan flow in rack order, exactly what
        ``get_total_rack_fan_v`` returns for it."""
        design = getattr(self.DC_Config, 'cooling_plant_design', None)
        if design is not None:
            if rack_airflows is None:
                rack_airflows = (rack.get_total_rack_fan_v() for rack in self.dc.racks_list)
            airflow = float(sum(rack_airflows))
            if isinstance(design, water_cooled_plant.WaterCooledPlantDesign):
                if self.wet_bulb is None:
                    raise RuntimeError('the cooling-tower plant needs the outdoor wet-bulb '
                                       'temperature: call set_ambient_temp(dry_bulb, wet_bulb) first')
                plant = water_cooled_plant.evaluate_water_cooled_plant(
                    design, setpoint, self.wet_bulb, data_center_total_ITE_Load, airflow)
            else:
                plant = sourced_cooling_plant.evaluate_plant(
                    design, setpoint, self.ambient_temp, data_center_total_ITE_Load, airflow)
            return (rackwise_cpu_pwr, rackwise_itfan_pwr, rackwise_outlet_temp,
                    data_center_total_ITE_Load, plant.hvac_tuple(), plant)

        avg_CRAC_return_temp = DataCenter.calculate_avg_CRAC_return_temp(rack_return_approach_temp_list=self.DC_Config.RACK_RETURN_APPROACH_TEMP_LIST,
                                                                         rackwise_outlet_temp=rackwise_outlet_temp)

        hvac_loads = DataCenter.calculate_HVAC_power(CRAC_setpoint=setpoint,
                                                     avg_CRAC_return_temp=avg_CRAC_return_temp,
                                                     ambient_temp=self.ambient_temp,
                                                     data_center_full_load=data_center_total_ITE_Load,
                                                     DC_Config=self.DC_Config)
        return (rackwise_cpu_pwr, rackwise_itfan_pwr, rackwise_outlet_temp,
                data_center_total_ITE_Load, hvac_loads, None)

    def peek_total_power_kw(self, action, cpu_load_frac):
        """Facility power in kW that step(action) would report at this CPU load.

        A dry run: no setpoint, counter, observation or reporting state changes,
        and the data-center model's inlet temperatures and fan flows are restored
        even if the calculation raises. It uses the current ambient temperature.
        """
        if not 0.0 <= cpu_load_frac <= 1.0:
            raise ValueError(f'CPU load must be in [0, 1], got {cpu_load_frac}')
        setpoint = self._next_setpoint(action)[-1]
        inlet_temp = self.dc.rackwise_inlet_temp
        fan_flows = [rack.v_fan_rack for rack in self.dc.racks_list]
        try:
            _, _, _, ite_load_w, hvac_loads, _ = self._evaluate_plant(setpoint, cpu_load_frac)
        finally:
            self.dc.rackwise_inlet_temp = inlet_temp
            for rack, flow in zip(self.dc.racks_list, fan_flows):
                rack.v_fan_rack = flow
        crac_fan, ct_cooling, _, compressor, cw_pump, ct_pump = hvac_loads
        hvac_load_w = crac_fan + ct_cooling + compressor + cw_pump + ct_pump
        loss = self._electrical_loss(ite_load_w)
        if loss is not None:
            return (ite_load_w + hvac_load_w + loss.total_w) / 1e3
        return (ite_load_w + hvac_load_w) / 1e3

    @staticmethod
    def _checked_job_it(it_load_w, u_air):
        """``(it_load_w, u_air)`` as floats, refused unless the watts are finite and at least 0 and ``u_air`` is in
        [0, 1]."""
        it_load_w, u_air = float(it_load_w), float(u_air)
        if not (np.isfinite(it_load_w) and it_load_w >= 0.0):
            raise ValueError(f'job IT power must be finite watts, at least 0, not {it_load_w!r}')
        if not 0.0 <= u_air <= 1.0:
            raise ValueError(f'u_air must be in [0, 1], not {u_air!r}')
        return it_load_w, u_air

    def set_job_it_power(self, it_load_w, u_air):
        """Job modes: the next step meters ``it_load_w`` watts of IT with rack fans at ``u_air``, until
        ``set_shifted_wklds`` returns to the utilization path. A refused call changes nothing."""
        self._job_it = self._checked_job_it(it_load_w, u_air)

    def peek_job_power_kw(self, action, it_load_w, u_air):
        """Facility power in kW that step(action) would report after ``set_job_it_power(it_load_w, u_air)``.

        A dry run like ``peek_total_power_kw``: no setpoint, counter, observation, reporting or job state changes,
        and the data-center model's inlet temperatures and fan flows are restored even if the calculation raises.
        """
        it_load_w, u_air = self._checked_job_it(it_load_w, u_air)
        setpoint = self._next_setpoint(action)[-1]
        inlet_temp = self.dc.rackwise_inlet_temp
        fan_flows = [rack.v_fan_rack for rack in self.dc.racks_list]
        try:
            _, _, _, ite_load_w, hvac_loads, _ = self._evaluate_plant_job(setpoint, it_load_w, u_air)
        finally:
            self.dc.rackwise_inlet_temp = inlet_temp
            for rack, flow in zip(self.dc.racks_list, fan_flows):
                rack.v_fan_rack = flow
        crac_fan, ct_cooling, _, compressor, cw_pump, ct_pump = hvac_loads
        hvac_load_w = crac_fan + ct_cooling + compressor + cw_pump + ct_pump
        loss = self._electrical_loss(ite_load_w)
        if loss is not None:
            return (ite_load_w + hvac_load_w + loss.total_w) / 1e3
        return (ite_load_w + hvac_load_w) / 1e3

    def _electrical_loss(self, ite_load_w):
        """Electrical loss breakdown at this IT load, or None when the model is off."""
        design = getattr(self.DC_Config, 'electrical_design', None)
        if design is None:
            return None
        return electrical_losses.electrical_loss(design, ite_load_w)

    def NormalizeObservation(self,):
        """
        Obtains the value for normalizing the observation.
        """
        self.scale_obs = True
        for obs_var in self.observation_variables:
            self.obs_min.append(self.ranges[obs_var][0])
            self.obs_max.append(self.ranges[obs_var][1])
        
        self.obs_min = np.array(self.obs_min)
        self.obs_max = np.array(self.obs_max)
        self.obs_delta = self.obs_max - self.obs_min

    def normalize(self,obs):
        """
        Normalizes the observation.
        """
        return np.float32((obs-self.obs_min)/self.obs_delta)

    def get_obs(self):
        """
        Returns the observation at the current time step.

        Returns:
            observation (List[float]): Current state of the environmment.
        """
        zone_air_therm_cooling_stpt = self.min_temp  # in C, default for reset state
        if self.raw_curr_stpt is not None:
            zone_air_therm_cooling_stpt = self.raw_curr_stpt
        
        zone_air_temp = self.obs_min[2]  # in C, default for reset state
        if self.rackwise_outlet_temp:
            zone_air_temp = sum(self.rackwise_outlet_temp)/len(self.rackwise_outlet_temp)

        # 'Facility Total HVAC Electricity Demand Rate(Whole Building)'  ie 'HVAC POWER'
        hvac_power = self.HVAC_load #self.CT_Cooling_load + self.Compressor_load

        # 'Facility Total Building Electricity Demand Rate(Whole Building)' ie 'IT POWER'
        if self.rackwise_cpu_pwr:
            it_power = sum(self.rackwise_cpu_pwr) + sum(self.rackwise_itfan_pwr)
        else:
            it_power = self.ranges['Facility Total Building Electricity Demand Rate(Whole Building)'][0]

        return [self.ambient_temp, zone_air_therm_cooling_stpt, zone_air_temp, hvac_power, it_power]

    def set_shifted_wklds(self, cpu_load):
        """
        Updates the current CPU workload. fraction between 0.0 and 1.0
        """
        if 0.0 > cpu_load or cpu_load > 1.0:
            print('CPU load out of bounds')
        assert 0.0 <= cpu_load <= 1.0, 'CPU load out of bounds'
        self.cpu_load_frac = cpu_load
        self._job_it = None
    
    def set_ambient_temp(self, ambient_temp, wet_bulb):
        """
        Updates the external temperature.
        """
        self.ambient_temp = ambient_temp
        self.wet_bulb = wet_bulb
        
    def set_bat_SoC(self, bat_SoC):
        """
        Updates the battery state of charge.
        """
        self.bat_SoC = bat_SoC
