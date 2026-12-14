.. _water_cooled_plant_ref:

==============================
Water-Cooled Plant Switch
==============================

``cooling_plant.heat_rejection`` chooses how the sourced chilled-water plant rejects its heat. The default, ``dry_cooler``, is the air-cooled plant of ``envs/sourced_cooling_plant.py`` and is byte-identical to the plant before the switch. ``cooling_tower`` is a water-cooled plant with an open cooling tower, in ``envs/water_cooled_plant.py``. It reports the water the tower evaporates, so a run can read its cooling water use and its water use effectiveness (WUE). Nothing about the switch touches a pipeline run unless the environment yaml sets it: the shipped ``sustaindc_pipeline.yaml`` leaves ``heat_rejection`` at ``dry_cooler``.

Configuration
-------------

.. code-block:: yaml

   cooling_plant:
     model: sourced
     sizing_hvac: plant
     heat_rejection: cooling_tower   # dry_cooler (default) or cooling_tower
     cycles_of_concentration: 3.0    # cooling_tower only, sets the blowdown

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Key
     - Default
     - Meaning and rules
   * - ``cooling_plant.heat_rejection``
     - ``dry_cooler``
     - ``dry_cooler`` or ``cooling_tower``. Any other value is refused. ``cooling_tower`` needs ``cooling_plant.model: sourced``, because the legacy plant has no water-cooled variant and keeps reporting 0 water. It also needs a location with a sourced design wet bulb, which only Montreal has: any other location is refused when the environment is built.
   * - ``cooling_plant.cycles_of_concentration``
     - ``3.0``
     - The tower's cycles of concentration, which set the blowdown. A finite number of at least 2.0, and not a boolean. It is read in every mode and used only by ``cooling_tower``. 3 is the EnergyPlus default and lies inside FEMP's 2 to 4.

The two keys are resolved by ``resolve_cooling_plant`` in ``envs/sourced_cooling_plant.py``, which refuses an unknown ``cooling_plant`` key. The other keys of the block, ``model``, ``sizing_hvac``, ``server_airflow``, ``crah_fan_w_per_cfm`` and ``dry_cooler_fan_basis``, work as they do for the air-cooled plant. The default is pinned by ``test_default_plant_is_byte_identical`` in ``tests/test_water_cooled_plant.py``, which compares every ``info`` key of every step of a default January and ten July days with a copy recorded from the code before the switch.

What the tower plant is
-----------------------

Only heat rejection differs from the air-cooled plant. The CRAH fan, the chilled-water loop and pump, the chiller count rule, the part-load limits and the economizer effectiveness are the air-cooled plant's own functions and constants.

.. code-block:: text

   IT heat + CRAH fan heat -> CRAH coil -> chilled water
   chilled water -> plate heat exchanger / tower economizer (series, upstream) -> chillers
   chillers' condensers -> constant-volume condenser pumps -> open cooling tower

Every value below has a row in ``reports/2026-12-12-water-cooled-plant-sources.md`` in the thesis repository, one level above dc-rl. That report has 50 rows: 32 are sourced, 15 are CHOICE rows, and 3 are UNVERIFIED. The row numbers in the module's comments are the rows of that report.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Part
     - What the plant does
   * - Chillers
     - Water-cooled centrifugal chillers, at least two and none over 800 tons, sized at the EPW maximum wet bulb, 26.24 C. Full-load efficiency 0.560 kW/ton, COP 6.280, from ASHRAE 90.1-2019 Table 6.8.1-3 Path A. The capacity, efficiency and part-load curves are the Lord 2010 curves of openstudio-standards, all evaluated on the leaving condenser water temperature, with every input clamped to its stated bounds and never extrapolated.
   * - Tower
     - A 10 F (5.556 K) range at design flow. The design approach is 25.72 - 0.24 WB (F) at the 0.4% evaporation wet bulb, 23.5 C for Montreal, which gives 4.382 K. The approach is held at every wet bulb, so tower leaving water rises with the wet bulb and is not capped. While chillers run it is held at or above 70 F, 21.11 C. The fan is 38.2 gpm per hp on the design condenser flow, with the PNNL-26917 cubic on load over design capacity, floored at 0.2.
   * - Condenser pumps
     - One constant-volume pump per chiller, interlocked with it, at 19 W/gpm on that chiller's share of the design flow. No flow and no pump power while the tower is off.
   * - Economizer
     - A plate heat exchanger and the tower, lumped into one effectiveness against outdoor wet bulb, (56 - 44) / (56 - 35) = 0.5714, from Addendum bu to 90.1-2007. It runs when the tower water, wet bulb plus approach, is colder than the chilled-water return, and it never cools the chilled water below the tower water. Its tower side is on the condenser loop, so it takes the rest of the loop's design flow, pumped at 22 W/gpm. That split is a CHOICE, see the known limits.
   * - Water
     - Makeup is evaporation plus drift plus blowdown. Evaporation is the heat the tower rejects over the latent heat of vaporization, 2429.784 kJ/kg, in litres at 995.603 kg/m3 (both NIST, 30 C). Drift is 0.005% of the circulating condenser flow while the tower runs. Blowdown is evaporation over (cycles - 1), less the drift, and at least zero.

Water in the results
--------------------

The plant result, ``WaterCooledPlantResult``, carries a ``water`` field, a ``WaterUse`` of four values in litres for the interval: ``evaporation_l``, ``drift_l``, ``blowdown_l`` and ``makeup_l``. Beside it are ``tower_fan_w``, ``condenser_pump_w``, ``circulating_gpm``, ``heat_rejected_w``, ``wet_bulb_c``, ``tower_leaving_c`` and ``condenser_leaving_c``. The air-cooled plant's result has no ``water`` field.

The step ``info`` of ``envs/dc_gym.py`` reports:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Key
     - Meaning
   * - ``dc_water_usage``
     - Makeup water in litres for the 15-minute step. It is evaporation plus drift plus blowdown under ``cooling_tower``, and 0 under ``dry_cooler`` and the legacy plant.
   * - ``dc_water_evaporation_l``, ``dc_water_drift_l``, ``dc_water_blowdown_l``
     - The parts of ``dc_water_usage``, in litres. Present under ``cooling_tower`` only.
   * - ``dc_heat_rejected_kW``, ``dc_wet_bulb_temp_c``, ``dc_tower_leaving_water_temp_c``, ``dc_condenser_leaving_water_temp_c``
     - Tower heat and temperatures, under ``cooling_tower`` only.
   * - ``dc_economizer_fan_power_kW``, ``dc_CT_pump_power_kW``
     - Under ``cooling_tower`` these hold the tower fan and the condenser pump.

``water/liters`` in the evaluation summaries is the sum of ``dc_water_usage``. The WUE metric is ``water/wue_l_per_it_kwh`` in ``harl/envs/sustaindc/metrics.py``, shown as ``WUE`` in L/kWh in the Carbon/Water group of the console summary: litres of makeup water per kWh of IT energy, the sum of ``dc_water_usage`` over the sum of IT power times the 0.25 hour interval. It reads 0 for the air-cooled plant. ``tests/test_water_cooled_plant.py`` pins it with ``test_wue_is_litres_per_it_kwh``. The trace CSVs hold the three water parts under ``water/``.

A pipeline report says how the facility is cooled by reading the run's own environment config. It resolves the config's ``cooling_plant`` block with ``resolve_cooling_plant``, the resolver the simulator uses, and prints one of three sentences: the air-cooled one for the sourced plant with ``dry_cooler``, a water-cooled one, which names the winter overstatement of limit 1, for ``cooling_tower``, and a legacy one for the original cooling model, whose water reads 0 because its own estimate is an unsourced placeholder that nothing calls. A config that cannot be resolved stops the report instead of printing a guess.

Known limits
------------

These are stated here so that a result is not read as more than it is.

1. **Winter water is overstated.** Evaporation is all latent: the heat the tower rejects over the latent heat of vaporization, which the spec sets, even when the tower water is below 0 C. In the January check month the tower water averages about minus 4 C. No freeze protection is modelled.
2. **The switch changes the facility's size.** Under ``sizing_hvac: plant`` the lower HVAC power of the tower plant fits more racks into the same capacity target: 235 racks against 217 on the pipeline facility. A bill or a peak of the two plants is therefore not like for like unless the rack count is fixed first.
3. **Free cooling with no exchanger flow.** When every chiller runs, the chillers' shares use the whole design condenser flow, so the exchanger has no flow share. Integrated free cooling is still credited in that case, about 3 to 7 hours a year on the Montreal weather file and at most 0.33 MWh a year. Turning the economizer off whenever every chiller runs would put a step of about 275 kW into HVAC power at the boundary between two and three running chillers, so the behaviour is kept and stated.
4. **The exchanger's flow and pump split is a CHOICE.** Row 50 of the sources report takes the exchanger's flow as the rest of the loop's design flow, pumped at 22 W/gpm, because no source gives a flow for it. The exchanger's pump costs the same whether the economizer carries a sliver or the whole load. In the January check month the condenser pump averages 131 kW, about 61% of the tower plant's HVAC power.
5. **Other simplifications.** The economizer's effectiveness is held constant off-design. In integrated operation the chillers see tower water held at the 21.11 C floor while the exchanger is credited with tower water at wet bulb plus approach. The condenser rise assumes constant flow per running chiller. The Lord part-load curve's condenser range, 31.13 to 36.52 C, is narrower than the temperatures this plant reaches, so below it that curve gives no credit for the lower lift. The module docstring of ``envs/water_cooled_plant.py`` lists them all.

January check month
-------------------

One month, so it shows the size of the effects and nothing more: January, the noop arm, the training trace, the pipeline environment at scenario seed 102, 2,976 steps, run on the lab. The two columns differ in the plant and also in the facility's size, see limit 2.

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Quantity
     - ``dry_cooler``
     - ``cooling_tower``
   * - Bill
     - $245,328.67
     - $260,705.70
   * - Monthly peak
     - 6,861.55 kW
     - 7,145.84 kW
   * - HVAC power, mean
     - 378.55 kW
     - 216.84 kW
   * - IT energy
     - 2,160,899 kWh
     - 2,343,328 kWh
   * - HVAC energy per IT kWh
     - 0.130
     - 0.0688
   * - Makeup water
     - 0 L
     - 5,318,810 L
   * - WUE
     - 0
     - 2.270 L per IT kWh

The tower plant's HVAC power is lower, yet its bill and peak are higher. The two plants differ in physics and also in facility size: the tower facility holds more racks, so it carries more IT load, 2.34 GWh against 2.16 GWh. The like-for-like readings are HVAC energy per IT kWh and water per IT kWh. These figures come from the water-cooled plant's implementation record, and the documentation build does not regenerate them.
