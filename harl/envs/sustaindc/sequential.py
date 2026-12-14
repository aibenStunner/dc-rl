"""Sequential battery observation helpers for SustainDC runners."""
from sustaindc_env import EnvConfig


def sequential_battery_index(env_args):
    """Return agent_bat's index when it decides after workload/cooling, else None.

    With battery.observation_timing 'current', runners call begin_step with the
    earlier agents' actions and give agent_bat the returned decision observation.
    A lockstep configuration trains the workload agent alone by default: the
    lockstep environment dispatches its frozen battery itself, so runners see no
    agent_bat. ``lockstep.learn_cooling: true`` trains the cooling agent alone
    the same way. With ``lockstep.learn_battery: true`` the battery learns too,
    and the lockstep environment always decides it after the workload. With both
    switches true the workload, cooling and battery agents all learn, and the
    battery decides third, after the workload and the cooling.

    A ``pipeline_lockstep`` block names its learners, a subsequence of the three
    agents in simulator order. The battery's index is its place among them, or
    None when it does not learn, since the pipeline environment then dispatches
    its partner itself. A block that sits beside a ``lockstep`` block is refused.
    """
    if 'pipeline_lockstep' in env_args:
        from harl.envs.sustaindc.pipeline_env import validate_pipeline_block
        learners = validate_pipeline_block(env_args).learners
        return learners.index('agent_bat') if 'agent_bat' in learners else None
    if 'lockstep' in env_args:
        from harl.envs.sustaindc.lockstep import learns_battery
        if not learns_battery(env_args['lockstep']):
            return None
        agents = list(env_args.get('agents') or [])
        if 'agent_bat' not in agents:
            raise ValueError("lockstep.learn_battery needs 'agent_bat' in agents")
        return agents.index('agent_bat')
    config = EnvConfig(env_args)
    if config['battery']['observation_timing'] != 'current':
        return None
    return list(config['agents']).index('agent_bat')
