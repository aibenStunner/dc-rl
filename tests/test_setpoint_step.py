"""The cooling_plant.setpoint_step switch: 'escalating' (default, upstream's run-length scaling)
or 'fixed' (every action moves the setpoint by exactly its own delta).

The last test is slow: it plays four January months on the pipeline simulators, a rule and a
noop month under each setting, and checks that the two settings give the same month to the byte.
"""
import contextlib
import copy
import csv
import io
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests._harness import run_module_tests
import envs.sourced_cooling_plant as scp
import utils.make_envs_pyenv as make_envs_pyenv
from sustaindc_env import EnvConfig
from utils.make_envs_pyenv import make_dc_pyeplus_env
from harl.envs.sustaindc.fixed_month_validation import ValidationCase, validate_fixed_months
from harl.envs.sustaindc.pipeline_env import PIPELINE_AGENTS
from pipeline.config import load_pipeline_config, pipeline_env_args

CFG = load_pipeline_config(ROOT / 'harl/configs/pipeline/thesis.yaml')


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _expect(exc_type, fragment, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        assert fragment in str(exc), str(exc)
    else:
        raise AssertionError(f'expected {exc_type.__name__} containing {fragment!r}')


def _env(setpoint_step=None):
    env, _ = make_dc_pyeplus_env(
        dc_config_file='dc_config.json', location='QC',
        datacenter_capacity_mw=1.0, facility_sizing_mode='scaling',
        cooling_plant=None if setpoint_step is None else {'setpoint_step': setpoint_step},
    )
    env.reset()
    env.set_ambient_temp(20.0, 20.0)
    return env


def _press(env, actions):
    out = []
    for action in actions:
        env.set_shifted_wklds(0.5)
        env.step(action)
        out.append((env.info['dc_crac_setpoint'], env.info['dc_constraint_violation']))
    return out


def _real_power_kw(env, action, utilization):
    env.set_shifted_wklds(utilization)
    env.step(action)
    return env.info['dc_total_power_kW']


def _month(env_args):
    with tempfile.TemporaryDirectory() as tmp, _quiet():
        result = validate_fixed_months(env_args=env_args, actors=[], recurrent_n=1, rnn_hidden_size=64,
                                       seed=102, event=1, output_dir=Path(tmp),
                                       cases=(ValidationCase('winter', 0),))
        csv_bytes = (Path(tmp) / 'event-1-winter.csv').read_bytes()
    (month,) = result.cases
    return month, csv_bytes


def test_resolver_defaults_to_escalating_and_refuses_other_values():
    assert scp.SETPOINT_STEP_MODES == ('escalating', 'fixed')
    assert scp.COOLING_PLANT_DEFAULTS['setpoint_step'] == 'escalating'
    assert scp.resolve_cooling_plant(None)['setpoint_step'] == 'escalating'
    assert scp.resolve_cooling_plant({'model': 'sourced'})['setpoint_step'] == 'escalating'  # an old block
    assert scp.resolve_cooling_plant({'setpoint_step': 'fixed'})['setpoint_step'] == 'fixed'
    for bad in ('Fixed', '', None, 1, True, ['fixed'], 'linear'):
        _expect(ValueError, 'cooling_plant.setpoint_step', scp.resolve_cooling_plant, {'setpoint_step': bad})
    assert EnvConfig({})['cooling_plant']['setpoint_step'] == 'escalating'
    merged = EnvConfig({'cooling_plant': {'setpoint_step': 'fixed'}})['cooling_plant']
    assert merged['setpoint_step'] == 'fixed' and merged['heat_rejection'] == 'dry_cooler'


def test_the_gym_refuses_an_unknown_setpoint_step_past_the_resolver():
    real = make_envs_pyenv.resolve_cooling_plant
    with mock.patch.object(make_envs_pyenv, 'resolve_cooling_plant',
                           lambda block: {**real(block), 'setpoint_step': 'linear'}):
        _expect(ValueError, 'setpoint_step', _env)


def test_the_gym_accepts_exactly_the_resolvers_modes():
    # One list of modes: a mode added to SETPOINT_STEP_MODES is accepted by the gym too, not refused past the resolver.
    with mock.patch.object(scp, 'SETPOINT_STEP_MODES', (*scp.SETPOINT_STEP_MODES, 'stepped')), _quiet():
        env = _env('stepped')
    assert env.setpoint_step == 'stepped'


def test_fixed_moves_exactly_one_degree_on_repeated_up_presses():
    env = _env('fixed')
    assert _press(env, [0, 0, 0]) == [(17, 0.0), (16, 0.0), (15, 0.0)]
    assert _press(env, [2] * 6) == [(16, 0.0), (17, 0.0), (18, 0.0), (19, 0.0), (20, 0.0), (21, 0.0)]
    assert env.action_scaling_factor == 1
    assert _press(env, [2, 2]) == [(21.6, 1.0), (21.6, 1.0)]    # requested 22, then 22.6: clamped and counted
    assert _press(env, [0]) == [(20.6, 0.0)]


def test_escalating_default_is_unchanged():
    env = _env()
    assert _press(env, [0, 0, 0, 0]) == [(17, 0.0), (16, 0.0), (15, 0.0), (15, 1.0)]   # downs never escalate
    assert _press(env, [2] * 6) == [(16, 0.0), (17, 0.0), (18, 0.0), (20, 0.0), (21.6, 1.0), (21.6, 1.0)]


def test_peek_equals_the_step_under_fixed():
    peeked, real = _env('fixed'), _env('fixed')
    for step in range(8):                      # six ups would escalate under the default
        utilization = 0.3 + 0.05 * step
        assert peeked.peek_total_power_kw(2, utilization) == _real_power_kw(real, 2, utilization), step
        peeked.set_shifted_wklds(utilization)
        peeked.step(2)


def test_rule_and_noop_months_are_identical_under_both_setpoint_steps():
    for mode in ('rule', 'noop'):
        args = pipeline_env_args(CFG, learners=[], partners=dict.fromkeys(PIPELINE_AGENTS, mode),
                                 workload_file=CFG.traces.train, smoke=False)
        fixed = copy.deepcopy(args)
        fixed['cooling_plant']['setpoint_step'] = 'fixed'
        escalating_month, escalating_csv = _month(args)
        fixed_month, fixed_csv = _month(fixed)
        assert fixed_month['summary'] == escalating_month['summary'], mode
        assert fixed_csv == escalating_csv, mode            # the trace CSV bytes
        setpoints = [float(row['thermal/dc_crac_setpoint'])
                     for row in csv.DictReader(io.StringIO(fixed_csv.decode()))]
        assert setpoints[:4] == ([17.0, 16.0, 15.0, 15.0] if mode == 'rule' else [18.0] * 4)
        assert fixed_month['summary']['episode/tariff/cost/total_c'] > 0.0


if __name__ == '__main__':
    sys.exit(1 if run_module_tests(globals()) else 0)
