"""The W&B login check finds the host W&B is configured for, or either default host.

wandb 0.31.0 on the lab defaults to api.forge.coreweave.com, where older clients used
api.wandb.ai, so a login to either default host counts when nothing configures a host.
A configured host, from WANDB_BASE_URL or a W&B settings file, is the only one that counts.
Nothing here imports wandb, reads the real ~/.netrc or prints anything.

Run: python tests/test_pipeline_wandb_host.py
"""
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.tracking import wandb_hosts, wandb_logged_in  # noqa: E402

_CLEARED = ('WANDB_API_KEY', 'WANDB_BASE_URL', 'WANDB_CONFIG_DIR')


@contextlib.contextmanager
def _home(netrc_text=None, settings_text=None, env=None):
    """A temp HOME and working directory with an optional netrc and global settings file."""
    with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {'HOME': home}):
        for name in _CLEARED:
            os.environ.pop(name, None)
        os.environ.update(env or {})
        if netrc_text is not None:
            Path(home, '.netrc').write_text(netrc_text, encoding='utf-8')
        if settings_text is not None:
            Path(home, '.config', 'wandb').mkdir(parents=True)
            Path(home, '.config', 'wandb', 'settings').write_text(settings_text, encoding='utf-8')
        before = os.getcwd()
        os.chdir(home)
        try:
            yield Path(home)
        finally:
            os.chdir(before)


def _quiet(call):
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
        value = call()
    assert captured.getvalue() == ''
    return value


def test_either_default_host_counts_when_nothing_is_configured():
    for host in ('api.wandb.ai', 'api.forge.coreweave.com'):
        with _home(f'machine {host} login u password PW-SENTINEL\n'):
            assert wandb_hosts() == ('api.wandb.ai', 'api.forge.coreweave.com')
            assert _quiet(wandb_logged_in) is True, host
    with _home('machine example.com login u password PW-SENTINEL\n'):
        assert _quiet(wandb_logged_in) is False


def test_the_environment_url_names_the_only_host():
    env = {'WANDB_BASE_URL': 'https://wandb.example.org/'}
    with _home('machine api.forge.coreweave.com login u password PW-SENTINEL\n', env=env):
        assert wandb_hosts() == ('wandb.example.org',)
        assert _quiet(wandb_logged_in) is False
    with _home('machine wandb.example.org login u password PW-SENTINEL\n', env=env):
        assert _quiet(wandb_logged_in) is True


def test_the_global_settings_file_names_the_host():
    settings = '[default]\nbase_url = https://wandb.example.org\n'
    with _home('machine wandb.example.org login u password PW-SENTINEL\n', settings_text=settings):
        assert wandb_hosts() == ('wandb.example.org',)
        assert _quiet(wandb_logged_in) is True
    with _home('machine api.wandb.ai login u password PW-SENTINEL\n', settings_text=settings):
        assert _quiet(wandb_logged_in) is False


def test_the_environment_url_wins_over_the_settings_file():
    settings = '[default]\nbase_url = https://from-settings.example.org\n'
    with _home(settings_text=settings, env={'WANDB_BASE_URL': 'https://from-env.example.org'}):
        assert wandb_hosts() == ('from-env.example.org',)


def test_a_broken_settings_file_falls_back_to_the_defaults():
    with _home(settings_text='not an ini file [[[\n'):
        assert wandb_hosts() == ('api.wandb.ai', 'api.forge.coreweave.com')


def test_the_check_never_imports_wandb():
    saved = sys.modules.pop('wandb', None)
    try:
        with _home('machine api.forge.coreweave.com login u password PW-SENTINEL\n'):
            assert _quiet(wandb_logged_in) is True
        assert 'wandb' not in sys.modules
    finally:
        if saved is not None:
            sys.modules['wandb'] = saved


if __name__ == '__main__':
    from tests._harness import run_module_tests
    sys.exit(run_module_tests(globals()))
