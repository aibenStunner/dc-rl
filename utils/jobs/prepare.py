"""Prepare a job dataset from a downloaded trace or a generator spec (design 9.2, 9.12, 9.14, 9.15).

Run from ``dc-rl/``::

    $PY -I utils/jobs/prepare.py helios --config <filled adapter config> --raw Earth=<path>/cluster_log.csv ... \\
        --out-dir data/Workload
    $PY -I utils/jobs/prepare.py generator --spec data/Jobs/generator_example.yaml --out-dir data/Workload

The generator spec must lie inside dc-rl. Each subcommand writes the manifest, the training portion and the held-out
portion, refuses to overwrite any of them, and prints the held-out file name once, for ``traces.heldout``. Exit 0 on
success, 1 on a refusal, 2 on a usage error.
"""
import argparse
import hashlib
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from utils.jobs.generator import (GENERATOR_VERSION, YEAR_S, generate_portion, load_spec,  # noqa: E402
                                  training_report)
from utils.jobs.helios import (ADAPTER_VERSION, DROP_RULES, HELIOS_LICENCE, HELIOS_URL,  # noqa: E402
                               RUNTIME_RULE, load_helios_config, read_helios)
from utils.jobs.portions import split_whole_weeks, write_dataset  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _raw_logs(pairs) -> dict[str, Path]:
    raw = {}
    for pair in pairs:
        cluster, sep, path = pair.partition('=')
        if not (sep and cluster and path):
            raise ValueError(f'--raw takes CLUSTER=PATH, not {pair!r}')
        if cluster in raw:
            raise ValueError(f'--raw names cluster {cluster!r} twice')
        raw[cluster] = Path(path)
    return raw


def _helios(args, out) -> int:
    cfg = load_helios_config(args.config)
    raw = _raw_logs(args.raw)
    table, drops = read_helios(raw, cfg)
    train, heldout, facts = split_whole_weeks(table, heldout_weeks=cfg.heldout_weeks)
    provenance = {
        'url': HELIOS_URL, 'licence': HELIOS_LICENCE,
        'raw_sha256': {cluster: _sha256(path) for cluster, path in sorted(raw.items())},
        'adapter': 'helios', 'adapter_version': ADAPTER_VERSION, 'timestamps': cfg.timestamps,
        'week_anchor': table.attrs['week_anchor'],
        'split': {'weeks': facts['weeks'], 'training_weeks': facts['training_weeks'],
                  'test_weeks': facts['test_weeks']},
        'drop_rules': dict(DROP_RULES), 'runtime_rule': RUNTIME_RULE}
    fields = {'dataset_id': cfg.dataset_id, 'kind': 'trace', 'provenance': provenance,
              'rules': [rule.as_record() for rule in cfg.rules],
              'trace_units': {'gpu': float(sum(cfg.clusters.values()))},
              'utc_offset_hours': float(cfg.utc_offset_hours), 'drops': drops,
              'training_length_s': facts['training_length_s'], 'heldout_length_s': facts['heldout_length_s']}
    write_dataset(train, heldout, fields, Path(args.out_dir), out=out)
    return 0


def _generator(args, out) -> int:
    path = Path(args.spec).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'the spec must lie inside dc-rl ({ROOT}), where runs hash it; {path} does not')
    spec = load_spec(path)
    train_stream, heldout_stream = np.random.SeedSequence(spec.seed).spawn(2)      # 0: training, 1: held-out
    train = generate_portion(spec, np.random.default_rng(train_stream))
    heldout = generate_portion(spec, np.random.default_rng(heldout_stream))
    provenance = {'adapter': 'generator', 'adapter_version': GENERATOR_VERSION,
                  'spec_file': path.relative_to(ROOT).as_posix(), 'spec_sha256': _sha256(path), 'seed': spec.seed}
    rules = [{'name': name, 'type': t.job_type, 'pool': t.pool, 'priority_class': t.priority_class,
              'deferrable': t.deferrable, 'max_delay_s': t.delay_s, 'share': t.share}
             for name, t in sorted(spec.types.items())]
    fields = {'dataset_id': spec.dataset_id, 'kind': 'generator', 'provenance': provenance, 'rules': rules,
              'trace_units': dict(spec.pools), 'utc_offset_hours': None, 'drops': {},
              'training_length_s': YEAR_S, 'heldout_length_s': YEAR_S}
    write_dataset(train, heldout, fields, Path(args.out_dir), out=out)
    for line in training_report(spec, train, YEAR_S):
        out(line)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='prepare.py', description='Prepare a job dataset from a downloaded trace.')
    commands = parser.add_subparsers(dest='command', required=True)
    helios = commands.add_parser('helios', help='the Helios cluster trace (SC 21)')
    helios.add_argument('--config', required=True, help='a filled copy of data/Jobs/helios_adapter_template.yaml')
    helios.add_argument('--raw', required=True, action='append', metavar='CLUSTER=PATH',
                        help="one cluster's cluster_log.csv; repeat for each configured cluster")
    helios.add_argument('--out-dir', required=True, help='where the three files go, usually data/Workload')
    generator = commands.add_parser('generator', help='two 365-day portions from a job-type generator spec')
    generator.add_argument('--spec', required=True, help='a generator spec inside dc-rl, such as '
                                                          'data/Jobs/generator_example.yaml')
    generator.add_argument('--out-dir', required=True, help='where the three files go, usually data/Workload')
    args = parser.parse_args(argv)
    try:
        return (_helios if args.command == 'helios' else _generator)(args, print)
    except (ValueError, OSError) as exc:                 # JobTableError is a ValueError
        print(f'prepare: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
