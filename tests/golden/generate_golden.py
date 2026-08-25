"""
Generate the golden-master fingerprints used by `test_golden.py`.

Run this ONLY on an explicit decision -- regenerating hides regressions.
The expected workflow is described in SPEC-0 of SPEC-REMEDIATION.md:

    1. generate on unmodified code, in a dedicated commit
    2. change the code, run `pytest -m golden`, explain every reported drift
    3. regenerate in a separate commit named `chore(golden): regenerate after SPEC-N`

Usage
-----
    python tests/golden/generate_golden.py                     # write golden.json
    python tests/golden/generate_golden.py --check-determinism  # find unstable models
    python tests/golden/generate_golden.py --only GK Lorenz_Attractor
"""
import argparse
import json
import os
import sys
import time
import warnings

import matplotlib

matplotlib.use('Agg')
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from tests.golden import _fingerprint as fp  # noqa: E402

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), 'golden.json')


def enumerate_cases(only=None):
    """Yield every (model, preset) pair to fingerprint, presets included."""
    import chimes as chm
    models = fp.available_models()
    if only:
        missing = set(only) - set(models)
        if missing:
            raise SystemExit(f'unknown model(s): {sorted(missing)}')
        models = [m for m in models if m in only]
    for model in models:
        yield model, None
        for preset in sorted(chm.Hub(model, verb=False).dmodel.get('presets', {})):
            yield model, preset


def build(only=None):
    """Fingerprint every case; return (cases, failures)."""
    cases, failures = {}, {}
    for model, preset in enumerate_cases(only):
        cid = fp.case_id(model, preset)
        t0 = time.time()
        try:
            cases[cid] = fp.run_case(model, preset)
            print(f'  {cid:<52} ok   ({time.time() - t0:5.2f}s)')
        except Exception as err:                                  # noqa: BLE001
            failures[cid] = f'{type(err).__name__}: {err}'
            print(f'  {cid:<52} FAIL {failures[cid][:70]}')
    return cases, failures


def load_previous():
    """Read the reference already on disk, or an empty one."""
    if not os.path.exists(GOLDEN_PATH):
        return {'cases': {}, 'failures': {}}
    with open(GOLDEN_PATH) as f:
        payload = json.load(f)
    payload.setdefault('cases', {})
    payload.setdefault('failures', {})
    return payload


def merge(previous, cases, failures):
    """Fold a partial run into the reference already on disk.

    A `--only` run visits a subset of the cases. Writing its result as-is
    would erase every model it did not visit, and the next full run would come
    back green by amnesia rather than by agreement. Only the cases actually
    replayed are replaced, and a case is free to move between `cases` and
    `failures` in either direction -- that is how a fixed model gets recorded.
    """
    touched = set(cases) | set(failures)
    merged_cases = {k: v for k, v in previous.get('cases', {}).items() if k not in touched}
    merged_failures = {k: v for k, v in previous.get('failures', {}).items() if k not in touched}
    merged_cases.update(cases)
    merged_failures.update(failures)
    return merged_cases, merged_failures


def check_determinism(only=None):
    """Run every case twice and report those whose fingerprints differ."""
    unstable = []
    for model, preset in enumerate_cases(only):
        cid = fp.case_id(model, preset)
        try:
            a = fp.run_case(model, preset)
            b = fp.run_case(model, preset)
        except Exception as err:                                  # noqa: BLE001
            print(f'  {cid:<52} SKIP {type(err).__name__}')
            continue
        diffs = fp.compare(a, b)
        flag = 'UNSTABLE' if diffs else 'stable'
        print(f'  {cid:<52} {flag}')
        if diffs:
            unstable.append(model)
            for d in diffs[:3]:
                print(d)
    print('\nNONDETERMINISTIC = ' + repr(sorted(set(unstable))))
    return sorted(set(unstable))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check-determinism', action='store_true')
    ap.add_argument('--only', nargs='*', default=None)
    args = ap.parse_args()

    if args.check_determinism:
        check_determinism(args.only)
        return

    print('Generating golden fingerprints...')
    cases, failures = build(args.only)

    if args.only:
        previous = load_previous()
        refreshed = len(cases) + len(failures)
        cases, failures = merge(previous, cases, failures)
        print(f'\n--only: {refreshed} case(s) refreshed, '
              f'{len(cases) + len(failures) - refreshed} kept as recorded')

    payload = {
        'format': 1,
        'ndigits': fp.NDIGITS,
        'seed': fp.SEED,
        'nondeterministic': sorted(fp.NONDETERMINISTIC),
        'failures': failures,
        'cases': cases,
    }
    with open(GOLDEN_PATH, 'w') as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    size = os.path.getsize(GOLDEN_PATH) / 1e6
    print(f'\n{len(cases)} cases, {len(failures)} failures -> {GOLDEN_PATH} ({size:.2f} MB)')


if __name__ == '__main__':
    main()
