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
