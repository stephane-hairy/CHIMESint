"""
Compact, comparable fingerprints of a CHIMES run.

Shared by the generator (`generate_golden.py`) and the regression test
(`test_golden.py`) so both sides can never drift apart.

See SPEC-0 in SPEC-REMEDIATION.md.
"""
import numpy as np

# Number of significant decimals kept in the fingerprint. Loose enough to absorb
# cross-platform BLAS noise, tight enough that a real change in the maths shows up.
NDIGITS = 10

# Models whose trajectories are not reproducible run-to-run even under a fixed
# seed. For those, only structural entries (`shape`, `n_nonfinite`) are compared.
# Populated by `generate_golden.py --check-determinism`.
NONDETERMINISTIC = set()

# Entries compared only when the model is deterministic.
VALUE_KEYS = ('first', 'last', 'mean', 'std')

SEED = 0


def _round(x):
    """Round to NDIGITS decimals, turning non-finite values into a JSON-safe marker."""
    a = np.asarray(x, dtype=float)
    with np.errstate(all='ignore'):
        out = np.where(np.isfinite(a), np.round(a, NDIGITS), np.nan)
    if out.ndim == 0:
        v = float(out)
        return None if np.isnan(v) else v
    return [None if np.isnan(v) else float(v) for v in out.ravel()]


def fingerprint(hub):
    """Return a JSON-serialisable fingerprint of every time-varying field of `hub`."""
    R = hub.get_dfields()
    keys = sorted(set(hub.dmisc['dfunc_order']['differential'])
                  | set(hub.dmisc['dfunc_order']['statevar']))
    out = {}
    for k in keys:
        v = np.asarray(R[k]['value'], dtype=float)
        flat = v.reshape(v.shape[0], -1) if v.ndim else v.reshape(1, -1)
        finite = v[np.isfinite(v)]
        out[k] = {
            'shape': list(v.shape),
            'n_nonfinite': int(v.size - finite.size),
            'first': _round(flat[0]),
            'last': _round(flat[-1]),
            'mean': _round(finite.mean()) if finite.size else None,
            'std': _round(finite.std()) if finite.size else None,
        }
    return out


def available_models():
    """Names of every model exposed by the library.

    `get_available_models(Return=True)` hands back a DataFrame; iterating a column
    yields its *values*, so the index has to be taken explicitly.
    """
    import chimes as chm
    return sorted(chm.get_available_models(Return=True)['Short Documentation'].keys())


def run_case(model, preset=None):
    """Run one (model, preset) case under a fixed seed and return its fingerprint."""
    import chimes as chm
    np.random.seed(SEED)
    hub = chm.Hub(model, preset=preset, verb=False)
    hub.run(verb=False)
    return fingerprint(hub)


def case_id(model, preset):
    return f'{model}::{preset}' if preset else f'{model}::__default__'


def compare(expected, got, model_is_deterministic=True):
    """Return a list of human-readable differences between two fingerprints."""
    diffs = []
    for key in sorted(set(expected) | set(got)):
        if key not in expected:
            diffs.append(f'    + field {key!r} appeared')
            continue
        if key not in got:
            diffs.append(f'    - field {key!r} disappeared')
            continue
        exp, obs = expected[key], got[key]
        for entry in ('shape', 'n_nonfinite'):
            if exp[entry] != obs[entry]:
                diffs.append(f'    {key}.{entry}: {exp[entry]} -> {obs[entry]}')
        if not model_is_deterministic:
            continue
        for entry in VALUE_KEYS:
            d = _describe(exp[entry], obs[entry])
            if d:
                diffs.append(f'    {key}.{entry}: {d}')
    return diffs


def _describe(exp, obs):
    """Describe the gap between two fingerprint entries, or '' when they agree."""
    if exp is None and obs is None:
        return ''
    if exp is None or obs is None:
        return f'{exp} -> {obs}'
    e = np.asarray([np.nan if x is None else x for x in np.atleast_1d(exp)], dtype=float)
    o = np.asarray([np.nan if x is None else x for x in np.atleast_1d(obs)], dtype=float)
    if e.shape != o.shape:
        return f'shape {e.shape} -> {o.shape}'
    if np.array_equal(np.isnan(e), np.isnan(o)) and np.allclose(
            e[~np.isnan(e)], o[~np.isnan(o)], rtol=1e-9, atol=0.0):
        return ''
    with np.errstate(all='ignore'):
        rel = np.nanmax(np.abs(o - e) / np.where(np.abs(e) > 0, np.abs(e), 1.0))
    return f'max relative change {rel:.3e}'
