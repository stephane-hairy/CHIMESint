

"""
This file contains the default fields (units, dimension, symbol...) for all
common parameters / variables that can be used by any model.

It can be used a common database where all default fields attached to each
parameter / variable are stored

Users can decide to replace some fields when they define their model, but all
fields which are not explicitly described by the user / modeller in the model
will be taken from this default database

----
This file contains :
    _DFIELDS the big dictionnary with basic information on
        * Variables
        * Parameters
        * Numerical parameters

    _DALLOWED_FIELDS : Contains all the restrictions on each field for each
    element in _DFIELD
    _DEFAULTFIELDS : The value that will be added if none are

    __DOTHECHECK Flag to check or not the dictionnary
    __FILLDEFAULTVALUES Flag to fill the defaultfields
"""
import warnings

import numpy as np
from .._config import config

from .fields_library import ADDITIONAL_FIELDS

# #############################################################################
# #############################################################################
#                   Library (new formalism)
# #############################################################################

############################################################
# DANGER ZONE DO NOT MODIFY IF YOU ARE NOT SURE ############
_LIBRARY = {
    'Numerical': {
        # TIME GESTION ##############################################
        'Tsim': {
            'value': 100,
            'units': 'y',
            'definition': 'Total simulated time',
        },
        'Tini': {
            'value': 0,
            'definition': 'Initial time for simulations',
            'units': 'y',
        },
        'dt': {
            'value': 0.1,
            'units': 'y',
            'definition': 'solver timestep',
        },

        # You should not modify this here, use preset or setdfields ##
        'nx': {
            'value': 1,
            'list': [''],
            'units': '',
            'definition': 'Number of system in parrallel',
            'eqtype': 'size',
        },
        'nr': {
            'value': 1,
            'list': [''],
            'units': '',
            'definition': 'Number of regions interconnected',
            'eqtype': 'size',
        },
        'Nprod': {
            'value': 1,
            'units': '',
            'list': ['MONO'],
            'definition': 'Name of productive sectors',
            'eqtype': 'size',
        },

        '__ONE__': {
            'value': 1,
            'units': '',
            'definition': 'value by default for monosectorial field',
            'list': ['']
        },
        'time': {
            'initial': 0.,
            'func': lambda dt=0: 1.,
            'definition': 'Time vector',
            'com': 'dt/dt=1, time as ODE',
            'units': 'y',
            'eqtype': 'differential',
        },
        'nt': {
            'func': lambda Tsim=0, dt=1: int(Tsim / dt),
            'units': '',
            'definition': 'Number of timestep',
            'com': 'Constant dt',
            'eqtype': 'parameter',
        },


    },
}
# END OF DANGER ZONE #######################################
############################################################

for k, v in ADDITIONAL_FIELDS.items():
    _LIBRARY[k] = v


# #############################################################################
# #############################################################################
#                   FIELDS OF FIELDS AND EXPECTED VALUES
# #############################################################################

# ------------------------------------
# Derive new _DFIELDS from _LIBRARY
__LKLIB = [dict.fromkeys(v0.keys(), k0) for k0, v0 in _LIBRARY.items()]
for ii, dd in enumerate(__LKLIB[1:]):
    __LKLIB[0].update(dd)
_DFIELDS = {
    k0: dict(_LIBRARY[v0][k0]) for k0, v0 in __LKLIB[0].items()
}
for k0, v0 in __LKLIB[0].items():
    _DFIELDS[k0]['group'] = v0


__DEFAULTFIELDS = {
    'value': {
        'default': None,
        'type': (int, float, np.int_, np.float64, np.ndarray, list),
        'allowed': None,
    },
    'definition': {
        'default': '',
        'type': str,
        'allowed': None,
    },
    'com': {
        'default': '',
        'type': str,
        'allowed': None,
    },
    'units': {
        'default': 'undefined',
        'type': str,
        'allowed': [
            'Units',
            'y',       # Time
            '$',       # Money
            'C',       # Carbon Concentration
            'Tc',      # Temperature (Celsius)
            'Humans',  # Population
            'W',       # Energy
            'L',       # Length
            '',        # Dimensionless
        ],
    },
    'minmax': {
        'default': [0, 1],
        'type': list,
        'allowed': None
    },
    'symbol': {
        'default': '',
        'type': str,
        'allowed': None,
    },
    'group': {
        'default': '',
        'type': str,
        'allowed': None,
    },
    'multisect': {
        'default': '',
        'type': str,
        'allowed': None,
    },
    'size': {
        'default': ['__ONE__', '__ONE__'],
        'type': list,
        'allowed': None
    }
}


def _complete_DFIELDS(
    dfields=_DFIELDS,
    default_fields=__DEFAULTFIELDS,
    complete=True,
    check=True,
):
    """ Complete dfields from default"""

    # --------------------
    # Make sure the default is allowed.
    # Guarded: this function runs once per model load, and an unguarded append
    # grew `allowed` without bound.
    for k0, v0 in default_fields.items():
        if v0.get('allowed') is not None and v0['default'] not in v0['allowed']:
            default_fields[k0]['allowed'].append(v0['default'])

    # --------------
    # run loop
    dfail = {}
    for k0, v0 in dfields.items():
        for k1, v1 in default_fields.items():

            # ---------
            # complete
            if complete and v0.get(k1) is None:
                # set symbol to key if not defined
                if k1 == 'symbol':
                    dfields[k0][k1] = str('$' + k0 + '$') if '$' not in k0 else k0
                else:
                    dfields[k0][k1] = default_fields[k1]['default']

            # ---------
            # check
            if check and v0.get(k1) is not None:
                problem = _check_entry(k1, v0[k1], default_fields[k1])
                if problem is not None:
                    dfail.setdefault(k0, []).append(problem)

    # --------------
    # Report every offending field at once, so one load surfaces all of them.
    if dfail:
        _report(dfail)

    return dfields


def _check_entry(key, value, spec):
    """Return a human-readable problem for one (field, key) pair, or None."""
    expected = spec['type'] if isinstance(spec['type'], tuple) else (spec['type'],)
    if type(value) not in expected:
        names = ', '.join(t.__name__ for t in expected)
        return (f"{key}={value!r} has type {type(value).__name__}, expected one of "
                f"({names}).")

    allowed = spec.get('allowed')
    if allowed is None:
        return None

    if key == 'units':
        bad = _bad_unit_token(value, allowed)
        if bad is None:
            return None
        return (
            f"declares units {value!r}.\n"
            f"    {bad}\n"
            f"    Allowed base units: {', '.join(repr(u) for u in allowed)}.\n"
            f"    Syntax: base units joined by '.', exponents as 'y^{{-1}}'. "
            f"Example: '$.Humans^{{-1}}.y^{{-1}}'.")

    if value not in allowed:
        return f"{key}={value!r} is not allowed. Allowed: {allowed}."
    return None


def _bad_unit_token(units, allowed):
    """Describe the first malformed token of a units string, or None if it is sound."""
    for token in (units.split('.') if '.' in units else [units]):
        if '^{' not in token:
            if token not in allowed:
                return f"{token!r} is not an allowed base unit."
            continue
        if not token.endswith('}'):
            return f"{token!r} opens an exponent with '^{{' but never closes it."
        base, exponent = token.split('^{')
        if base not in allowed:
            return f"{base!r} is not an allowed base unit."
        if not all(e.strip('-').isdigit() for e in exponent[:-1].split('.')):
            return f"{token!r} has a non-integer exponent."
    return None


def _report(dfail):
    """Raise, warn or stay silent, depending on the `_CHECK_FIELDS` setting."""
    mode = config.get_current('_CHECK_FIELDS')
    if mode == 'off':
        return
    lines = [f"  - Field {field!r} {problem}"
             for field, problems in sorted(dfail.items()) for problem in problems]
    msg = ("The following field declarations are not valid:\n" + "\n".join(lines)
           + "\n(set config _CHECK_FIELDS to 'warn' or 'off' to downgrade this check)")
    if mode == 'warn':
        warnings.warn(msg, UserWarning, stacklevel=2)
        return
    raise Exception(msg)


_DEFAULT_SIZE = __DEFAULTFIELDS['size']['default']


def _normalize_sizes(dfields, default_size=_DEFAULT_SIZE):
    """Bring every field's ``size`` to the two sectoral axes the engine allocates.

    A field array has shape ``(nt, nx, nr, d1, d2)``: ``size`` names the two
    sectoral axes ``d1`` and ``d2``. Declarations are completed, never replaced --
    an explicit ``['Nprod', 'Nprod']`` is a coupling matrix and must stay one.
    """
    for key, spec in dfields.items():
        size = list(spec.get('size') or [])
        if len(size) == 0:
            spec['size'] = list(default_size)
        elif len(size) == 1:
            spec['size'] = [size[0], default_size[1]]
        elif len(size) == 2:
            spec['size'] = size
        else:
            raise ValueError(
                f"Field {key!r}: 'size' must have at most 2 entries, got {size!r}. "
                f"CHIMES allocates exactly two sectoral axes.")
    return dfields


_DFIELDS = _normalize_sizes(_complete_DFIELDS(_DFIELDS))
