"""Multisectoral behaviour of E-CHIMES.

SPEC-7. This file used to run 111 lines of multisectoral setup and assert
nothing at all: it built a random economy, ran it, drew three figures and
returned. Anything short of an exception passed, including a run that comes
back full of NaN. It also drew that economy from an unseeded `np.random`, so
what it exercised changed at every invocation.

The properties below are the ones a multisectoral core has to satisfy and a
monosectoral one cannot express:

* replicating one sector N times, with no coupling, must reproduce it N times
  exactly -- inter-sector dispersion of 0, not "small";
* the intensive variables of that replicated economy must not depend on N;
* the transaction matrices must close antisymmetrically, since every payment
  is someone else's receipt.
"""
# Built-in
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')

import chimes as chm  # noqa: E402
from chimes.libraries import Operators as O  # noqa: E402, E741

SEED = 20240712
TSIM = 20


def _sector_spread(values):
    """Largest deviation of any sector from the first one, over the whole run."""
    return float(np.nanmax(np.abs(values - values[..., :1, :])))


def _replicated(nsect, tsim=TSIM):
    """N identical, uncoupled Goodwin sectors, built by the model's own helper."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hub = chm.Hub('E-CHIMES', verb=False)
        hub.set_fields(**hub.supplements['generateNgoodwin'](nsect), verb=False)
        hub.set_fields('Tsim', tsim, verb=False)
        hub.run(verb=False)
    return hub


class Test02_Multisectoral:

    @pytest.mark.parametrize('nsect', [2, 5])
    @pytest.mark.parametrize('key', ['employment', 'omega', 'pi', 'Y', 'K', 'p'])
    def test_identical_sectors_stay_identical(self, nsect, key):
        """No coupling, identical initial conditions: the sectors must not
        drift apart at all. Any non-zero spread is a leak between sectors,
        not a rounding artefact -- they run the same arithmetic on the same
        numbers. Measured: 0.000e+00."""
        R = _replicated(nsect).get_dfields()
        values = np.asarray(R[key]['value'])
        assert values.shape[-2] == nsect
        assert np.all(np.isfinite(values))
        assert _sector_spread(values) == 0.0

    @pytest.mark.parametrize('key', ['omega', 'pi', 'g', 'ROC', 'mu', 'employmentAGG'])
    def test_intensive_variables_do_not_depend_on_the_number_of_sectors(self, key):
        """Cutting the same economy into 1, 2 or 5 identical pieces changes
        nothing intensive: shares, growth rates and margins are the same
        trajectory. Measured deviation: 0 at N=2, below 1.1e-14 at N=5."""
        runs = {n: _replicated(n).get_dfields() for n in (1, 2, 5)}
        base = np.asarray(runs[1][key]['value'])[:, 0, 0, 0, 0]
        for nsect in (2, 5):
            values = np.asarray(runs[nsect][key]['value'])
            steps = min(len(base), values.shape[0])
            deviation = np.nanmax(np.abs(values[:steps, 0, 0, :, 0] - base[:steps, None]))
            assert deviation < 1e-12, f'{key} moved by {deviation:.3e} at N={nsect}'

    @pytest.mark.parametrize('matrix', ['MtransactY', 'MtransactI'])
    def test_transaction_matrices_close_antisymmetrically(self, matrix):
        """Summed over the economy, payments and receipts cancel."""
        R = _replicated(5).get_dfields()
        m = np.asarray(R[matrix]['value'])
        residual = float(np.nanmax(np.abs(O.ssum(O.ssum2(m - O.transpose(m))))))
        scale = float(np.nanmax(np.abs(m)))
        assert scale > 1e-6, 'no transactions to close'
        assert residual / scale < 1e-12

    def test_a_random_coupled_economy_runs_and_stays_consistent(self):
        """The wide setup this file already had, made reproducible and checked.

        A random economy exercises paths the hand-built presets do not: dense
        `Gamma` and `Xi`, sector-specific productivity and wages, prices solved
        for a common return on capital. Seeded, so a failure can be replayed.
        """
        rng = np.random.default_rng(SEED)
        nsect = 3
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            hub = chm.Hub('E-CHIMES', verb=False)
            fields = hub.supplements['generateNgoodwin'](nsect)

            fields['apond'] = rng.normal(1, scale=.05, size=nsect)
            fields['z'] = rng.normal(1, scale=.05, size=nsect)
            fields['a'] = fields['a0'] * fields['apond']
            fields['w'] = fields['w0'] * fields['z']

            fields['Gamma'] = rng.lognormal(size=(nsect, nsect))
            fields['Gamma'] *= 0.1 / np.sum(fields['Gamma'], axis=1)[:, np.newaxis]
            fields['Gamma'] *= (1 + rng.normal(scale=.2, size=nsect))[:, np.newaxis]

            fields['Xi'] = rng.lognormal(size=(nsect, nsect))
            fields['Xi'] *= 1.5 / np.sum(fields['Xi'], axis=1)[:, np.newaxis]
            fields['Xi'] *= (1 + rng.normal(scale=.2, size=nsect))[:, np.newaxis]

            fields['Cpond'] = rng.lognormal(size=nsect)
            fields['Cpond'] /= np.sum(fields['Cpond'])

            fields['p'] = hub.supplements['pForROC'](fields)
            capital = hub.supplements['Kfor0dotV'](fields)
            capital *= fields['employment'] * fields['N'] / np.sum(capital / fields['a'])
            fields['K'] = capital

            hub.set_fields(**fields, verb=False)
            hub.set_fields('Tsim', 3, verb=False)
            hub.run(verb=False)
            R = hub.get_dfields()

        # the economy actually ran, on three coupled sectors
        assert R['Nprod']['value'] == nsect
        for key in ('Y', 'K', 'p', 'L', 'omega'):
            values = np.asarray(R[key]['value'])
            assert np.all(np.isfinite(values)), f'{key} went non-finite'
            assert np.nanmax(np.abs(values)) > 1e-9, f'{key} is flat'

        # coupled, not three independent economies
        assert _sector_spread(np.asarray(R['Y']['value'])) > 0

        # and still stock-flow consistent under a random coupling
        m = np.asarray(R['MtransactY']['value'])
        residual = float(np.nanmax(np.abs(O.ssum(O.ssum2(m - O.transpose(m))))))
        assert residual / float(np.nanmax(np.abs(m))) < 1e-12

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for supplement in ('PiRepartition', 'MonetaryFluxes', 'PhysicalFluxes'):
                figures = hub.supplements[supplement](hub, returnFig=True)
                # one figure per sector, and none of them empty
                assert figures is not None, f'{supplement} drew nothing'
                assert len(figures) == nsect, f'{supplement} drew {len(figures)} of {nsect}'
                assert all(f is not None for f in figures), supplement
        matplotlib.pyplot.close('all')

    def test_set_fields_writes_a_full_coupling_matrix(self):
        """`set_fields('Gamma', [[...]])` fills every parallel run and region."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            hub = chm.Hub('E-CHIMES', preset='2Goodwin', verb=False)
            hub.set_fields('Gamma', [[0, 1], [1, 0]])
            gamma = np.asarray(hub.get_dfields()['Gamma']['value'])
        assert gamma.shape == (1, 1, 2, 2)
        assert np.array_equal(np.squeeze(gamma), np.array([[0, 1], [1, 0]]))

    def test_set_fields_writes_matrix_rows_by_sector_name(self):
        """The dict form addresses rows by name: each named sector gets its
        value across the whole row."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            hub = chm.Hub('E-CHIMES', preset='2Goodwin', verb=False)
            hub.set_fields(Nprod=['Consumption', 'Capital'])
            hub.set_fields(**{'Gamma': {'first': ['Consumption', 'Capital'],
                                        'nr': 0,
                                        'value': [0.5, 0.22]}})
            R = hub.get_dfields()
        assert R['Nprod']['list'] == ['Consumption', 'Capital']
        assert np.array_equal(np.squeeze(R['Gamma']['value']),
                              np.array([[0.5, 0.5], [0.22, 0.22]]))
