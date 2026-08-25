"""Prototype of the proposed _rk4 / solve() restructure, validated against the exact reference."""
import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import numpy as np, time
from copy import copy, deepcopy
import chimes as chm
from chimes._core_functions import _solvers, _hub_check

# ---- proposed implementations -------------------------------------------------
def _rk4_fixed(dydt_func, dt, y):
    """Return (y_{n+1}, statevars evaluated AT y_n) -- stage-1 snapshot, not stage-4 alias."""
    dy1, buf = dydt_func(y)
    state = dict(buf)                       # snapshot before later stages rebind entries
    dy2, _ = dydt_func({k: y[k] + dy1[k]*dt/2. for k in y})
    dy3, _ = dydt_func({k: y[k] + dy2[k]*dt/2. for k in y})
    dy4, _ = dydt_func({k: y[k] + dy3[k]*dt    for k in y})
    yend = {k: y[k] + (dy1[k] + 2*dy2[k] + 2*dy3[k] + dy4[k])*dt/6 for k in y}
    return yend, state

def _rk1_fixed(dydt_func, dt, y):
    dy1, buf = dydt_func(y)
    state = dict(buf)
    return {k: y[k] + dy1[k]*dt for k in y}, state

def solve_fixed(dfields, dmisc, stepini, stepend, dverb, solver='rk4'):
    lode   = dmisc['dfunc_order']['differential']
    lstate = dmisc['dfunc_order']['statevar']
    lparam = dmisc['dfunc_order']['parameter'] + dmisc['dfunc_order']['parameters'] + ['dt']
    y0, dydt_func = _solvers.get_func_dydt(dfields=dfields, lode=lode, lstate=lstate,
                                           lparam=lparam, stepini=stepini)
    y = deepcopy(y0)
    step = _rk1_fixed if solver == 'rk1' else _rk4_fixed
    ii = stepini
    for ii in range(stepini + 1, stepend):
        y, state = step(dydt_func, dfields['dt']['value'], y)
        # state holds statevars at y_{ii-1}  ->  store at ii-1
        for k0 in lstate:
            dfields[k0]['value'][ii-1, ...] = state[k0]
        for k0 in lode:
            dfields[k0]['value'][ii, ...] = y[k0]
    # one extra evaluation to close the last index
    if stepend > stepini + 1:
        _, state = dydt_func(y)
        for k0 in lstate:
            dfields[k0]['value'][stepend-1, ...] = state[k0]
    return stepend, dfields['time']['value'][ii, 0, 0, 0, 0]

# ---- validation ---------------------------------------------------------------
def run_proto(model, dt, solver='rk4'):
    h = chm.Hub(model, verb=False); h.set_fields(dt=dt, verb=False)
    h.set_fields(**{}, verb=False); h.reset()
    solve_fixed(h._dfields, h._dmisc, 0, h.dfields['nt']['value'],
                _hub_check._run_verb_check(verb=0), solver=solver)
    h._dflags['run'] = [h.dfields['nt']['value']-1, 0]
    return h

def run_ref(model, dt):
    h = chm.Hub(model, verb=False); h.set_fields(dt=dt, verb=False)
    h.run(verb=False, ComputeStatevarEnd=True)   # exact: statevars recomputed from stored ODE vars
    return h

def worst(a, b, keys):
    Ra, Rb = a.get_dfields(), b.get_dfields()
    w = (None, 0.0)
    for k in keys:
        va, vb = Ra[k]['value'], Rb[k]['value']
        sc = np.nanmax(np.abs(vb))
        if sc > 0:
            r = np.nanmax(np.abs(va-vb))/sc
            if r > w[1]: w = (k, r)
    return w

print("PROTOTYPE VALIDATION  (proposed solver vs exact reference)")
print(f"{'model':<24}{'solver':<7}{'worst statevar rel. err':>26}   field")
for model in ['Goodwin_example_short', 'GK', 'Lorenz_Attractor', 'E-CHIMES', 'CHI']:
    for solver in ['rk4', 'rk1']:
        p = run_proto(model, 0.1, solver)
        r = run_ref(model, 0.1)
        keys = p.dmisc['dfunc_order']['statevar']
        k, e = worst(p, r, keys)
        kd, ed = worst(p, r, p.dmisc['dfunc_order']['differential'])
        tag = '' if solver == 'rk4' else '  (ODE differs: rk1 vs rk4 ref, expected)'
        print(f"{model:<24}{solver:<7}{e:>26.3e}   {k}{tag}")

# cost of the extra evaluation
h = chm.Hub('E-CHIMES', preset='SimpleTri', verb=False); h.set_fields(dt=0.01, verb=False)
t0=time.time(); h.run(verb=False); t_cur=time.time()-t0
t0=time.time(); run_proto('E-CHIMES', 0.01); t_new=time.time()-t0
t0=time.time()
h2=chm.Hub('E-CHIMES',preset='SimpleTri',verb=False); h2.set_fields(dt=0.01,verb=False)
h2.run(verb=False, ComputeStatevarEnd=True); t_end=time.time()-t0
print(f"\ncost  current(buggy) {t_cur:.2f}s | proposed {t_new:.2f}s | ComputeStatevarEnd {t_end:.2f}s")
