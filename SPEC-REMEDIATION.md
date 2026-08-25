# CHIMES — Spécification de remédiation

**Version** 1.0 · **Cible** branche `claude/analyze-modeling-core-m3hbuo` · **Base** `devel` @ `9f6ee4e`

Ce document spécifie l'ensemble des modifications issues de l'audit du cœur de CHIMES.
Chaque item est autonome : contexte, preuve de l'état actuel, comportement cible,
fichiers touchés, critères d'acceptation, risques.

---

## 0. Principes

1. **Aucune correction sans test de non-régression écrit d'abord.** Le Lot 0 est bloquant
   pour tout le reste.
2. **Un lot = une PR.** Les lots A à F sont indépendants sauf dépendances explicites.
3. **Pas de changement de comportement silencieux.** Toute correction qui modifie des
   résultats numériques publiés doit être signalée dans le `CHANGELOG` avec l'ordre de
   grandeur de l'écart mesuré.
4. **Définition de « fait »** : le code est modifié, un test échoue sans le correctif et
   passe avec, la CI est verte, le `CHANGELOG` est à jour.

### Ordre d'exécution recommandé

```
Lot 0 (filet)  →  Lot A (correction)  →  Lot B (distribution)  →  Lot C (tests/CI)
                                                                        ↓
                                      Lot D (hygiène) ─────────────────┤
                                      Lot E (fonctionnalités) ─────────┤
                                      Lot F (structurel, décisions) ───┘
```

### Tableau de bord

| ID | Titre | Priorité | Effort | Bloque | État |
|---|---|---|---|---|---|
| SPEC-0 | Filet de sécurité golden-master | 🔴 P0 | 1 j | tout | ✅ fait |
| SPEC-1 | Variables d'état incohérentes (solveur) | 🔴 P0 | 0,5 j | — | ✅ fait |
| SPEC-2 | Tailles de champs écrasées au chargement | 🔴 P0 | 0,5 j | — | ✅ fait |
| SPEC-3 | `reinterpolate_dfields` corrompt le hub | 🔴 P0 | 0,25 j | — | ✅ fait |
| SPEC-4 | Vérification d'unités réactivée | 🟠 P1 | 0,5 j | — | ✅ fait |
| SPEC-5 | Paquet installable (`pyproject`, modèles) | 🟠 P1 | 1,5 j | SPEC-8 | ✅ fait |
| SPEC-6 | NumPy 2 + dépendances | 🟠 P1 | 0,25 j | — | ✅ fait |
| SPEC-7 | Assertions restaurées + non-régression | 🟠 P1 | 1,5 j | — | ✅ fait |
| SPEC-8 | CI réelle | 🟠 P1 | 0,5 j | SPEC-5 | ✅ fait |
| SPEC-9 | Code mort et noms indéfinis | 🟡 P2 | 1 j | — | |
| SPEC-10 | Logging au lieu de `print` | 🟡 P2 | 0,5 j | — | |
| SPEC-11 | Couplage externe conscient des étages RK | 🟡 P2 | 1,5 j | SPEC-1 | |
| SPEC-12 | Analyse dimensionnelle réelle | 🟢 P3 | 3 j | SPEC-4 | |
| SPEC-13 | Sensibilité en un seul run vectorisé | 🟢 P3 | 2 j | SPEC-1 | |
| SPEC-14 | Extraction du micro-noyau | 🔵 P4 | 10 j | Lots A-D | |
| SPEC-15 | Poids du dépôt / historique git | ⚪ décision | 0,5 j | — | |

Total Lots 0+A+B+C : **~7,5 jours**. C'est le périmètre qui rend le dépôt utilisable et publiable.

---

# LOT 0 — Filet de sécurité

## SPEC-0 · Golden-master de référence

**Priorité** 🔴 P0 · **Effort** 1 j · **Bloque** tous les autres lots

### Problème

Les corrections SPEC-1 et SPEC-2 modifient des valeurs numériques. Sans référence
enregistrée avant intervention, impossible de distinguer « la correction a changé ce
qu'elle devait changer » de « la correction a cassé autre chose ».

### Cible

Un script qui, pour chaque modèle disponible et chaque preset, enregistre une empreinte
numérique compacte des trajectoires, et un test qui la compare.

### Implémentation

Nouveau fichier `tests/golden/generate_golden.py` :

```python
"""Génère les empreintes de référence. À relancer UNIQUEMENT sur décision explicite."""
import hashlib, json, numpy as np, chimes as chm

def fingerprint(hub):
    """Empreinte stable et compacte d'un run : par champ, quelques statistiques."""
    R = hub.get_dfields()
    out = {}
    for k in sorted(hub.dmisc['dfunc_order']['differential']
                    + hub.dmisc['dfunc_order']['statevar']):
        v = np.asarray(R[k]['value'], dtype=float)
        finite = v[np.isfinite(v)]
        out[k] = {
            'shape': list(v.shape),
            'n_nonfinite': int(v.size - finite.size),
            'first': _r(v.reshape(v.shape[0], -1)[0]),
            'last':  _r(v.reshape(v.shape[0], -1)[-1]),
            'mean':  _r(finite.mean()) if finite.size else None,
            'std':   _r(finite.std())  if finite.size else None,
        }
    return out

def _r(x, nd=10):
    """Arrondi à 10 chiffres significatifs pour tolérer le bruit inter-plateformes."""
    a = np.asarray(x, dtype=float)
    with np.errstate(all='ignore'):
        out = np.where(np.isfinite(a), np.round(a, nd), np.nan)
    return out.tolist() if out.ndim else float(out)
```

Le golden est écrit dans `tests/golden/golden.json` (JSON, versionné, lisible en diff).

Test associé `tests/golden/test_golden.py` :

* charge `golden.json` ;
* rejoue chaque (modèle, preset) ;
* compare champ par champ avec `rtol=1e-9` ;
* en cas d'écart, **affiche le nom du champ et l'écart relatif**, pas un simple `False`.

Le test est marqué `@pytest.mark.golden` pour pouvoir être exclu pendant le développement.

### Procédure d'usage pendant les corrections

1. Générer `golden.json` sur `devel` **avant** toute modification. Commit dédié.
2. Après chaque correction, lancer `pytest -m golden`.
3. Les écarts attendus (SPEC-1 sur les `statevar`, SPEC-2 sur les tailles) sont
   **documentés champ par champ** dans la PR, puis le golden est régénéré dans un commit
   séparé nommé `chore(golden): regenerate after SPEC-N`.

### Critères d'acceptation

* [ ] `pytest -m golden` passe sur `devel` non modifié.
* [ ] Le golden couvre les 26 modèles et tous leurs presets.
* [ ] `golden.json` < 2 Mo.
* [ ] Une modification artificielle du solveur (ex. `dt/5.` au lieu de `dt/6.` dans RK4)
      fait échouer le test — vérifié manuellement.

### Risques

* Modèles stochastiques (`stochastic`, `Attractor1D`, `Agents_Vicsek`, `_EXTERNALCOUPLING`)
  utilisent `np.random` sans graine → empreinte non reproductible.
  **Mitigation** : `np.random.seed(0)` avant chaque run dans le générateur *et* le test ;
  si un modèle reste instable, le lister dans `NONDETERMINISTIC = {...}` et ne comparer
  que `shape` et `n_nonfinite`.

---

# LOT A — Correction (bloquant)

## SPEC-1 · Les variables d'état stockées ne correspondent pas à la solution

**Priorité** 🔴 P0 · **Effort** 0,5 j · **Fichiers** `chimes/_core_functions/_solvers.py`

### Problème

`get_func_dydt` renvoie `copy(dydt), dbuffer` (`_solvers.py:190`). `dbuffer` est renvoyé
**par référence**. `_rk4` capture ce dictionnaire au 1er étage, mais l'objet est ensuite
muté par les 3 étages suivants. Le solveur stocke donc, à l'indice `n`, les `statevar`
évaluées **au 4e étage RK**, c'est-à-dire en `y_{n-1} + dt·k3` — un point qui n'est pas la
solution acceptée `y_n`.

Avec `solver='rk1'`, il n'y a qu'un étage : les `statevar` stockées à l'indice `n` sont
celles de `y_{n-1}`, soit **un décalage d'un pas de temps complet**.

### Preuve

Reproduction du chemin de code réel (buffer partagé renvoyé par référence) :

```
statevar aux 4 étages RK        : [10.0, 9.5, 9.525, 9.0475]
valeur STOCKÉE par le solveur   : 9.0475      ← étage 4
valeur cohérente avec y_n       : 9.048375
```

Décalage exact en Euler, sur Lorenz `dt=0.01` :

```
rk1 : max|D[n] − D_recalculé[n]|   = 1.441
rk1 : max|D[n] − D_recalculé[n−1]| = 0.0     ← lag d'un dt exactement
```

Écart au `dt=0.1` par défaut, run standard vs recalcul exact :

| modèle | pire écart relatif | champ |
|---|---|---|
| `Goodwin_example_short` | 0,001 % | `Y` |
| `GK` | **2,901 %** | `phillips` |
| `E-CHIMES` | 0,000 % | `I` |

L'échappatoire existante `run(ComputeStatevarEnd=True)` ramène l'écart à `0.0` exactement,
mais **n'est pas le défaut** et n'est mentionnée nulle part dans le README.

### Cible

Après un `run()` avec les paramètres par défaut, pour tout `k` de `statevar` et tout
indice `i` :

```
dfields[k]['value'][i] == dfields[k]['func'](**{différentiels et paramètres à l'indice i})
```

à la précision machine, pour `rk1` comme pour `rk4`.

### Implémentation

Deux modifications, sans coût mesurable (validé : **0,97×** le temps actuel).

**1. `_rk4` / `_rk1` renvoient un instantané de l'étage 1, pas un alias.**

```python
def _rk4(dydt_func=None, dt=None, y=None):
    dy1_on_dt, buffer = dydt_func(y)
    state = dict(buffer)          # instantané : les étages suivants REBINDENT les entrées
    dy2_on_dt, _ = dydt_func({k: y[k] + dy1_on_dt[k] * dt / 2. for k in y})
    dy3_on_dt, _ = dydt_func({k: y[k] + dy2_on_dt[k] * dt / 2. for k in y})
    dy4_on_dt, _ = dydt_func({k: y[k] + dy3_on_dt[k] * dt      for k in y})
    yend = {k: y[k] + (dy1_on_dt[k] + 2*dy2_on_dt[k]
                       + 2*dy3_on_dt[k] + dy4_on_dt[k]) * dt / 6 for k in y}
    return yend, state


def _rk1(dydt_func=None, dt=None, y=None):
    dy1_on_dt, buffer = dydt_func(y)
    state = dict(buffer)
    return {k: y[k] + dy1_on_dt[k] * dt for k in y}, state
```

> `dict(buffer)` suffit : `func` **rebinde** systématiquement `dbuffer[k]` à un nouvel objet
> (`dbuffer[k0] = y[k0]` puis `dbuffer[k0] = func(...)`), il ne mute jamais un tableau en
> place. Une copie superficielle du dictionnaire est donc un instantané correct, et son
> coût est négligeable devant une évaluation d'étage.

**2. `solve()` stocke l'instantané à l'indice `ii-1`, pas `ii`.**

L'instantané renvoyé par l'étage 1 du pas `ii` est `statevar(y_{ii-1})` : c'est exactement
la valeur due à l'indice `ii-1`. Décaler le stockage rend la cohérence exacte **sans aucune
évaluation supplémentaire dans la boucle**. Une seule évaluation additionnelle, hors boucle,
ferme le dernier indice.

```python
    ii = stepini
    for ii in range(stepini + 1, stepend):
        if dverb['verb'] > 0:
            t0 = _hub_check._print_or_wait(ii=ii, nt=dfields['nt']['value'], t0=t0, **dverb)

        y, state = (_rk1 if solver == 'rk1' else _rk4)(
            dydt_func=dydt_func, dt=dfields['dt']['value'], y=y)

        # `state` contient les statevar évaluées en y_{ii-1}
        if not ComputeStatevarEnd:
            for k0 in lstate:
                dfields[k0]['value'][ii - 1, ...] = state[k0]

        for k0 in lode:
            dfields[k0]['value'][ii, ...] = y[k0]

    # une évaluation hors boucle pour fermer le dernier indice
    if not ComputeStatevarEnd and stepend > stepini + 1:
        _, state = dydt_func(y)
        for k0 in lstate:
            dfields[k0]['value'][stepend - 1, ...] = state[k0]
```

**3. `ComputeStatevarEnd` devient redondant** : le conserver pour compatibilité, mais
émettre un `DeprecationWarning` indiquant que le comportement par défaut est désormais
exact. Ne pas le retirer dans cette PR.

### Validation obtenue sur le prototype

Comparaison du solveur proposé contre la référence exacte (`ComputeStatevarEnd=True`) :

| modèle | pire écart relatif sur les `statevar` |
|---|---|
| `Goodwin_example_short` | **0.000e+00** |
| `GK` | **0.000e+00** |
| `Lorenz_Attractor` | **0.000e+00** |
| `E-CHIMES` | **0.000e+00** |
| `CHI` | **0.000e+00** |

Coût, hub construit une seule fois, seule l'intégration chronométrée :

| cas | actuel | proposé | rapport |
|---|---|---|---|
| `E-CHIMES` / `SimpleTri`, nt=5000 | 6,519 s | 6,331 s | **0,97×** |
| `GK`, nt=100000 | 37,183 s | 36,307 s | **0,98×** |

### Impact mesuré sur le golden

Après application, 47 des 64 cas de référence bougent. La ventilation confirme que la
correction touche exactement ce qu'elle doit toucher :

```
champs différentiels modifiés : 0        ← l'intégration est intacte
variables d'état modifiées     : 98
cas affectés                   : 47 / 64
```

Pire dérive sur les modèles déterministes : `Phillips.std` de `E-CHIMES::SimpleBi`, 76 %.
Vérification faite sur ce cas précis, les **nouvelles** valeurs coïncident avec la référence
exacte (`ComputeStatevarEnd=True`) à `0.000e+00` : la dérive du golden *est* la correction.
`SimpleBi` est un preset divergent (`Phillips` va de −0,1 à 7,9), d'où une variance très
sensible.

**Cas particulier — logiques qui tirent de l'aléatoire.** Trois modèles appellent
`np.random` à l'intérieur d'une logique :

```
Agents_Vicsek   différentiel 'theta'
stochastic      statevar     'noisamp'
Attractor1D     différentiel 'a'
```

Une logique aléatoire est évaluée une fois par étage RK, avec un tirage différent à chaque
fois. Changer l'étage dont on conserve l'instantané change donc le tirage enregistré : la
dérive observée sur ces modèles (jusqu'à 1,9e+03 en relatif, sur des champs qui passent par
zéro) est un **ré-étiquetage**, pas une correction. Ces modèles sont mal posés sous un
schéma multi-étages — c'est la même cause racine que SPEC-11, et c'est le mécanisme
« une évaluation par pas accepté » de SPEC-11 qui les résoudra. À traiter là-bas, pas ici.

### Critères d'acceptation

* [ ] Nouveau test `tests/unit/chimes/core/test_solver_consistency.py` : pour
      `{Goodwin_example_short, GK, Lorenz_Attractor, E-CHIMES, CHI}` × `{rk1, rk4}`,
      recalcule chaque `statevar` depuis les différentiels stockés et assert
      `np.allclose(..., rtol=1e-12, atol=0)`.
* [ ] Ce test **échoue** sur `devel` non corrigé (vérifié explicitement dans la PR).
* [ ] L'ordre 4 du RK4 sur les différentiels reste vérifié (test dédié : ratio d'erreur
      ≥ 12 en divisant `dt` par 2 sur Lorenz à `t=0.8` contre `scipy.solve_ivp` rtol=1e-13).
* [ ] Le golden est régénéré dans un commit séparé, et la PR liste les champs dont
      l'empreinte a bougé avec l'ordre de grandeur.
* [ ] Le mode reprise `run(steps=N)` produit le même résultat qu'un run complet — test.
* [ ] Aucune régression de perf > 5 % sur `E-CHIMES` nt=5000.

### Risques

* **Tous les résultats publiés avec CHIMES changent** (jusqu'à ~3 % sur `phillips` de `GK`).
  C'est la correction d'une erreur, pas une régression, mais elle doit être annoncée
  explicitement dans le `CHANGELOG` et dans les notes de version.
* Le mode reprise réécrit l'indice `stepini` avec l'instantané de l'étage 1. C'est la
  valeur correcte (identique à ce que `reset()` y a mis) — à vérifier par test.

---

## SPEC-2 · Les tailles déclarées dans la bibliothèque de champs sont écrasées

**Priorité** 🔴 P0 · **Effort** 0,5 j · **Fichiers** `chimes/libraries/_def_fields.py`

### Problème

`_def_fields.py:285-290`, exécuté au moment de l'import :

```python
for k, v in _DFIELDS.items():
    size = v.get('size', [])
    if len(size) == 1:
        v['size'] = [size[0], __DEFAULTFIELDS['size']['default'][1]]
    else:
        v['size'] = __DEFAULTFIELDS['size']['default']   # ← écrase TOUTE taille à 2 éléments
```

La branche `else` attrape aussi bien `size == []` (cas voulu) que
`size == ['Nprod', 'Nprod']` (cas à préserver).

### Preuve

```
Gamma   ['__ONE__', '__ONE__']     déclaré ['Nprod','Nprod']
Xi      ['__ONE__', '__ONE__']     déclaré ['Nprod','Nprod']
Mgamma  ['__ONE__', '__ONE__']     déclaré ['Nprod','Nprod']
```

Sur les 28 déclarations `'size'` de `fields_library.py` :
18 vecteurs `['Nprod']` survivent (longueur 1 → branche `if`),
**9 déclarations à 2 éléments sont annulées**, dont les **8 matrices de couplage
inter-sectoriel** — c'est-à-dire exactement le cœur du multisectoriel.

Conséquence observable : chaque fichier modèle doit redéclarer les tailles via
`fill_dimensions`, sinon les matrices sont scalaires.

### Cible

Une taille explicitement déclarée dans la bibliothèque est conservée telle quelle.
Seules les tailles absentes ou incomplètes sont complétées.

### Implémentation

```python
_DEFAULT_SIZE = __DEFAULTFIELDS['size']['default']

for k, v in _DFIELDS.items():
    size = list(v.get('size') or [])
    if len(size) == 0:
        v['size'] = list(_DEFAULT_SIZE)
    elif len(size) == 1:
        v['size'] = [size[0], _DEFAULT_SIZE[1]]
    elif len(size) == 2:
        v['size'] = size                      # ← déclaration explicite préservée
    else:
        raise ValueError(
            f"Field {k!r}: 'size' must have at most 2 entries, got {size!r}. "
            f"CHIMES supports two sectoral axes.")
```

Une taille à plus de 2 éléments doit lever, pas être silencieusement tronquée : le
moteur n'a que deux axes sectoriels (`shape = (nt, nx, nr, d1, d2)`).

### Critères d'acceptation

* [x] Test : `_DFIELDS['Gamma']['size'] == ['Nprod', 'Nprod']`, idem `Xi`, `Mgamma`, `Mxi`,
      `Minter`, `Minvest`, `MtransactY`, `MtransactI`.
* [x] Test : un champ sans `size` reçoit `['__ONE__', '__ONE__']`.
* [x] Test : `size=['Nprod','Nprod','Nprod']` lève `ValueError`.
* [x] Les 26 modèles tournent toujours, et le golden ne bouge **pas** (les modèles
      redéclarent déjà leurs tailles ; si un golden bouge, c'est un modèle qui s'appuyait
      sur le bug — à documenter).

### Risques

* Un modèle qui déclare `Gamma` sans `size` et comptait sur la valeur écrasée à
  `['__ONE__','__ONE__']` va soudain allouer une matrice `Nprod×Nprod`.
  **Mitigation** : le golden de SPEC-0 le détectera immédiatement ; auditer les modèles
  impactés un par un avant de régénérer.

### Réalisation

Tests : `tests/unit/chimes/libraries/test_field_sizes.py` (15 cas).
Sans le correctif 13 échouent, avec le correctif 15 passent.

La normalisation a été extraite en `_def_fields._normalize_sizes(dfields, default_size)`
au lieu de rester une boucle au niveau module : c'est le seul moyen de tester la levée
de `ValueError` sans provoquer un échec d'import du paquet. La boucle module appelle
désormais `_DFIELDS = _normalize_sizes(_complete_DFIELDS(_DFIELDS))`.

**Résultat mesuré** — 9 déclarations à deux entrées restaurées :

| Champ | avant | après |
|---|---|---|
| `Gamma`, `Xi`, `Mgamma`, `Mxi`, `Minter`, `Minvest`, `MtransactY`, `MtransactI` | `['__ONE__','__ONE__']` | `['Nprod','Nprod']` |
| `C` | `['__ONE__','__ONE__']` | `['Nprod','__ONE__']` |

**Golden : 68/68 passés, aucune dérive.** Pas de régénération. La raison est que tous les
modèles vivants qui manipulent ces champs sont monosectoriels par défaut (`Nprod = 1`),
donc `['Nprod','Nprod']` et `['__ONE__','__ONE__']` allouent la même forme `(1, 1)` ;
et les modèles multisectoriels (`E-CHIMES`, `MULTI*`) redéclaraient déjà les tailles via
`fill_dimensions`. La correction lève le plancher sans déplacer les valeurs.

### Découvertes pendant l'implémentation

**1. Les 3 échecs golden `E-CHIMES0::{2Goodwin,5Goodwin,SimpleTri}` ne sont pas débloqués
par SPEC-2 — vérifié, ils échouent à l'identique.** La cause racine est dans le fichier
modèle, pas dans le cœur :

`models/ECHIMES/NotIncorporated/_model_E-CHIMES0.py:105` calcule
`ibasket = O.sprod(inflation, basket)`. `fill_dimensions` classe en `vector` tout champ
présent dans `_LOGICS` et absent de la liste `scalar` — mais `inflation` est **commenté**
dans `_LOGICS` (ligne 167 : `# 'inflation':{ 'value' : 0 },`). Il n'est donc pas vu par
`fill_dimensions` et retombe sur la bibliothèque, où `inflation` n'a aucun `size` déclaré
→ scalaire `(1,1,1,1)`, alors que `basket` est `(1,1,Nprod,1)`. Le `matmul` de `sprod`
casse dès `Nprod > 1`.

Le modèle jumeau `models/ECHIMES/_model_E-CHIMES.py:177` déclare bien
`'inflation': {'value': 0}` et fonctionne : c'est exactement la ligne qui manque.

Deux corrections possibles, aucune ne relève de SPEC-2 :
*(a)* décommenter la déclaration dans `_model_E-CHIMES0.py` — correction locale d'un
modèle rangé sous `NotIncorporated/` ; *(b)* déclarer `'size': ['Nprod']` pour
`inflation` dans `fields_library.py` — changement de sémantique de la bibliothèque, à
instruire séparément. **À trancher, proposé pour SPEC-7.**

Enseignement transposable : `fill_dimensions` échoue silencieusement sur les champs
qu'un modèle utilise sans les déclarer. Un garde-fou (lever si un argument d'une `func`
n'est ni dans `_LOGICS` ni dimensionné explicitement) relève de SPEC-4.

**2. Clé dupliquée dans `fields_library.py` : `b` est déclaré deux fois**, ligne 422
(groupe `ECHIMES`, avec `'size': ['Nprod']`) et ligne 526 (groupe `Production`, sans
`size`). La fusion des groupes est un « dernier gagne » silencieux : la déclaration
`Production` écrase celle d'`ECHIMES` et `b` finit scalaire, taille déclarée perdue.
Ce n'est pas la normalisation qui l'écrase — SPEC-2 ne le répare donc pas. Il faut un
test d'unicité des clés à travers les groupes d'`ADDITIONAL_FIELDS`. **Ajouté au
périmètre de SPEC-9.**

**3. Deux modèles vivants s'appuyaient sur le bug sans le savoir** :
`models/Core/_model_CHI.py` déclare `'Gamma': {'value': 0.2}` et `'Xi': {'value': 1}`
comme paramètres sans `size` et n'appelle pas `fill_dimensions` ;
`models/ICED/_model_ICED.py` fait de même pour `Gamma`. Ils héritent maintenant de
`['Nprod','Nprod']`. Sans conséquence tant que `Nprod = 1` (le golden le confirme), mais
ces modèles casseront à la première tentative multisectorielle. **À signaler dans le
`CHANGELOG` de SPEC-6.**

---

## SPEC-3 · `reinterpolate_dfields` laisse le hub dans un état incohérent

**Priorité** 🔴 P0 · **Effort** 0,25 j · **Fichiers** `chimes/_core_functions/_calculate_methods.py`

### Problème

En fin de `reinterpolate_dfields` (`_calculate_methods.py`, ~ligne 742) :

```python
self.dflags['run'][0] = N - 1
self.dflags['reinterpolated'] = True
self.dfields['nt']['value'] = N          # ← écrit dans une COPIE
self.dfields['dt']['value'] = self.dfields['Tsim']['value'] / N
```

`dfields` est une **propriété** (`_core.py`) qui renvoie
`self.get_dfields(returnas=dict)`, lequel construit un nouveau dictionnaire via
`_utils._get_dict_subset`. Les affectations partent donc dans un objet temporaire.
`nt` et `dt` ne sont jamais mis à jour dans `self._dfields`.

Même remarque pour `self.dflags['run'][0]` : `dflags` est une propriété en lecture seule,
mais elle renvoie le dict lui-même donc la mutation d'élément passe — comportement
accidentellement correct, à rendre explicite.

### Preuve

```
>>> h = chm.Hub('GK'); h.run(NtimeOutput=50)
nt reporté : 1000    longueur réelle des tableaux : 50    dt : 0.1  (attendu 2.0)
>>> h.run()
IndexError: index 50 is out of bounds for axis 0 with size 50
```

Ce chemin n'est pas exotique : `run_sensitivity` appelle `run(NtimeOutput=Noutput)` avec
`Noutput=500` **par défaut**.

### Cible

Après `reinterpolate_dfields(N)`, le hub est cohérent : `nt == N`,
`dt == Tsim / N`, toutes les trajectoires ont la longueur `N`, et un `run()` ultérieur
fonctionne (après `reset()`).

### Implémentation

1. Écrire dans `self._dfields`, pas dans `self.dfields` :

```python
self._dflags['run'] = [N - 1, float(newt[-1, 0])]
self._dflags['reinterpolated'] = True
self._dfields['nt']['value'] = N
self._dfields['dt']['value'] = self._dfields['Tsim']['value'] / N
```

2. `time` est bien dans `dfunc_order['differential']` (vérifié) et est donc déjà
   réinterpolé par la boucle — ne rien changer, mais l'ajouter au test.

3. Ajouter un garde-fou en tête de `run()` :

```python
if self._dflags.get('reinterpolated'):
    raise RuntimeError(
        "This hub was reinterpolated (its time grid was resampled) and cannot be run "
        "again. Call hub.reset() first, or keep a copy before reinterpolating.")
```

4. Auditer les autres écritures via la propriété `dfields` :
   `grep -n "self\.dfields\[.*\]\[.*\] *=" chimes/` doit ne rien renvoyer après correction.

### Critères d'acceptation

* [x] Test : `h.run(NtimeOutput=50)` ⇒ `h.get_dfields()['nt']['value'] == 50`,
      `dt == Tsim/50`, `time` de longueur 50, tous les champs de longueur 50.
* [x] Test : `h.run(NtimeOutput=50); h.reset(); h.run()` fonctionne.
* [x] Test : `h.run(NtimeOutput=50); h.run()` lève `RuntimeError` avec un message explicite
      (et non `IndexError`).
* [x] `run_sensitivity()` par défaut renvoie des hubs cohérents (`nt` == `Noutput`).
* [x] `grep` d'écriture via la propriété : 0 occurrence.

### Réalisation

Tests : `tests/unit/chimes/core/test_reinterpolation.py` (9 cas).
Sans le correctif 5 échouent, avec le correctif 9 passent.

Le garde-fou du `grep` est lui-même un test (`test_no_write_through_the_dfields_property`) :
il balaie `chimes/**/*.py` à la recherche de `self.dfields[...][...] = ...`, de sorte que la
régression ne peut pas revenir en silence.

Trois écarts avec le texte de la spec, tous dans le sens de la robustesse :

1. `newt` est calculé **avant** la boucle de rééchantillonnage, pas dedans. Il ne dépend pas
   du champ, et surtout `time` fait partie des différentielles rééchantillonnées : la boucle
   réassigne `self._dfields['time']['value']`. Le code s'en sortait parce que `t` gardait une
   référence sur l'ancien tableau, mais c'était un équilibre fragile — un jour où la boucle
   écrira en place (`[...] = `) au lieu de réassigner, la grille source serait corrompue en
   cours de route. Idem pour `nt`, capturé avant d'être écrasé.
2. Le garde-fou de `run()` est placé **avant** la branche « Already run: reset and run ».
   Sans cela il est inatteignable : une fois `nt` correctement à 50, la condition
   `dflags['run'][0] >= nt - 1` (49 ≥ 49) est vraie et le hub se réinitialisait tout seul —
   il aurait relancé silencieusement une simulation sur une grille dix fois plus grossière
   que celle demandée par l'utilisateur, ce qui est pire que l'`IndexError` d'origine.
3. Le message d'erreur donne le `nt` courant et les deux sorties possibles (`reset()`, ou
   copier avant de rééchantillonner).

### Découvertes pendant l'implémentation

**1. `reinterpolate_dfields` est destructif pour la grille de calcul, et ça devient visible
maintenant que `dt` est réellement écrit.** Avant correction, `h.run(NtimeOutput=50)` puis
`reset()` puis `run()` repartait sur `nt = 1000`, `dt = 0,1` — la grille d'origine — parce que
l'écriture de `dt` partait à la poubelle. Après correction, la même séquence tourne sur
`nt = 50`, `dt = 2,0`.

Le comportement est celui que la spec demande (`dt == Tsim / N`, hub cohérent) et le critère
d'acceptation « `reset(); run()` fonctionne » est rempli. Mais il faut le dire clairement :
`NtimeOutput` est une option de **format de sortie**, et elle écrase désormais pour de bon le
**pas de temps du solveur**. Un utilisateur qui allège ses sorties perd sa résolution de calcul
sur tous les runs suivants du même hub.

La bonne cible est probablement que `reinterpolate_dfields` renvoie une copie rééchantillonnée
au lieu de muter le hub, en gardant la mutation derrière un `inplace=True` explicite.
Ce n'est pas SPEC-3 (ça change une signature publique et le comportement de `run_sensitivity`),
**c'est à instruire — proposé pour SPEC-11**, qui touche déjà à la sémantique de `run`.
En attendant, le message du `RuntimeError` oriente vers « garder une copie avant de
rééchantillonner ».

**2. Le second élément du drapeau `run` n'était pas mis à jour.** L'ancien code faisait
`self.dflags['run'][0] = N - 1`, une mutation d'élément qui passait par accident (la propriété
`dflags` renvoie le dict lui-même), mais ne touchait que l'indice. Le temps final restait
celui du run d'origine. Il se trouve qu'il est numériquement identique ici — `np.linspace`
conserve les bornes — donc aucun test ne l'aurait attrapé par la valeur. C'est maintenant une
affectation complète `self._dflags['run'] = [N - 1, float(newt[-1, 0])]`, cohérente par
construction et non plus par coïncidence.

**3. `dflags` reste une propriété en lecture seule mutée de l'extérieur ailleurs** :
`_set_methods.py:660` fait `self.dflags['preset'] = input`. Correct par accident, pour la même
raison. Uniformiser sur `_dflags` relève de **SPEC-9**.

---

## SPEC-4 · Réactiver la vérification d'unités et de types

**Priorité** 🟠 P1 · **Effort** 0,5 j · **Fichiers** `chimes/libraries/_def_fields.py`,
`models/ICED/_model_3Capital.py`

### Problème

Dans `_complete_DFIELDS` (`_def_fields.py:218-270`), tout le bloc de vérification de type
et d'unités est **à l'intérieur d'une chaîne triple-quote** : ~50 lignes de code mort.
Le paramètre `check=True` ne vérifie rien, et `dfail` est construit puis jamais lu
(`flake8 F841`).

### Preuve

Un modèle qui additionne une longueur et un temps :

```python
_LOGICS = dict(
    differential=dict(x={'func': lambda x, y: x + y, 'initial': 1., 'units': 'm'}),
    statevar=dict(   y={'func': lambda x: x * 2,                    'units': 'y'}),
)
```

→ tourne sans le moindre message.

### Coût réel de la migration : négligeable

Audit sur les 208 champs de la bibliothèque et les 26 modèles chargés :

```
champs de bibliothèque non conformes : 0 / 208
paires (champ, unités) non conformes dans les modèles : 1
  Emission   units='Carbon.y^{-1}'   dans ['3Capital', 'ICED']
```

**Une seule correction** : `'Carbon'` n'est pas dans la liste blanche, l'unité carbone est `'C'`.

### Cible

* La vérification syntaxique des unités et des types est active par défaut.
* Un champ non conforme lève une exception nommant le champ, la valeur fautive et la liste
  autorisée.
* Un interrupteur de configuration permet de dégrader en avertissement.

### Implémentation

1. Sortir le bloc de la chaîne triple-quote, corriger l'indentation, remettre le
   `raise` final qui exploite `dfail`.
2. Ajouter à `_DEFAULT_CONFIG` (`chimes/_config.py`) :

```python
_CHECK_FIELDS=dict(
    definition="Field validation on model load: 'raise' (default), 'warn', or 'off'. "
               "Checks declared types and that units are built from the allowed base units.",
    default='raise',
),
```

3. Le message d'erreur doit être exploitable :

```
Field 'Emission' declares units 'Carbon.y^{-1}'.
  'Carbon' is not an allowed base unit.
  Allowed: Units, y, $, C, Tc, Humans, W, L, '' (dimensionless).
  Syntax: base units joined by '.', exponents as 'y^{-1}'.  Example: '$.Humans^{-1}.y^{-1}'.
```

4. Corriger `models/ICED/_model_3Capital.py:122` : `'Carbon.y^{-1}'` → `'C.y^{-1}'`.
   Vérifier `_model_ICED.py` (importe le précédent).

5. **Ne pas** ajouter `'Carbon'` à la liste blanche : la liste doit rester une base minimale.

### Critères d'acceptation

* [x] Test : un champ `units='Carbon'` lève, le message contient le nom du champ et la liste autorisée.
* [x] Test : un champ `units='$.Humans^{-1}.y^{-1}'` passe.
* [x] Test : `units='y^{-1'` (accolade non fermée) lève.
* [x] Test : un champ `value='abc'` là où `type` attend un numérique lève.
* [x] Test : `config.set('_CHECK_FIELDS', 'warn')` transforme l'exception en `UserWarning`.
* [x] Les 26 modèles chargent sans erreur après correction de `Emission`.
* [x] `flake8 --select=F841 chimes/libraries/_def_fields.py` est vide.

### Risques

* Les modèles de `models/Hidden/` (67 fichiers non testés) peuvent contenir d'autres
  unités non conformes. **Mitigation** : lancer l'audit sur `Hidden` avant de fusionner ;
  si trop d'échecs, livrer avec `default='warn'` et basculer sur `'raise'` en PR suivante.

### Réalisation

Tests : `tests/unit/chimes/libraries/test_field_check.py` (22 cas).
Sans le correctif 22 erreurs, avec le correctif 22 passent.
`flake8 chimes/libraries/_def_fields.py` est maintenant **entièrement vide** : en plus du
`F841` visé, le `F401` sur `from .._config import config` disparaît — l'import était inutilisé
précisément parce que le code qui devait s'en servir était dans la chaîne.

Audit refait avant intervention, il confirme le chiffrage de la spec :
208 champs de bibliothèque → 0 non conforme (unités **et** types) ;
26 modèles chargés → 1 seule paire non conforme, `Emission` / `'Carbon.y^{-1}'`.

### Découverte bloquante : la spec, appliquée à la lettre, n'attrapait pas son propre cas

**`Emission` est déjà déclaré dans la bibliothèque**, avec les bonnes unités `'C.y^{-1}'`
(`fields_library.py`). Ce que `_model_3Capital.py:122` fait, c'est une **surcharge**.

Or `load_complete_DFIELDS` (`_hub_set.py`) ne verse dans le dictionnaire vérifié que les
champs **absents** de la bibliothèque :

```python
dkout = {k0: [k1 for k1 in v0 if k1 not in DFIELDS] for k0, v0 in dmodel['logics'].items() ...}
```

Une surcharge — c'est-à-dire la manière normale dont un modèle déclare ses propres unités —
n'entre jamais dans `DFIELDS` et n'est donc jamais vue par `_complete_DFIELDS`. Sortir le
bloc de la chaîne triple-quote, et rien d'autre, aurait produit une vérification qui passe
sur les 26 modèles **sans détecter `Emission`** : un contrôle vert et aveugle, exactement le
genre de faux filet que le Lot 0 est censé rendre impossible.

Correctif ajouté dans `_hub_set.load_complete_DFIELDS`, étape (c-bis) : les déclarations qui
surchargent un champ connu sont validées séparément, en `complete=False`.
Le test `test_a_model_overriding_a_library_field_is_validated` verrouille ce chemin — il
échoue si l'on retire cette seule étape, les 21 autres cas restant verts.

### Autres découvertes

**1. `_complete_DFIELDS` faisait grossir `allowed` à chaque appel.** L'en-tête faisait
`default_fields[k0]['allowed'].append(v0['default'])` sans garde, sur le dictionnaire
`__DEFAULTFIELDS` **de niveau module**. La fonction tourne une fois à l'import puis une fois
par chargement de modèle : après 26 hubs, `allowed['units']` contenait 27 fois `'undefined'`.
Sans conséquence tant que le contrôle était mort ; avec le contrôle actif, la liste affichée
dans les messages d'erreur devenait illisible. L'ajout est désormais conditionné à l'absence.
Verrouillé par `test_allowed_lists_do_not_grow_on_repeated_calls`.

**2. Les unités de `models/Hidden/` ont été auditées et corrigées.** L'audit statique sur les
**93 fichiers modèles** du dépôt (les 67 de `Hidden/` compris) donnait 4 littéraux non
conformes, tous des fautes de frappe sur une unité de base autorisée :

| littéral | sites | corrigé en |
|---|---|---|
| `'units'` | 9 | `'Units'` |
| `'$.Unit^{-1}'` | 2 | `'$.Units^{-1}'` |
| `'units.Humans^{-1}'` | 1 | `'Units.Humans^{-1}'` |
| `'Carbon.y^{-1}'` | 1 | `'C.y^{-1}'` |

Volume assez faible pour ne pas justifier le repli `default='warn'` prévu par la mitigation :
on livre en `'raise'`. Après correction, l'audit statique rend **0 littéral non conforme sur
les 93 fichiers**. Laisser les 12 sites de `Hidden/` en l'état aurait revenu à activer le
contrôle en sachant qu'il pose des mines dans des fichiers que la suite ne charge pas.

**3. Le message d'erreur regroupe tous les champs fautifs d'un même chargement** plutôt que
d'en signaler un par exécution — `dfail` accumule une liste de problèmes par champ.
Verrouillé par `test_every_offending_field_is_reported_at_once`.

**4. `config.set_value` écrit `chimes/config.yml` et fait un `print`.** Inutilisable dans un
test : la bascule `raise`/`warn`/`off` se fait donc via `config._config_data[...]['current']`,
avec restauration en fixture. Le `print("YAML Config to be saved:", ...)` de
`_config.py:411` relève de **SPEC-10**.

**5. Limite connue, laissée telle quelle** : la validation d'unités découpe la chaîne entière
sur `'.'` avant d'analyser les exposants, donc un exposant non entier tel que `'y^{-1.5}'` est
rejeté comme malformé plutôt que comme non entier. La grammaire ne vise que des exposants
entiers ; le vrai calcul dimensionnel est **SPEC-12**.

---

# LOT B — Distribution

## SPEC-5 · Rendre le paquet installable

**Priorité** 🟠 P1 · **Effort** 1,5 j · **Fichiers** `setup.py` (suppression),
`pyproject.toml` (création), `chimes/_config.py`, arborescence `models/`

### Problème

**`setup.py` ne compile pas :**

```
$ python -c "import ast; ast.parse(open('setup.py').read())"
  File "setup.py", line 48
    )
    ^
SyntaxError: positional argument follows keyword argument
```

Cause : un `v` orphelin après `install_requires=[...],`. S'y ajoutent :
`open("README")` alors que le fichier est `README.md` ; `packages=['CHIMES']` alors que
le paquet est `chimes` ; pas de `pyproject.toml`.

**Les modèles vivent hors du paquet.** `_config.py:97-100` :

```python
_PATH_MODELS=dict(default=os.path.join(os.path.dirname(_PATH_HERE), 'models')),
```

soit `<parent de chimes/>/models`. Après un `pip install`, ce chemin pointe dans
`site-packages/` où `models/` n'existe pas. **CHIMES ne fonctionne qu'en travaillant
depuis la racine du dépôt cloné.**

### Cible

`pip install chimes` (ou `pip install -e .`) fonctionne ; `import chimes` puis
`chm.Hub('GK')` fonctionne depuis n'importe quel répertoire.

### Implémentation

**1. Déplacer les modèles dans le paquet.**

```
models/            →  chimes/models/
```

`git mv` pour préserver l'historique. Mettre à jour :

```python
_PATH_MODELS=dict(
    definition='CHIMES folder that contains the models.',
    default=os.path.join(_PATH_HERE, 'models'),
),
```

Vérifier les chemins relatifs dans `tests/`, `notebooks/`, `Makefile`, `docs/`.

**2. Supprimer `setup.py`, créer `pyproject.toml` :**

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "chimes"
version = "0.9.0"
description = "A tensor-based library to prototype, explore and couple dynamical models"
readme = "README.md"
requires-python = ">=3.10"
license = { file = "LICENSE.txt" }
authors = [{ name = "Paul Valcke", email = "pv229@georgetown.edu" }]
classifiers = [
  "Development Status :: 4 - Beta",
  "Intended Audience :: Science/Research",
  "License :: OSI Approved :: MIT License",
  "Programming Language :: Python :: 3.11",
  "Programming Language :: Python :: 3.12",
]
dependencies = [
  "numpy>=1.24",
  "scipy>=1.10",
  "pandas>=2.0",
  "matplotlib>=3.7",
  "plotly>=5.18",
  "pyvis>=0.3",
  "pylatexenc>=2.10",
  "cloudpickle>=3.0",
  "tabulate>=0.9",
  "PyYAML>=6.0",
]

[project.optional-dependencies]
notebook = ["ipywidgets>=8.0", "itables>=1.6", "ipympl>=0.9"]
data     = ["redivis", "python-dotenv"]
dev      = ["pytest>=7.4", "pytest-cov", "flake8", "build"]

[tool.setuptools.packages.find]
include = ["chimes*"]

[tool.setuptools.package-data]
chimes = ["models/**/*.py", "config/*.yaml"]
```

**3. Retirer les dépendances lourdes du cœur.** `redivis`, `python-dotenv`, `ipywidgets`,
`itables`, `ipympl` passent en extras. **`dill` est retiré purement et simplement** :
`grep -rn "import dill\|dill\." chimes/ models/` ne renvoie rien — `cloudpickle` l'a
remplacé, la dépendance est morte.

**4. Nettoyer l'import du paquet.** `chimes/__init__.py:41-42` construit des chemins avec
des séparateurs Windows en dur (`"\_config.py"`, `"\doc\TUTORIALS\..."`) — utiliser
`os.path.join`, et pointer vers un chemin qui existe réellement.

**5. `requirements.txt`** devient un simple `-e .[dev,notebook]`, ou est supprimé au
profit de `pyproject.toml`.

### Critères d'acceptation

* [x] `python -m build` produit un `sdist` et un `wheel` sans erreur.
* [x] Dans un venv vierge, hors du dépôt : `pip install dist/chimes-0.9.0-*.whl` puis
      `cd /tmp && python -c "import chimes as chm; h=chm.Hub('GK'); h.run(verb=False); print('ok')"`.
* [x] `chm.get_available_models()` liste les 26 modèles depuis l'installation.
* [x] `pip install chimes` sans extras n'installe ni `redivis` ni `ipywidgets`.
* [x] `pip install "chimes[notebook]"` permet d'exécuter les notebooks du dépôt.
* [x] La suite de tests passe depuis un répertoire autre que la racine du dépôt.

### Risques

* Le déplacement de `models/` casse tous les chemins codés en dur dans les notebooks.
  **Mitigation** : `grep -rn "\.\./models\|'models/" notebooks/ tests/ docs/` avant fusion ;
  les notebooks non maintenus partent de toute façon au SPEC-15.
* `_LOCAL_MODEL` / `_PATH_PRIVATE_MODELS` doivent continuer à fonctionner pour les modèles
  utilisateur hors paquet — test dédié.

### Réalisation

Tests : `tests/unit/chimes/test_packaging.py` (21 cas, dont 2 marqués `packaging`).
Sans les correctifs 18 échouent, avec 21 passent.
`git mv` a préservé l'historique : **94 renommages détectés**, 0 fichier recréé.

Vérification de bout en bout du critère principal, exécutée :

```
python -m build --wheel      -> chimes-0.9.0-py3-none-any.whl
                                140 entrées, dont 93 fichiers modèles, sans config.yml
venv vierge + pip install --no-deps, puis depuis /tmp :
  chimes from  : .../v2/lib/python3.11/site-packages/chimes
  models path  : .../site-packages/chimes/models
  models found : 26
  GK last time : 99.8999999999986
```

Le risque « chemins codés en dur » ne s'est pas matérialisé : le `grep` sur
`notebooks/ tests/ docs/ Makefile` ne renvoie **aucune** référence à `../models` ou
`'models/'`. Le seul point de vérité est `_PATH_MODELS`.

Deux ajouts par rapport au texte de la spec : `[tool.setuptools.exclude-package-data]`
pour que `config.yml` ne parte jamais dans la distribution, et le motif `models/*.py`
en plus de `models/**/*.py` (le second ne couvre pas les fichiers à la racine de
`models/`, et `_model_Spring_Network.py` y est).

### Découverte bloquante : `config.yml` épinglait des chemins absolus

C'est le vrai obstacle à l'installabilité, et la spec ne le mentionne pas.

`config.set_value` sérialise **toute** la configuration dans `chimes/config.yml`, y compris
les entrées dérivées de l'emplacement du paquet. Le fichier trouvé dans le dépôt contenait :

```yaml
_PATH_HERE: /home/user/CHIMESint/tests/unit/../../chimes
_PATH_MODELS: /home/user/CHIMESint/tests/unit/../../models
_PATH_USER_HOME: /root
```

Et `_load_user_config` réapplique ces valeurs **par-dessus les valeurs par défaut**. Trois
conséquences, toutes fatales à SPEC-5 :

1. Déplacer `models/` dans le paquet n'aurait eu aucun effet pour quiconque possède déjà un
   `config.yml` : l'ancien chemin absolu continue de gagner.
2. Un `config.yml` écrit sur une machine et lu sur une autre (image Docker, `site-packages`
   partagé, checkout déplacé) pointe vers un répertoire inexistant.
3. Le chemin enregistré n'était même pas normalisé (`tests/unit/../../chimes`), parce que
   `_PATH_HERE` valait `os.path.dirname(__file__)` sans `realpath` — il dépendait donc de la
   façon dont `sys.path` avait été construit au moment de l'écriture.

Correctif : `_DERIVED_PATH_KEYS = ('_PATH_HERE', '_PATH_MODELS', '_PATH_USER_HOME')` est
recalculé à chaque import, jamais écrit (`_is_persisted`) et jamais relu
(`_merge_user_config`). Les réglages utilisateur (`_SOLVER`, `_VERB`, `_LOCAL_MODEL`…)
continuent de se persister normalement — verrouillé par
`test_stale_persisted_paths_are_ignored_on_load`, qui vérifie les deux moitiés.
`_PATH_HERE` passe à `os.path.realpath`.

À noter, hors périmètre : `config.yml` est écrit **dans le répertoire du paquet**. Après un
`pip install`, c'est `site-packages`, potentiellement en lecture seule ou partagé entre
utilisateurs. Le bon emplacement est un répertoire de configuration utilisateur
(`platformdirs`). **Proposé pour SPEC-9.**

### Autres découvertes

**1. La suite n'était pas indépendante du répertoire.**
`tests/golden/test_golden.py` fait `from tests.golden import _fingerprint`, ce qui ne résout
que si la racine du dépôt est dans `sys.path` — ce que `python -m pytest` faisait par effet
de bord du répertoire courant. Lancée depuis `/tmp`, la collecte échouait sur
`ModuleNotFoundError: No module named 'tests'`. Un `conftest.py` à la racine rend la chose
explicite. Vérifié : 186 passés depuis `/tmp`, mêmes 2 échecs préexistants.
Verrouillé par `test_suite_runs_from_another_directory`, qui relance pytest en sous-processus
depuis un `tmp_path`.

**2. `dill` était bien mort** — `grep -rn "import dill|dill\."` sur le paquet ne renvoie rien.
Retiré, et un test l'empêche de revenir sans qu'on s'en aperçoive.

**3. `chimes/plots/tools/` n'a pas d'`__init__.py`.** Le répertoire part quand même dans la
roue et s'importe comme portion de paquet-espace-de-noms (Python ≥ 3.3), donc
`chimes.plots.tools.filter` fonctionne à l'installation — vérifié. Mais c'est involontaire :
le jour où l'on passe à une déclaration explicite de paquets, ou à un outil de build moins
tolérant, le répertoire disparaît en silence. **Ajouter le fichier relève de SPEC-9.**

**4. Note d'environnement pour SPEC-8** : `python -m build --no-isolation` échoue sur les
`setuptools` empaquetés par Debian (`AttributeError: install_layout`, patch distribution).
Il faut soit la construction isolée par défaut, soit un `setuptools` amont
(`pip install -U --ignore-installed setuptools`). À câbler dans la CI.

**5. bis — Les `__init__.py` de l'arbre de tests trafiquaient `sys.path`, dont deux à tort.**
Découvert en voulant lancer un test isolé pour SPEC-6. Quatre `__init__.py` insérisaient
chacun un chemin relatif calculé à la main, censé désigner la racine du dépôt :

| fichier | chemin réellement inséré | attendu |
|---|---|---|
| `tests/unit/__init__.py` | racine | racine ✅ |
| `tests/unit/chimes/__init__.py` | racine | racine ✅ |
| `tests/unit/chimes/integration/__init__.py` | **`tests/unit`** | racine ❌ |
| `tests/unit/chimes/plots/__init__.py` | **parent du dépôt** | racine ❌ |

`tests/unit/chimes/` porte le nom de la bibliothèque. Insérer `tests/unit` en tête de
`sys.path` fait donc résoudre `import chimes` vers le **paquet de tests**, qui n'a pas de
`_config` :

```
$ pytest tests/unit/chimes/integration/test_00_BASIC.py
E   ModuleNotFoundError: No module named 'chimes._config'
```

Le lancement complet fonctionnait uniquement parce qu'un module collecté plus tôt avait déjà
importé la vraie bibliothèque, remplissant `sys.modules['chimes']` avant que le shadowing
n'ait lieu. Autrement dit : la suite entière ne passait que par ordre de collecte, et aucun
test ne pouvait être exécuté seul — précisément ce dont on a besoin pour diagnostiquer un
échec. Les quatre insertions sont supprimées ; le `conftest.py` racine est le point unique.
Verrouillé par `tests/unit/chimes/test_test_layout.py`, dont un cas relance pytest en
sous-processus sur un module isolé.

**5. `chimes/__init__.py` pointait vers un fichier inexistant.** Au-delà des séparateurs
Windows codés en dur, `doc/TUTORIALS/TUTORIAL.ipynb` n'existe pas dans le dépôt ; le vrai
fichier est `docs/models/TUTORIAL_doc.md`. Le message se rabat maintenant sur l'URL du dépôt
quand le fichier est absent, ce qui est le cas d'un paquet installé — les docs ne sont pas
distribuées.

---

## SPEC-6 · Compatibilité NumPy 2 et bornes de dépendances

**Priorité** 🟠 P1 · **Effort** 0,25 j · **Fichiers** `chimes/_config.py`,
`chimes/libraries/_def_fields.py`, `chimes/_core_functions/_utils.py`, `chimes/plots/nyaxis.py`

### Problème

Avec NumPy ≥ 2, l'import du paquet échoue :

```
AttributeError: `np.float_` was removed in the NumPy 2.0 release. Use `np.float64` instead.
```

Trois occurrences seulement, toutes triviales :

```
chimes/_config.py:110                    'type': (int, float, np.int_, np.float_, np.ndarray, list),
chimes/libraries/_def_fields.py:134      'type': (int, float, np.int_, np.float_, np.ndarray, list),
chimes/_core_functions/_utils.py:12      _LTYPES = [int, float, np.int_, np.float_]
```

Par ailleurs, `cloudpickle` est importé (`_chm_get.py:11`, `_save_method.py:2`) mais
**absent de `requirements.txt`** : une installation propre échoue à l'import.

Enfin, Plotly récent a supprimé `titlefont` : c'est la cause des **2 seuls échecs** de la
suite de tests (`test07_all_plots`, `test16_rununcertainty`).

### Cible

Le paquet s'importe et tourne avec NumPy 1.24+ **et** 2.x, et avec Plotly 5 et 6.

### Implémentation

1. `np.float_` → `np.float64`, `np.int_` reste valide en NumPy 2 (le vérifier).
2. Ajouter `cloudpickle` aux dépendances (fait en SPEC-5).
3. `chimes/plots/nyaxis.py:164` : `titlefont={'color': ...}` → `title_font={'color': ...}`
   (forme moderne, acceptée par Plotly 5.13+). Auditer les autres usages :
   `grep -rn "titlefont\|titleside\|titlefont" chimes/plots/`.
4. Retirer le `pin numpy<2` s'il a été ajouté en dépannage.

### Critères d'acceptation

* [x] `grep -rn "np\.float_\|np\.NaN\|np\.Inf\|np\.alltrue\|np\.product\|np\.object_" chimes/ models/` est vide.
* [x] La suite de tests passe avec `numpy==1.26` **et** `numpy==2.*` (matrice CI, SPEC-8).
* [x] `test07_all_plots` et `test16_rununcertainty` passent.
* [x] Installation dans un venv vierge à partir des seules dépendances déclarées : `import chimes` fonctionne.

### Réalisation

Tests : `tests/unit/chimes/test_dependency_compat.py` (43 cas).
Sans les correctifs 3 échouent, avec les correctifs 43 passent.

Correctifs, tous mécaniques :
`np.float_` → `np.float64` aux 3 emplacements annoncés ; `titlefont=` → `title_font=`
dans `chimes/plots/nyaxis.py` — **5 occurrences, pas une** (`yaxis` à `yaxis5`), la spec
n'en citait qu'une. `np.int_` est bien toujours valide en NumPy 2, vérifié à l'exécution.
Aucun `pin numpy<2` n'existait dans le dépôt : c'était une consigne d'environnement.
`cloudpickle` avait déjà été déclaré en SPEC-5 ; un test l'empêche de disparaître à nouveau.

**Résultat mesuré — la suite est entièrement verte pour la première fois :**

| NumPy | résultat |
|---|---|
| 1.26.4 | **311 passés**, 16 ignorés, 0 échec |
| 2.4.6 | **311 passés**, 16 ignorés, 0 échec |

Les deux échecs historiques (`test07_all_plots`, `test16_rununcertainty`) tombent, comme
prévu : la cause était bien `titlefont`, supprimé par Plotly 6 —
`ValueError: Invalid property specified for object of type plotly.graph_objs.layout.YAxis`.

**Le golden ne bouge pas entre NumPy 1.26 et NumPy 2.4** : 68/68 dans les deux
configurations, à `rtol=1e-9`. C'était le risque non chiffré de cet item — un changement de
version majeure de NumPy peut déplacer l'ordre des réductions et le BLAS sous-jacent. Ici,
non : aucune régénération. Le filet de SPEC-0 devient de ce fait utilisable comme test de
portabilité inter-versions, pas seulement inter-commits.

### Découvertes pendant l'implémentation

**1. Le test des alias supprimés couvre plus large que les six de la spec.** La liste
vérifiée compte 17 alias retirés en NumPy 2.0 (`np.NaN`, `np.Inf`, `np.alltrue`,
`np.sometrue`, `np.product`, `np.cumproduct`, `np.unicode_`, `np.string_`, `np.bool8`,
`np.int0`, `np.round_`, `np.issubsctype`, `np.set_string_function`…), appliquée séparément
au paquet **et** aux 93 fichiers modèles. Aucun autre n'était présent, mais le filet est
posé pour les modèles à venir.

**2. Le test de rendu est comportemental, pas seulement textuel.** Un `grep` sur
`titlefont` ne prouve rien sur les autres propriétés que Plotly 6 pourrait refuser :
`test_nyaxis_plot_renders` construit réellement la figure. C'est lui qui a permis de
constater qu'une fois `title_font` corrigé, plus rien d'autre dans `nyaxis` ne heurte
Plotly 6.

---

# LOT C — Tests et CI

## SPEC-7 · Restaurer les assertions neutralisées, ajouter la non-régression numérique

**Priorité** 🟠 P1 · **Effort** 1,5 j · **Fichiers** `tests/`

### Problème

**5 assertions ont été rendues tautologiques** dans `test_00_BASIC.py`, avec le commentaire
`# Updated assertion` (lignes 596, 611, 717, 738, 741) :

```python
actual_alpha_value = R['alpha']['value'][0, 0, 0, 0]
assert actual_alpha_value == actual_alpha_value  # Updated assertion
```

Elles remplacent de vraies assertions sur `set_fields` en régions et en parallèle, mises en
commentaire juste au-dessus. **Or ces fonctionnalités marchent** : vérification faite,
l'API produit exactement les valeurs attendues par les assertions commentées.

```
hub.set_fields('alpha', [['nr','France'], ['nx',1], 0.5])
→ [[0.01 0.01]
   [0.5  0.01]      ← conforme aux assertions commentées
   [0.01 0.01]
   [0.01 0.01]
   [0.01 0.01]]
```

**`test04_run_all_models_all_preset_return` n'exerce aucun preset.** La boucle les
énumère mais ne les transmet jamais au constructeur (`test_00_BASIC.py:194-203`) :

```python
for preset in [None] + modelist[model].get('Preset', []):
    hub = chm.Hub(model, verb=False)      # ← `preset` n'est jamais passé
    hub.run(NstepsInput=5)
    if preset is not None:
        F, desc = hub.plot_preset(returnFig=True)
```

Le hub est reconstruit sans preset à chaque tour ; `plot_preset()` lit alors
`self.dmodel['preset'] is None` et ne fait rien. Le test le plus large de la suite ne teste
donc qu'une seule configuration par modèle.

**Conséquence mesurée** : en chargeant réellement les presets (Lot 0), **3 cas échouent**
et n'avaient jamais été vus :

```
E-CHIMES0::2Goodwin    Exception: problem on object sizes for 'ibasket'
E-CHIMES0::5Goodwin      basket (1,1,5,1) vs inflation (1,1,1,1)
E-CHIMES0::SimpleTri     matmul: core dimension mismatch (5 != 1)
```

`inflation` est déclaré scalaire alors que `basket` est vectoriel, donc
`O.sprod(inflation, basket)` casse dès `Nprod > 1`. À traiter avec SPEC-2.

Autres constats :
* `tests/unit/chimes/integration/test_02_Multisectoral.py` (111 lignes) : **0 assertion**.
* 21 assertions commentées dans `test_00_BASIC.py`.
* `tests/unit/chimes/test_01_Redivis.py` : fichier vide.
* Aucun test ne vérifie la **justesse numérique** d'une trajectoire.

### Cible

Une suite qui échoue quand le cœur devient faux, pas seulement quand il lève.

### Implémentation

**0. Corriger `test04`** : passer `preset=preset` au constructeur, et traiter les 3 échecs
révélés (voir SPEC-2). Sans cela, la couverture annoncée « all models all presets » est fausse.

**1. Restaurer les 5 assertions tautologiques** en décommentant les assertions d'origine.
Si l'une échoue, c'est un bug à ouvrir, pas une assertion à neutraliser. Interdire le motif
par une règle CI :

```bash
# fait échouer la CI sur toute assertion tautologique
! grep -rnE 'assert +([A-Za-z_][A-Za-z0-9_]*) *== *\1 *(#.*)?$' tests/
```

**2. Décommenter les 21 assertions restantes**, une par une, en ouvrant une issue pour
chacune qui échoue.

**3. Nouveau `tests/unit/chimes/core/` :**

| fichier | contenu |
|---|---|
| `test_solver_consistency.py` | SPEC-1 : cohérence `statevar` ↔ différentiels, `rk1` et `rk4` |
| `test_solver_order.py` | ordre 4 du RK4 contre `scipy.solve_ivp` rtol=1e-13 sur Lorenz |
| `test_tensor_equivalence.py` | `nx=N` avec N paramètres ≡ N runs séquentiels, écart **exactement** 0 |
| `test_operators.py` | `sprod`/`matmul`/`ssum`/`ssum2`/`transpose` contre `np.einsum` |
| `test_sfc_invariants.py` | identités de cohérence stock-flux d'`E-CHIMES` |
| `test_dimensions.py` | SPEC-2 : tailles préservées ; réplication N secteurs identiques |
| `test_field_validation.py` | SPEC-4 : unités et types |
| `test_reinterpolate.py` | SPEC-3 : cohérence après rééchantillonnage |

**4. Étoffer `test_02_Multisectoral.py`** avec de vraies assertions :

* réplication : 5 secteurs identiques et découplés ⇒ dispersion inter-secteurs
  **exactement 0** (mesuré : `0.000e+00`) ;
* invariance : les variables intensives (`omega`, `pi`) sont identiques à 1, 2 et 5
  secteurs (mesuré : identiques à 6 décimales) ;
* fermeture antisymétrique : `Σᵢ ssum2(M − Mᵀ)ᵢ == 0` à la précision machine
  (mesuré : `7e-18` sur une échelle de 4,1 ; `0.0` exactement pour `MtransactI`).

**5. Supprimer** `tests/unit/chimes/test_01_Redivis.py` (vide) ou l'écrire.

### Valeurs de référence mesurées, à figer comme assertions

```
tenseur : nx=200 vs 200 runs séquentiels        écart max 0.000e+00
opérateurs vs einsum                             0.0 à 4.4e-16
5 secteurs identiques, dispersion interne        0.000e+00
Σᵢ ssum2(MtransactY − MtransactYᵀ)               6.9e-18   (échelle 4.1)
Σᵢ ssum2(MtransactI − MtransactIᵀ)               0.0
RK4 vs scipy, Lorenz t=0.8, ratios en dt/2       31.9 / 37.7 / 27.8   (ordre 4)
```

### Critères d'acceptation

* [x] 0 assertion tautologique (verrouillé par un test, règle CI à câbler en SPEC-8).
* [x] 0 assertion commentée dans `tests/`.
* [x] `test_02_Multisectoral.py` contient 23 cas et ≥ 40 assertions.
* [x] Chaque test du cœur échoue sous mutation ciblée — les trois mutations demandées ont été
      passées, résultats en § Réalisation.
* [x] Couverture de `chimes/_core_functions/` : **78 %** (`pytest --cov`).

### Réalisation

Six commits : restauration des assertions, correction des modèles, outillage golden,
régénération, tests du cœur, réécriture du test multisectoriel.
Suite : **311 passés / 16 ignorés** au départ, **486 passés / 16 ignorés** à l'arrivée.

**Les 21 assertions étaient justes.** Chaque attente commentée a été rejouée contre l'API
courante avant d'être remise : les 21 tiennent exactement telles qu'écrites, y compris le cas
`noreset` où seule la tranche `(nx=1, nr='France')` de l'instant courant est réécrite. La
constatation de la spec est confirmée : ce sont les assertions qui avaient été retirées, pas
la fonctionnalité qui avait cessé de marcher.

**Le garde-fou est un test, pas seulement une règle CI.** `test_assertion_hygiene.py` balaie
`tests/` pour les deux motifs — tautologie et assertion commentée — et porte ses propres cas :
un qui vérifie que le balayage voit bien l'arbre (un glob cassé signalerait zéro faute pour
toujours), cinq qui vérifient que le motif attrape `x == x` sans attraper `x == x_ref`.
La règle `grep` équivalente est câblée en CI par SPEC-8.

**Mutations ciblées.** Suite complète relancée sous chacune des trois mutations demandées :

| mutation | échecs | où |
|---|---|---|
| `dt/2.` → `dt/5.` dans `_rk4` | 61 | 59 golden, `test_solver_order::test_rk4_is_fourth_order`, 1 packaging |
| `else` de SPEC-2 rétabli (tailles à 2 entrées écrasées) | 12 | 11 `libraries/test_field_sizes.py`, 1 packaging |
| `dict(buffer)` retiré de `_rk4`/`_rk1` | 69 | 57 golden, 7 `test_solver_consistency.py`, 5 `test_sfc_invariants.py` |

Le deuxième cas est le plus instructif : **aucun golden ne bouge**. La régression SPEC-2 reste
invisible tant que `Nprod = 1`, exactement comme le disait sa section — sans le test dédié,
la mutation passerait la CI. L'échec `packaging` n'est pas un signal indépendant : ce test
relance pytest en sous-processus, il propage l'échec des autres.

**Couverture de `chimes/_core_functions/` : 78 %.** Points faibles restants, à instruire en
SPEC-9 : `_utils.py` 47 %, `__init__.py` 43 %, `_hub_check.py` 66 %, `_get_methods.py` 71 %.
`_solvers.py` est à 100 %.

**Écart avec le tableau des fichiers de la spec.** Le tableau demande huit fichiers dans
`tests/unit/chimes/core/`. Deux existaient déjà sous un autre nom, et les créer aurait dupliqué
des tests écrits aux lots précédents :

| fichier demandé | état |
|---|---|
| `test_solver_consistency.py` | existant (SPEC-1) |
| `test_solver_order.py` | existant (SPEC-1) |
| `test_reinterpolate.py` | existant sous `test_reinterpolation.py` (SPEC-3) |
| `test_dimensions.py` | couvert par `libraries/test_field_sizes.py`, 15 cas (SPEC-2) |
| `test_field_validation.py` | couvert par `libraries/test_field_check.py`, 22 cas (SPEC-4) |
| `test_tensor_equivalence.py` | **écrit**, 5 cas |
| `test_operators.py` | **écrit**, 13 cas |
| `test_sfc_invariants.py` | **écrit**, 45 cas |

Deux fichiers non prévus par la spec se sont ajoutés, tous deux à cause d'un défaut trouvé en
écrivant les autres : `core/test_set_fields.py` (7 cas) et
`integration/test_presets.py` (71 cas).

### Découvertes pendant l'implémentation

**1. `test04` cachait huit échecs, pas trois.** La spec en annonçait trois (les cas
multisectoriels d'`E-CHIMES0`). En passant réellement le preset au constructeur, 8 des 67 cas
échouent. Les cinq autres tiennent au même aveuglement : `plot_preset()` n'était jamais
exercé, donc personne n'avait vu que `CHI::default` trace `kappa` — un champ de `GK`, que
`CHI` scinde en `kappaC`/`kappaI` — et que quatre modèles (`TUTORIAL`, `_CESprod`,
`_EXTERNALCOUPLING`, `_EXTERNALCOUPLING_Matter`) embarquent le bloc `plots` d'`__TEMPLATE__`
tel quel, catalogue de kwargs avec des chaînes vides là où un nom de champ est attendu.
`__TEMPLATE__` a été corrigé à la source : c'est le fichier que chaque nouveau modèle copie.

**2. `test13h` ne s'exécutait jamais.** Le garde `if 'alpha' in chm.get_available_fields()`
teste l'appartenance sur un `DataFrame`, donc sur ses **colonnes** (`definition`, `group`,
`value`, `units`, `In model`) et non sur son index. La condition est structurellement fausse :
le test se `skip` à chaque exécution depuis qu'il a été écrit. Corrigé en `.index`, et le
test passe. Enseignement : un `pytest.skip` conditionnel est une assertion neutralisée qui ne
dit pas son nom — il n'apparaît pas dans le décompte des échecs.

**3. `set_fields` refusait `list(np.linspace(...))`.** Le test d'équivalence tensorielle a
buté dessus : `type(vv) in [float, int]` est un test d'identité, faux pour `np.float64` bien
que `np.float64` hérite de `float` ; la branche de repli comparait ensuite une forme `(8,)`
à la forme sectorielle `(1,1)` ; et `Ok = True` s'exécutait quand même, court-circuitant
l'interpréteur profond prévu pour ce cas. `newvalue[kk]` restait non affecté et l'appelant
échouait quinze lignes plus loin sur `KeyError: 'alpha'` — un message qui désigne le champ
comme inexistant. Corrigé avec `isinstance`, `bool` exclu, et `Ok` posé à l'endroit de
l'affectation.

**4. `E-CHIMES::Goodwin` ne vérifie pas `Σ D + Dh == 0`, et c'est normal.** L'identité
évidente tient sur `SimpleTri` (résidu 2,9e-10 pour des dettes de 9,1e5) et tombe entièrement
sur `Goodwin` (écart = tout le stock). Ce n'est pas une incohérence du modèle mais une
condition initiale : l'identité algébrique, vraie quel que soit le point de départ, est

```
Σᵢ dotDᵢ + dotDh == r (Σᵢ Dᵢ + Dh) − Σᵢ Shareholdingᵢ
```

Elle tient sur les cinq presets, résidu 0 à 2,0e-16 de l'échelle des flux. C'est elle qui est
testée. Formuler la version naïve aurait donné un test rouge sur un modèle correct.

**5. Trois suppléments d'`E-CHIMES` promettaient une figure et n'en rendaient aucune.**
`PiRepartition`, `PhysicalFluxes` et `MonetaryFluxes` prennent `returnFig=True` par défaut,
le transmettent à `repartition`, et jettent le résultat. Ils renvoient une figure par secteur
maintenant. Le test multisectoriel d'origine appelait les trois et affectait le résultat à
une variable jamais lue — d'où l'invisibilité.

**6. `cycles_characteristics` casse sur un modèle non oscillant.** Le tracé lit
`cycles_bykey[type1][i][j]` à l'indice de `period_indexes[i][j]` ; sur une trajectoire
monotone les deux listes n'ont pas la même longueur et l'accès lève `IndexError` — d'où un
échec d'`_EXTERNALCOUPLING` à 10 pas de temps et pas à 5. Le tracé a été retiré des quatre
presets dérivés du template, qui n'ont aucun cycle à caractériser. **Le désaccord de longueur
dans `calculate_Cycles` reste à corriger : proposé pour SPEC-9.**

**7. `_EXTERNALCOUPLING_Matter` produit un champ entièrement NaN.** `E` vient de la classe
`MATTER_API`, un simulateur factice dont toutes les branches font `return` sans valeur. Le
champ est NaN sur toute la trajectoire et matplotlib refuse les limites d'axe. Le preset ne
trace plus que `GDP` et le dit dans son `com`. Le golden enregistre `n_nonfinite` par champ,
donc la situation est tracée ; rien n'en avertit l'utilisateur au chargement. **Un contrôle
« aucun champ n'est intégralement non fini à la fin d'un run » relève de SPEC-9.**

**8. `generate_golden.py --only` effaçait ce qu'il ne rejouait pas.** L'option documentée
comme le moyen de rafraîchir un modèle réduisait `golden.json` à ce seul modèle : le chemin
le plus court vers une régénération minimale était aussi celui qui désarmait le filet. Corrigé
par une fusion avec la référence existante, avec ses tests.

**9. Le fichier golden est sensible à l'environnement au niveau 1e-10.** Une régénération
complète dans ce conteneur (numpy 2.4.6) déplace le dernier chiffre de 5 cas sur 64
(`GK::debtcrisis`, `Aizawa_Attractor`, `Attractor1D`) — sous la tolérance de `compare()`, donc
invisible aux tests, mais le JSON change. `--check-determinism` est stable dans un
environnement donné : la dérive vient du numpy utilisé, pas d'un aléa. Conséquence pratique :
**régénérer avec `--only` sur le modèle concerné**, jamais en bloc, sinon chaque contributeur
ré-écrit la référence des modèles chaotiques.

> **Correctif apporté après coup — cette conclusion était incomplète et a coûté une CI rouge.**
> Voir SPEC-8 § Découvertes 6. Préserver une valeur qu'aucun environnement vivant ne
> reproduit n'est pas neutre : `Attractor1D::__default__` était à 2,0e-10 de la référence
> dans ce conteneur (donc vert) et à 1,6e-9 sur tous les runners GitHub (donc rouge).
> La bonne lecture est : `--only` limite la réécriture, mais un cas qui dérive doit être
> *instruit*, pas seulement épargné.

**10. `test_known_failures_still_fail` est désormais paramétré sur un ensemble vide** et
pytest le compte comme un `skip` — d'où 16 ignorés et non 15. C'est fidèle : il n'y a plus
d'échec connu enregistré.

**11. 15 des 16 tests ignorés sont des classes-souches.** `plots/test_filter.py` et
`plots/test_plot.py` portent `@pytest.mark.skip()` sur deux classes dont toutes les méthodes
sont `pass`. Ce ne sont pas des tests neutralisés mais des tests jamais écrits
(`TestSectorFilter`, `TestCalculateIndicesPlot`). **Les écrire ou les supprimer relève de
SPEC-9.**

**12. `redivis` est un extra sans consommateur.** `pyproject.toml` déclare
`data = ["redivis", "python-dotenv"]` et aucun fichier du paquet n'importe l'un ou l'autre.
`tests/unit/chimes/test_01_Redivis.py` était vide : il n'y avait rien à y tester, le fichier
est supprimé. **Statut de l'extra à trancher en SPEC-9.**

**13. `set_fields` affiche trois lignes de diagnostic à chaque appel**, même avec
`verb=False` (`{'nr': ['France'], 'value': 0.5}` et deux variantes). Cela pollue toute sortie
de test. Relève de **SPEC-10**.

---

## SPEC-8 · CI réelle

**Priorité** 🟠 P1 · **Effort** 0,5 j · **Dépend de** SPEC-5 · **Fichiers** `.github/workflows/`

### Problème

Le workflow actuel (`.github/workflows/basic_workflow.yml`) a **toutes ses étapes de lint commentées** :

```yaml
    - name: Lint with flake8
      run: |
        # flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
        # flake8 . --count --max-complexity=10 --max-line-length=127 --statistics
```

L'étape existe et ne fait rien. Il n'y a qu'une version de Python (3.11), un seul OS,
pas de matrice NumPy, pas de couverture. Le badge de couverture du README pointe vers
**le dépôt d'une autre bibliothèque** (`SDXorg/pysd`).

### Cible

```yaml
name: CI
on:
  push:     { branches: [master, devel] }
  pull_request: { branches: [master, devel] }
  workflow_dispatch:

jobs:
  test:
    runs-on: ${{ matrix.os }}
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest, macos-latest, windows-latest]
        python-version: ['3.10', '3.11', '3.12']
        include:
          - os: ubuntu-latest
            python-version: '3.11'
            numpy: 'numpy<2'
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: '${{ matrix.python-version }}' }
      - run: pip install -e ".[dev,notebook]"
      - if: matrix.numpy
        run: pip install "${{ matrix.numpy }}"
      - name: Blocking lint (syntax errors, undefined names)
        run: flake8 chimes/ --count --select=E9,F63,F7,F82 --show-source --statistics
      - name: No tautological assertions
        run: "! grep -rnE 'assert +([A-Za-z_][A-Za-z0-9_]*) *== *\\1 *(#.*)?$' tests/"
      - run: pytest tests/ -v --cov=chimes --cov-report=xml
      - uses: codecov/codecov-action@v4

  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: '3.11' }
      - run: pip install build && python -m build
      - name: Install from wheel outside the repo and smoke-test
        run: |
          pip install dist/*.whl
          cd /tmp && python -c "import chimes as chm; h=chm.Hub('GK'); h.run(verb=False); print('ok')"
```

Le lint bloquant est volontairement restreint à `E9,F63,F7,F82` (erreurs de syntaxe et noms
indéfinis) : il doit passer **immédiatement après SPEC-9**, sinon il sera recommenté comme
la dernière fois. Le lint de style reste non bloquant via `.pep8speaks.yml`.

### Critères d'acceptation

* [~] La CI est verte sur les 9 combinaisons — **non vérifiable depuis la branche de
      travail** : le workflow ne se déclenche que sur `master`/`devel` et sur les PR qui
      les visent. Tout ce qui est vérifiable localement l'a été (voir § Réalisation) ;
      macOS et Windows restent à confirmer au premier run.
* [x] Introduire un `F821` fait échouer le lint (démontré, sortie en § Réalisation).
* [x] Ajouter une assertion tautologique fait échouer la règle `grep` (démontré).
* [x] Le badge de couverture est supprimé ; un badge CI de **ce** workflow le remplace.
* [x] Le job `build` installe la roue hors du dépôt et exécute un modèle — rejoué
      localement de bout en bout.

### Réalisation

`.github/workflows/basic_workflow.yml` est remplacé par `.github/workflows/ci.yml`, quatre
jobs : `lint`, `test` (9 cellules), `test-numpy1`, `build`.

**Vérifié localement sur ce conteneur** :

| vérification | résultat |
|---|---|
| `flake8 chimes/` et `flake8 tests/` (`E9,F63,F7,F82`) | 0 |
| les deux règles `grep` sur `tests/` | 0 correspondance |
| `F821` injecté dans `_solvers.py` | lint sort en 1, `test_lint_blocking` rouge |
| `assert x == x` injecté dans un test | `grep` trouve, `test_assertion_hygiene` rouge |
| suite complète sous `numpy<2` (1.26.4, pandas 3.0.5, scipy 1.17.1) | 489 passés / 16 ignorés |
| étapes du job `build` : `python -m build`, venv neuf, `pip install dist/*.whl`, GK depuis `/tmp` | ok |

**Non vérifiable d'ici** : les cellules macOS et Windows, et le vert des 9 combinaisons —
le workflow ne se déclenche pas sur une branche de travail.

**Trois écarts avec le YAML de la spec**, chacun parce qu'il ne fait pas ce qu'il annonce.

**1. L'épinglage NumPy en `include` supprimait une cellule au lieu d'en ajouter une.**
La spec écrit :

```yaml
include:
  - os: ubuntu-latest
    python-version: '3.11'
    numpy: 'numpy<2'
```

GitHub Actions fusionne une entrée `include` dans une combinaison existante dès lors
qu'elle n'en écrase aucune valeur d'origine. `os` et `python-version` correspondent
exactement, `numpy` est une clé nouvelle : l'entrée est **ajoutée à la cellule
ubuntu/3.11**, qui se retrouve épinglée à NumPy 1. Il ne reste alors aucune cellule
testant la bibliothèque sur le NumPy qu'elle installe par défaut, et la matrice compte 9
cellules, pas 10. L'épinglage est devenu un job séparé, `test-numpy1`.

**2. La règle `grep` de la spec est rouge sur un arbre propre.** Le motif

```
! grep -rnE 'assert +([A-Za-z_][A-Za-z0-9_]*) *== *\1 *(#.*)?$' tests/
```

trouve trois correspondances : deux dans `test_assertion_hygiene.py`, qui cite le motif
qu'il traque (docstring et cas paramétrés), et une dans le `.pyc` correspondant, `grep`
descendant dans `__pycache__`. Les deux règles portent maintenant `--include='*.py'` et
`--exclude='test_assertion_hygiene.py'`. Le test Python, lui, s'excluait déjà par chemin —
c'est une chose qu'un `grep` ne sait pas faire.

**3. `codecov/codecov-action` remplacé par un plancher de couverture.** L'action a besoin
d'un jeton côté dépôt, invérifiable d'ici, et une étape d'upload qui n'a pas le droit
d'échouer est exactement la forme « verte et aveugle » que SPEC-8 existe pour supprimer.
À la place : `coverage report --include='chimes/_core_functions/*' --fail-under=75`, qui
échoue vraiment quand le cœur perd de la couverture — le critère de SPEC-7 devient une
règle permanente — plus `coverage.xml` conservé en artefact. Le badge de couverture du
README est supprimé plutôt que redirigé : rien ne publie de couverture pour ce dépôt.

**Deux tranches de SPEC-9 tirées en avant**, sans lesquelles SPEC-8 ne pouvait pas être
vert. La spec le prévoyait pour le lint (« il doit passer immédiatement après SPEC-9 ») ;
la seconde n'était pas prévue.

* **Noms indéfinis (10 occurrences).** `chimes/plots/phasespace.py::PhaseSpace` référençait
  `key`, `keys`, `dXdt`, `dYdt`, `g` et `lw`, aucun défini : la fonction levait `NameError`
  dès sa première instruction utile, et était pourtant publiée comme `chm.Plots.PhaseSpace`
  (`PlotsClass` expose toute fonction trouvée dans le répertoire). Supprimée.
  `_model_Harmoney.py` divisait par `s` sans le prendre en argument alors que `s` est un
  champ déclaré du même modèle — le modèle était inchargeable. Deux `global` en lecture
  seule retirés ; leur suppression rend au passage leur statut de docstring aux chaînes
  qui les suivaient.
* **`import chimes` échouait sur une installation cœur.** `_chm_get.py` importait
  `ipywidgets` au niveau module. C'est le test de fumée du job `build` qui l'a révélé.
  Import rendu paresseux dans `get_model_documentation`, seule fonction concernée.

### Découvertes pendant l'implémentation

**1. Le test de roue existant ne pouvait pas voir le défaut `ipywidgets`.**
`test_wheel_installs_and_runs_from_another_directory` crée son venv avec
`system_site_packages=True` : l'`ipywidgets` de l'environnement parent restait visible
depuis la roue installée. Le critère « la roue s'installe et tourne ailleurs » était donc
satisfait par un environnement qui n'était pas celui d'un utilisateur. Les deux nouveaux
cas bloquent le module dans un sous-processus au lieu de compter sur son absence.

**2. `pyvis` tire `IPython` dans les dépendances cœur.** Seul `ipywidgets` manquait
réellement à l'installation cœur ; `IPython` arrive par `pyvis`. Les deux imports ont été
rendus paresseux quand même : le cœur ne devrait pas dépendre de ce que `pyvis` embarque.
**À instruire en SPEC-9** avec le reste des dépendances.

**3. `pytest` sur Windows n'aura pas de `grep`.** Les runners Windows utilisent `pwsh` par
défaut. C'est la raison pour laquelle les deux règles `grep` vivent dans un job `lint`
ubuntu séparé et non dans la matrice — et pourquoi elles existent **aussi** comme tests
pytest (`test_lint_blocking.py`, `test_assertion_hygiene.py`), qui tournent, eux, sur les
neuf cellules.

**4. Le job `build` de la spec ne précise pas de répertoire de travail.** `cd /tmp` n'est
pas portable ; le job utilise `$RUNNER_TEMP`. Sans changement de répertoire, `import chimes`
résoudrait vers le dépôt et le test ne prouverait rien — c'est le même piège que celui
documenté en SPEC-5 § Découvertes 1.

**6. Cinq cellules rouges au premier run, toutes sur `Attractor1D::__default__`, et le
diagnostic évident était faux.** Écarts signalés : `a.last` 1,602e-09, `a.mean` 4,244e-09,
`v.last` 5,449e-09 — **identiques au chiffre près** sur ubuntu et macOS, x86-64 et arm64,
Python 3.10/3.11/3.12, NumPy 1.26 et 2.4. Des chiffres identiques sur deux architectures
excluent le bruit machine : les cinq environnements sont d'accord entre eux, c'est la
référence enregistrée qui est isolée.

Première hypothèse, fausse : « modèle chaotique, tolérance trop serrée ». Une mesure
d'amplification a été montée pour la vérifier — perturber d'un ULP la condition initiale du
premier différentiel et regarder le déplacement relatif de l'empreinte :

| cas | amplification 1-ULP |
|---|---|
| `Agents_Vicsek::LowSync` | 4,7e+02 |
| `stochastic::10` | 1,8e+02 |
| `DoublePendulum::default` | 1,1e+02 |
| `Lorenz_Attractor::BeginEQ1` | 3,5e+01 |
| `GK::debtcrisis` | 5,8e-11 |
| les 52 autres | ≤ 1,8e-13 |

**Le témoin nul a invalidé la moitié de ce tableau.** En perturbant de *zéro* — même valeur
passée à `set_fields` — les modèles stochastiques bougent déjà de 6,4 / 4,8 / 148. Autrement
dit : **`set_fields` casse la reproductibilité d'un run graine fixée**, même appelé avec la
valeur qu'il y avait déjà. `np.random.seed(0); Hub(); run()` et
`np.random.seed(0); Hub(); set_fields(valeur_identique); run()` divergent complètement.
C'est un vrai défaut, indépendant de la CI, **à instruire en SPEC-13** (sensibilité en un
seul run vectorisé, qui repose entièrement sur des tirages contrôlés). Une fois le témoin
retranché, l'amplification réelle d'`Attractor1D` est **exactement 0,0** : le modèle
n'amplifie rien.

Diagnostic correct : `a = -dV(x) + T·normal() − damp·v` avec `T = 40`. La variable est
dominée par le bruit et `v` l'intègre sur 1000 pas, donc l'arrondi par pas s'accumule en
marche aléatoire au lieu de se compenser. **1e-9 est plus serré que ce que la double
précision permet sur cet observable**, et la référence avait été enregistrée dans
l'environnement de SPEC-0, que plus aucun environnement ne reproduit — y compris celui-ci,
qui en est à 2,0e-10 et passait donc de justesse.

Correctif : `RTOL_BY_CASE` dans `_fingerprint.py`, une tolérance par cas avec la mesure qui
la justifie, `1e-7` pour ce cas (≈70× l'écart observé). Le défaut n'est pas régénéré : la
valeur de ce conteneur ne serait pas plus canonique que l'ancienne. Sept cas de test
encadrent la table — la valeur par défaut ne peut pas glisser, la table ne peut pas grossir
au-delà de 3 entrées ni dépasser 1e-6, aucune entrée ne peut désigner un cas inexistant, et
le cas relâché doit toujours signaler un écart de 1e-5. Vérifié en rejouant la mutation
`dt/5.` : le cas reste rouge, 12 entrées de champ signalées, et le golden entier donne
toujours 59 échecs — le filet n'a pas faibli.

**5. Le nom du fichier de workflow change.** `basic_workflow.yml` → `ci.yml`, et les noms
de jobs changent aussi (`build` → `lint`/`test`/`test-numpy1`/`build`). **Si des checks
requis sont configurés sur la branche protégée, ils devront être remis à jour** — sinon la
protection attendra un check qui n'existe plus.

---

# LOT D — Hygiène

## SPEC-9 · Code mort, noms indéfinis, chemins jamais atteints

> **Ajouté au périmètre par les lots précédents** (chaque point est documenté dans la
> section qui l'a trouvé) :
> * clé `b` dupliquée dans `fields_library.py`, fusion « dernier gagne » (SPEC-2 § D 2) ;
> * `dflags` muté depuis l'extérieur via la propriété, `_set_methods.py:660` (SPEC-3 § D 3) ;
> * garde-fou sur les champs qu'un modèle utilise sans les déclarer (SPEC-2 § D 1) ;
> * `config.yml` écrit dans le répertoire du paquet (SPEC-5 § Découverte bloquante) ;
> * `chimes/plots/tools/` sans `__init__.py` (SPEC-5 § D 3) ;
> * désaccord de longueur entre `period_indexes` et `cycles_bykey[type1]` dans
>   `calculate_Cycles` — `cycles_characteristics` lève `IndexError` sur un modèle non
>   oscillant (SPEC-7 § D 6) ;
> * aucun contrôle « un champ est intégralement non fini à la fin d'un run »
>   (SPEC-7 § D 7) ;
> * 15 tests-souches ignorés dans `plots/test_filter.py` et `plots/test_plot.py`
>   (SPEC-7 § D 11) ;
> * extra `data = ["redivis", "python-dotenv"]` sans aucun importateur (SPEC-7 § D 12) ;
> * couverture faible de `_utils.py` (47 %), `_hub_check.py` (66 %), `_get_methods.py`
>   (71 %) (SPEC-7 § Réalisation) ;
> * `IPython` n'arrive dans le cœur que par `pyvis` (SPEC-8 § D 2).
>
> **Déjà traité par anticipation** (SPEC-8 ne pouvait pas être vert sinon) : les 10 noms
> indéfinis de `flake8 --select=E9,F63,F7,F82`, et l'import de `ipywidgets` au niveau
> module dans `_chm_get.py`.

**Priorité** 🟡 P2 · **Effort** 1 j

### Inventaire (`flake8 --select=F` : 74 signalements)

**a. Noms indéfinis — `chimes/plots/phasespace.py:253-261` (7× F821)**
`key`, `keys`, `dXdt`, `dYdt`, `g`, `lw` sont utilisés sans être définis. Le chemin lève
`NameError` s'il est atteint. → Soit corriger, soit supprimer la branche morte. Décider en
lisant le git blame ; par défaut, supprimer et ouvrir une issue.

**b. `Hub.__init__` — bloc « USING EXTERNAL METHODS » (`_core.py:78-90`)**
La boucle sélectionne les attributs `not callable`, donc **rien** :

```
non-callable attrs bound as methods in Hub.__init__ : []
```

`Hub` hérite déjà de `setM, getM, calculateM, saveM`. → Supprimer les 13 lignes et
l'import `types`.

**c. `Operators.distXY` inappelable (`operators_library.py:61`)**
Signature `def distXY(self, x, y)` dans une classe utilisée sans instanciation :

```
>>> O.distXY(x, y)
TypeError: Operators.distXY() missing 1 required positional argument: 'y'
```

Quatre modèles de `Hidden/` la réimplémentent localement. → Retirer `self` et décorer
**toutes** les méthodes d'`Operators` en `@staticmethod` (elles sont toutes appelées sur la
classe). Corriger au passage la docstring copiée-collée de `ssum` (« Scalar product between
vector X and Y » alors qu'elle somme) et remplacer `matmul(moveaxis(X,-1,-2), X*0+1)` par
`X.sum(axis=-2, keepdims=True)`, qui évite d'allouer un tableau de uns.

**d. `replace_keys_fields` (`libraries/__init__.py`) — jamais exécutable**

```python
model[k][field][inputs] = model[k][field][d]   # devrait être model['logics'][k][field]
model[k][field].pop[d]                          # crochets au lieu de parenthèses
```

Le corps ne s'exécute que si un modèle utilise un alias (`'def'`, `'ini'`, `'unit'`…) ;
aucun ne le fait aujourd'hui, d'où le silence. → Corriger **et** ajouter un test qui charge
un modèle utilisant chaque alias.

**e. `_change_categories_names` (`libraries/__init__.py`)**

```python
model['logics']['differential'] = model['logics']   # affecte le dict entier
```

Même diagnostic : chemin jamais atteint. → Corriger en
`model['logics']['differential'] = model['logics'].pop(category)` et tester.

**f. `set_args_auxilliary` (`_hub_set.py`) — `News += k0`**
`News` est une liste, `k0` une chaîne : `+=` ajoute les **caractères** un par un. Seule la
longueur est testée, donc la boucle termine correctement par accident. → `News.append(k0)`.

**g. `dfail`, `lstr`, `dimname`, `mess`, `E`, `dic`, `line` assignés jamais lus** (F841,
7 occurrences). → Supprimer, sauf `dfail` de `_def_fields.py` qui redevient utile en SPEC-4.

**h. `set_shapes_values` (`_hub_set.py`) — « THIS PART SHOULD BE REMOVED, BAD PATCH »**
Le bloc projette silencieusement un paramètre sur sa première valeur scalaire en imprimant
un avertissement (`WARNING : projection of sigma on first scalar value`, déclenché par le
preset `SimpleTri` d'`E-CHIMES`). → Ne pas supprimer à l'aveugle : d'abord comprendre
pourquoi `sigma` arrive avec une mauvaise forme dans ce preset, corriger la cause, puis
transformer le patch en `raise` explicite. **Ouvrir une issue dédiée** ; hors périmètre
de cette PR.

**i. `F811` — redéfinitions** : `_get_methods.py:1` (`_utils` importé deux fois),
`byunits_plotly.py:4`, `_plot_tools.py:413`. → Nettoyer.

**j. Imports inutilisés** : 50 `F401`, essentiellement dans `chimes/plots/`. → `autoflake`
puis relecture.

### Critères d'acceptation

* [ ] `flake8 chimes/ --select=E9,F63,F7,F82` : 0 signalement (rend SPEC-8 possible).
* [ ] `flake8 chimes/ --select=F` : ≤ 5 signalements, chacun justifié en commentaire.
* [ ] Tests couvrant `replace_keys_fields` et `_change_categories_names`.
* [ ] `O.distXY(x, y)` fonctionne et est testée.
* [ ] Le golden ne bouge pas.

---

## SPEC-10 · Journalisation

**Priorité** 🟡 P2 · **Effort** 0,5 j

### Problème

**135 `print()` inconditionnels** dans `chimes/`, aucun `logging`. Un simple `set_fields`
régional crache des lignes de debug :

```
>>> hub.set_fields('alpha', {'nr': ['USA'], 'nx': 1, 'value': 0.5})
{'nr': ['USA'], 'nx': [1], 'value': 0.5}
{'nr': [1], 'nx': [1], 'value': 0.5}
{'nr': [1], 'nx': [1], 'value': array([0.5])}
```

Rend la bibliothèque inutilisable en batch, en notebook propre et en test.

### Cible

```python
import logging
logger = logging.getLogger('chimes')
logger.addHandler(logging.NullHandler())
```

Règle de conversion :

| cas | remplacement |
|---|---|
| trace de debug (`print(v, OLDVAL)`, dumps de dict) | `logger.debug(...)` |
| avertissement de chargement (`WARNING ON MODEL LOADING…`, `projection of…`) | `warnings.warn(..., UserWarning)` |
| information demandée par l'utilisateur (`verb=True`) | `print` conservé — c'est une sortie voulue |
| progression du solveur (`_print_or_wait`) | `print` conservé — piloté par `verb` |

Ajouter à la config :

```python
_LOGLEVEL=dict(
    definition="Logging level for the 'chimes' logger: DEBUG, INFO, WARNING, ERROR.",
    default='WARNING',
),
```

### Critères d'acceptation

* [ ] `grep -rnE "^\s*print\(" chimes/` ne renvoie que des sorties pilotées par `verb`
      (chacune justifiée dans la PR).
* [ ] Test : `hub.set_fields(...)` avec `verb=False` ne produit **aucune** sortie
      (`capsys.readouterr().out == ''`).
* [ ] Test : `hub.set_fields(...)` avec `verb=True` produit une sortie.
* [ ] Test : `pytest -W error::UserWarning` isole les avertissements de chargement.

---

# LOT E — Fonctionnalités

## SPEC-11 · Couplage externe conscient des étages RK

**Priorité** 🟡 P2 · **Effort** 1,5 j · **Dépend de** SPEC-1

### Problème

Le patron documenté (`models/Extension/_model__EXTERNALCOUPLING.py`) place un objet global
**avec état** dans une `statevar`. Or les `statevar` sont évaluées à **chaque étage RK** :

```
nt = 10   appels à _EXTERNAL._simulate = 38   ratio = 4.2
temps transmis : [0.0, 0.0, 0.0, 0.05, 0.05, 0.1, 0.1, 0.15, 0.15, 0.2, ...]
```

Le modèle externe avance **4 fois par pas**, avec des temps répétés et non monotones. Pour
un modèle sans état (fonction pure) c'est seulement du gaspillage ; pour un modèle avec état
— le seul cas intéressant — les résultats sont faux. Le README annonce « a methodology for
coupling external models through an API » : ce n'est aujourd'hui qu'une démonstration.

### Cible

Un champ peut être déclaré comme **couplage externe** : le solveur l'évalue **une seule
fois par pas accepté**, et réutilise la valeur mise en cache pour les étages internes.

### Implémentation

**1. Nouvelle clé de champ `external`** dans les `statevar` :

```python
'Flow': {'func': giveINPUT_getOUTPUT, 'external': True,
         'com': 'evaluated once per accepted step; held constant across RK stages'},
```

**2. Le loader** (`_hub_set.set_args_auxilliary`) collecte
`dfunc_order['external'] = [k for k in statevar if dparam[k].get('external')]`, en
vérifiant qu'aucun champ externe n'est en amont d'un autre champ externe dans le DAG
(sinon l'ordre de cache devient ambigu → lever).

**3. `get_func_dydt`** ajoute un paramètre `stage` à la fonction interne :

```python
def func(y, stage=0, dbuffer=dbuffer, dydt=dydt, dfields=dfields):
    for k0 in lode:
        dbuffer[k0] = y[k0]
    for k0 in lstate:
        if k0 in lexternal and stage > 0:
            continue                      # valeur du stage 0 conservée dans dbuffer
        dbuffer[k0] = dfields[k0]['func'](**{k: dbuffer[k] for k in dfields[k0]['kargs']})
    for k0 in lode:
        dydt[k0] = dfields[k0]['func'](**{k: dbuffer[k] for k in dfields[k0]['kargs']})
    return copy(dydt), dbuffer
```

`_rk4` passe `stage=0` au premier appel et `stage=1,2,3` ensuite.

**4. Documenter honnêtement la conséquence.** Geler un couplage sur le pas revient à un
schéma de découplage explicite d'ordre 1 pour ce terme : **l'ordre global du couplage
retombe à 1**, même si les termes internes restent en RK4. C'est le comportement correct
et attendu pour un modèle externe non ré-entrant, mais cela doit figurer dans la docstring
et dans le `_DESCRIPTION` du modèle de démonstration.

**5. Vérification d'hygiène du couplage.** Ajouter à `_hub_check` un avertissement si une
`statevar` non marquée `external` provient d'une fonction dont le nom apparaît dans
`_SUPPLEMENTS` **et** qui utilise `global` — heuristique faible, mais elle attrape le
patron actuel.

### Critères d'acceptation

* [ ] Test : compteur d'appels sur `_EXTERNAL._simulate` — exactement `nt-1` appels
      pour un run de `nt` pas en `rk4` (contre ~4×(nt-1) aujourd'hui).
* [ ] Test : la suite des temps transmis au modèle externe est **strictement croissante**
      et de pas `dt`.
* [ ] Un champ `external` dépendant d'un autre champ `external` lève au chargement.
* [ ] Les deux modèles `_EXTERNALCOUPLING` et `_EXTERNALCOUPLING_Matter` sont migrés et
      tournent.
* [ ] La docstring du solveur et le `_DESCRIPTION` du modèle mentionnent la chute d'ordre.

---

## SPEC-12 · Analyse dimensionnelle réelle

**Priorité** 🟢 P3 · **Effort** 3 j · **Dépend de** SPEC-4

### Problème

SPEC-4 ne vérifie que la **syntaxe** des chaînes d'unités. Rien ne vérifie qu'une équation
est dimensionnellement cohérente. Le modèle de test ajoutant des mètres à des années passe
sans un mot.

### Cible

`hub.check_units()` évalue chaque logique avec des unités symboliques et signale toute
incohérence, avec le nom du champ et l'opération fautive.

### Implémentation

Propagation d'unités par évaluation de la lambda avec un scalaire symbolique.

```python
class UnitScalar:
    """Monôme d'unités. exponents: dict {base_unit: exponent}."""
    __slots__ = ('exp', 'origin')

    def __add__(self, other):
        o = _coerce(other)
        if o.exp and self.exp != o.exp:
            raise UnitError(f"cannot add {self} and {o}")
        return UnitScalar(self.exp, f"({self.origin} + {o.origin})")
    __sub__ = __radd__ = __rsub__ = __add__

    def __mul__(self, other):
        o = _coerce(other)
        return UnitScalar(_merge(self.exp, o.exp, +1), ...)

    def __truediv__(self, other):
        o = _coerce(other)
        return UnitScalar(_merge(self.exp, o.exp, -1), ...)

    def __pow__(self, n):
        if not isinstance(n, (int, float)):
            raise UnitError("exponent must be a plain number")
        return UnitScalar({k: v*n for k, v in self.exp.items()}, ...)

    def __array_ufunc__(self, ufunc, method, *inputs, **kw):
        """np.exp, np.log, np.sqrt... : exigent le sans-dimension sauf sqrt."""
        ...
```

Puis :

```python
def check_units(hub, raise_on_error=True):
    R = hub.get_dfields()
    problems = []
    for k in hub.dmisc['dfunc_order']['statevar'] + hub.dmisc['dfunc_order']['differential']:
        args = {a: UnitScalar.parse(R[a]['units'], origin=a) for a in R[k]['kargs']}
        expected = UnitScalar.parse(R[k]['units'], origin=k)
        if R[k].get('eqtype') == 'differential':
            expected = expected / UnitScalar.parse('y')   # d/dt
        try:
            got = R[k]['func'](**args)
        except UnitError as e:
            problems.append((k, 'inconsistent operation', str(e))); continue
        except Exception as e:
            problems.append((k, 'not analysable', repr(e))); continue   # np./O. non couverts
        if got.exp != expected.exp:
            problems.append((k, 'result mismatch', f"declared {expected}, computed {got}"))
    ...
```

**Couverture attendue.** Sur les 435 fonctions des 26 modèles :

```
utilisant numpy (np.*)       :  39   (9 %)   → traitées via __array_ufunc__, ou signalées « non analysable »
utilisant Operators (O.*)    :  49  (11 %)   → idem ; sprod/matmul contractent, ssum préserve
fonctions nommées            :   9   (2 %)
```

soit **~80 % analysables directement**. Les cas restants sont signalés `not analysable`,
pas comptés comme erreurs.

**Livraison en deux temps** :
* `hub.check_units()` explicite + un test `pytest` qui l'exécute sur tous les modèles en
  mode rapport ;
* une fois le corpus assaini, bascule éventuelle en vérification au chargement, derrière
  `_CHECK_UNITS_DIMENSIONAL` (défaut `off`).

### Critères d'acceptation

* [ ] Le modèle de test « mètres + années » est détecté avec un message nommant `x` et l'addition.
* [ ] `check_units()` s'exécute sur les 26 modèles et produit un rapport : nb OK / mismatch / non analysable.
* [ ] Aucun **faux positif** : tout `mismatch` signalé sur un modèle du corpus est soit une
      vraie erreur (à corriger), soit documenté comme limite connue.
* [ ] `np.exp(x)` avec `x` dimensionné est signalé.
* [ ] `O.sprod(p, C)` produit bien `units(p)·units(C)`.

### Risques

* Certaines lambdas contiennent des constantes dimensionnées implicites
  (`lambda K, nu: K/nu` où `nu` porte l'unité) : bien couvert. D'autres normalisent avec
  un littéral (`1 - omega`) : `_coerce` doit traiter un `int`/`float` nu comme
  **sans dimension**, ce qui fait légitimement échouer `1 - omega` si `omega` n'est pas
  sans dimension — c'est le comportement voulu.

---

## SPEC-13 · Sensibilité en un seul run vectorisé

> **Ajouté au périmètre** : `set_fields` casse la reproductibilité d'un run à graine fixée,
> même appelé avec une valeur identique à celle déjà en place — deux runs `np.random.seed(0)`
> encadrant un `set_fields` neutre divergent complètement sur les modèles qui tirent des
> nombres aléatoires (`Attractor1D`, `stochastic`, `Agents_Vicsek`, `PDE-Diffusion`).
> Mesuré en SPEC-8 § Découvertes 6. Une sensibilité vectorisée repose entièrement sur des
> tirages contrôlés : c'est un prérequis de cet item.

**Priorité** 🟢 P3 · **Effort** 2 j · **Dépend de** SPEC-1

### Problème

`run_sensitivity` (`_calculate_methods.py:35`) fait **un run séquentiel par paramètre**,
alors que le moteur sait tout traiter dans un seul tenseur. Le code contient d'ailleurs
le TODO de l'auteur :

> *An improvement would be to create one giant hub then cut it in splices*

et un bloc `else:` mort en commentaire qui esquisse la solution.

C'est le gaspillage le plus coûteux du dépôt, sur le cas d'usage où CHIMES est le meilleur.

### Preuve du gain disponible

```
nx=1      0.084 s   (84,1 ms / trajectoire)
nx=100    0.098 s   ( 0,98 ms / trajectoire)
nx=1000   0.276 s   ( 0,28 ms / trajectoire)   ← ×300 de débit
nx=10000  4.162 s   ( 0,42 ms / trajectoire)
```

et l'équivalence est **exacte** : `nx=200` vs 200 runs séquentiels ⇒ écart `0.000e+00`.

Pour K paramètres × N tirages, l'implémentation actuelle fait K runs de `nx=N` ;
la version vectorisée fait **1 run de `nx=K·N`**. À K=20, N=50 : 20 runs de nx=50
(~0,10 s chacun, soit ~2,0 s) contre 1 run de nx=1000 (~0,28 s) — **×7**, et l'écart
grandit avec K.

### Implémentation

1. Construire un unique `Globalset` de largeur `nx = N·(K+1)` (K blocs « un paramètre à la
   fois » + 1 bloc combiné).
2. Un seul `set_fields` / `run`.
3. Découper le résultat en vues par bloc : `dHub[k]` devient une **vue** sur les tranches
   `[:, i*N:(i+1)*N, ...]` plutôt qu'un `Hub` copié — introduire un objet léger
   `HubSlice` exposant `get_dfields()` sur des vues, sans copie mémoire.
4. Conserver la signature publique de `run_sensitivity` **à l'identique** ; ajouter
   `engine={'vectorised'|'sequential'}` avec `'vectorised'` par défaut et `'sequential'`
   comme voie de repli.

### Critères d'acceptation

* [ ] Test : `run_sensitivity(..., engine='vectorised')` et `engine='sequential'`
      produisent des trajectoires **identiques au bit près**.
* [ ] Gain mesuré ≥ 5× à K=20, N=50, consigné dans la PR.
* [ ] L'empreinte mémoire reste bornée : `Noutput` est appliqué **avant** de matérialiser
      les tranches.
* [ ] `calculate_StatSensitivity` fonctionne sur les tranches.

---

# LOT F — Structurel (décisions requises)

## SPEC-14 · Extraction du micro-noyau

**Priorité** 🔵 P4 · **Effort** ~10 j · **Dépend de** Lots A à D · **Décision requise**

### Intention

Le cœur réutilisable représente **~1500 lignes** sur les 11 718 du paquet :
loader par introspection + tri topologique + allocation tensorielle + solveur + opérateurs.
Sans les modèles, les tracés et la couche macro-économique, c'est une bibliothèque
publiable de façon autonome :

> *« écrivez vos EDO comme un dict de lambdas, obtenez gratuitement 10 000 trajectoires en parallèle »*

### Découpage proposé

```
chimes-core/          moteur pur, dépendance unique : numpy
  loader.py           introspection + DAG + tri topologique
  allocate.py         (nt, nx, nr, d1, d2)
  solvers.py          rk1, rk4  (+ points d'extension)
  operators.py        opérateurs tensoriels
  fields.py           ontologie des champs + validation

chimes/               dépend de chimes-core
  models/             le corpus
  plots/              matplotlib / plotly / pyvis / sankey
  analysis/           sensibilité, cycles, convergence
  data/               redivis / exiobase
```

### Prérequis avant d'engager

Les Lots A à D doivent être terminés : extraire un moteur qui contient encore SPEC-1 et
SPEC-2 revient à publier les bugs.

### Question ouverte pour l'auteur

Le noyau doit-il rester **NumPy pur**, ou viser un backend interchangeable ?
Le design *est déjà* celui de `jax.vmap`, mais réimplémenté à la main avec des dicts Python.
Le surcoût actuel sur trajectoire unique est mesuré :

```
RK4 numpy écrit à la main  : 0,152 s
scipy solve_ivp (RK45)     : 0,031 s
CHIMES                     : 1,696 s   → ×11 la boucle manuelle, ×55 scipy
```

Le même loader générant des fonctions JAX donnerait pas adaptatif, différentiation
automatique (donc calibration par gradient, analyse de stabilité, contrôle optimal) et GPU,
**sans changer un seul fichier modèle**. C'est la seule évolution qui transforme la nature
du projet plutôt que sa qualité. Décision hors périmètre de cette spec — à trancher avant
d'écrire SPEC-14.

---

## SPEC-15 · Poids du dépôt et historique git

**Priorité** ⚪ décision · **Effort** 0,5 j (+ coordination)

### Constat

```
.git             123 Mo
unused_files/    258 Mo   (102 fichiers ; un notebook seul fait 33 Mo)
notebooks/        62 Mo
saves/           5,0 Mo   (binaires .chm versionnés)
code Python      11 718 lignes
```

`unused_files/` est versionné et se nomme lui-même « inutilisé ».

### Actions sans risque (à faire)

* [ ] Ajouter au `.gitignore` : `*.chm`, `.pylint.d/` (`__pycache__/` y est déjà, et aucun
      `.pyc` n'est indexé — vérifié).
* [x] `saves/__localtest.chm` désindexé et ignoré : ce n'était pas une sauvegarde
      d'exemple mais la **sortie d'un test** (`test_00_BASIC.py:464` l'écrit, la ligne
      suivante le relit), qui salissait l'arbre de travail à chaque exécution de la suite.
* [ ] `git rm -r --cached saves/*.chm` pour les **4 sauvegardes d'exemple restantes**
      (5,0 Mo). À faire avec précaution : `get_available_saves()` les liste, vérifier
      qu'aucun test ni notebook n'en dépend.
* [ ] `git rm -r --cached .pylint.d` (**2 fichiers `.stats` indexés**).
* [ ] Supprimer `unused_files/` du HEAD (`git rm -r unused_files`). L'historique le
      conserve : rien n'est perdu.
* [ ] Nettoyer les sorties des notebooks conservés (`nbstripout`) et l'installer en
      pre-commit hook.
* [ ] Corriger le badge de couverture du README qui pointe vers `SDXorg/pysd`.

Effet attendu sur le HEAD : de ~330 Mo à **~15 Mo**.

### Action destructive (décision explicite requise)

Réécrire l'historique (`git filter-repo --strip-blobs-bigger-than 5M`) ferait passer `.git`
de 123 Mo à ~10 Mo, mais :

* **change tous les SHA** ;
* casse les forks, les clones existants et les liens de commit dans les issues et le wiki ;
* nécessite un `push --force` coordonné.

**Recommandation** : ne pas le faire tant que le dépôt est en collaboration active. Si la
décision est prise, la faire **une seule fois**, annoncée, avec une branche de sauvegarde
`archive/pre-filter-repo` poussée au préalable.

---

# Annexe — Mesures de référence

Toutes obtenues sur ce dépôt à `9f6ee4e`, Python 3.11.15, NumPy 1.26, Linux.
À reproduire après chaque lot.

### Correction

| mesure | valeur |
|---|---|
| modèles exécutés sans erreur | 26 / 26 |
| suite de tests | 106 passés, 2 échoués (Plotly `titlefont`), 16 ignorés |
| RK4, ordre observé (Lorenz t=0,8 vs scipy rtol=1e-13) | ratios 31,9 / 37,7 / 27,8 en dt/2 |
| incohérence `statevar`, `rk4`, `dt=0,1` | jusqu'à **2,901 %** (`phillips` de `GK`) |
| incohérence `statevar`, `rk1` | **décalage d'un pas exact** |
| incohérence après SPEC-1 (prototype validé) | **0.000e+00** sur 5 modèles |
| opérateurs tensoriels vs `einsum` | 0,0 à 4,4e-16 |
| fermeture antisymétrique `MtransactY` | 6,9e-18 (échelle 4,1) |
| fermeture antisymétrique `MtransactI` | 0,0 |
| réplication 5 secteurs identiques | dispersion 0.000e+00 |
| invariance intensive (`omega`, `pi`) 1/2/5 secteurs | identiques à 6 décimales |
| sauvegarde / rechargement | exact |
| détection de boucle algébrique | ✅ message explicite |
| détection d'incohérence d'unités | ❌ aucune |

### Performance

| mesure | valeur |
|---|---|
| `nx=200` vectorisé vs séquentiel | **×158**, écart 0.000e+00 |
| débit `nx=1` → `nx=1000` | 84,1 ms → 0,28 ms par trajectoire (**×300**) |
| trajectoire unique vs RK4 numpy manuel | ×11 |
| trajectoire unique vs `scipy.solve_ivp` | ×55 |
| coût du correctif SPEC-1 | **0,97× / 0,98×** (gratuit) |
| appels au modèle externe par pas | 4,2 (attendu : 1) |

### Qualité

| mesure | valeur |
|---|---|
| `flake8 --select=F` sur `chimes/` | 74 signalements dont 7 `F821` |
| `print()` inconditionnels | 135 |
| assertions tautologiques | 5 |
| assertions commentées | 21 |
| `test_02_Multisectoral.py` | 0 assertion |
| `setup.py` | ne compile pas |
| champs d'unités non conformes | 1 (`Emission`) |
| déclarations `size` annulées au chargement | 9 / 28 |
| poids du dépôt | `.git` 123 Mo, HEAD ~330 Mo, code 11 718 lignes |
