"""
Controlled-corruption experiment on a simulated multi-system plant (version 2; CrossSysMfg generator v1.2).

A two-stage plant is fed by four source systems (ERP, MES, quality system, machine controller).
Identifier, timing and reliability faults are injected at the sources at controlled rates.
Three data-layer functions are applied in turn and compared on dispatching quality and on
late-order prediction:

    L1  identifier harmonisation   normalise the identifier string, exact match, then a
                                   single-digit match inside a time window
    L2  temporal alignment         estimate each source clock offset from events that two
                                   systems both record, and subtract it
    L3  reliability scoring        validity rules plus a per-source reliability learned online,
                                   used to choose between conflicting copies of an attribute

Every layer runs on what a twin could observe: identifier strings, record timestamps, receipt
times, and the physical queue (which jobs wait at a stage and when they arrived, on the plant
controller clock). Ground truth is used only to generate records and to score results.

Run:
    python dt_experiment.py test                 quick check on two development seeds
    python dt_experiment.py main                 main grid, 30 test seeds and 10 training seeds
    python dt_experiment.py heldout              corruption patterns the layers were not designed for
    python dt_experiment.py load                 other utilisation levels
    python dt_experiment.py rules                other dispatching rules
    python dt_experiment.py all                  everything above
Options: --jobs N (parallel workers, default 2), --out DIR (default results)
"""
import sys, os, re, heapq, time, pickle, bisect, warnings, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ plant (time unit: minutes)
K1, K2 = 3, 3                         # parallel machines at stage 1 and stage 2
CL_S1 = np.array([8., 10., 12.])      # standard stage-1 time per product class
CL_S2 = np.array([8., 10., 14.])      # standard stage-2 time per product class
P_DEF = 0.15                          # share of jobs that fail inspection after stage 1
RW = 0.6                              # a failed job needs RW * stage-2 time of extra work at stage 2
F_LO, F_HI = 1.8, 3.5                 # due date = release + U(F_LO, F_HI) * standard work
UTIL = 0.90                           # utilisation of the bottleneck stage (stage 2)
N = 1500                              # jobs released per replication
WARM = 300                            # first jobs excluded from all metrics
LAM = UTIL * K2 / (CL_S2.mean() * (1 + RW * P_DEF))      # arrival rate that gives UTIL


def set_plant(util=0.90, n=1500, warm=300):
    global UTIL, N, WARM, LAM
    UTIL, N, WARM = util, n, warm
    LAM = UTIL * K2 / (CL_S2.mean() * (1 + RW * P_DEF))


# ------------------------------------------------------------------ data-layer constants
WIN = 60.0          # time window (min) for the time-consistency check in identifier matching
CR_DEF = 3.0        # neutral critical ratio when no due date is known for a job
Q_OK = 0.5          # quality score at or above which an estimate counts as trusted
# record types: ERP release, MES arrival, MES stage-1 start, MES stage-1 finish, inspection result, controller cycle start
REC = ['erp', 'marr', 'ms1', 'mf1', 'qms', 'ctrl']
ERP, MARR, MS1, MF1, QMS, CTRL = range(6)
SRC = ['E', 'M', 'M', 'M', 'Q', 'C']                               # clock each record type is stamped with
R = len(REC)
LAT_SC = np.array([20., 4., 3., 3., 30., 1.5])                     # latency scale per record type (min)
BG_JIT = 2.0        # background timestamp noise (SD, min) on ERP, MES and QMS records in every faulted scenario.
                    # Without it, timestamps in the identifier scenarios equal the physical event times exactly,
                    # and records can be linked by time alone, ignoring identifiers (v1.0 issue).
BG_ROWS = np.array([1., 1., 1., 1., 1., 0.])                       # record types that get it (not the reference clock)
BG_LAT = 2.0        # background receipt latency (median, min) on every record in every faulted scenario.
                    # Without it, latency is zero whenever the timing level is zero, so the receipt time of a
                    # record equals its physical event time and records can be linked by receipt time alone,
                    # ignoring identifiers (v1.1 issue). It applies to all six record types: a controller
                    # record also takes time to reach the integration layer.
DEFAULT_HELD = dict(typo='sub1', mix=(0.6, 0.9), drift=0.0, step=0.0, rel_mag='large', pE=1.0, pM=0.5)

# configuration: (L1 harmonisation, L2 alignment, merge rule, decision rule)
#   merge rule   latest = most recently received copy (ties go to the ERP copy)
#                erp / mes = always that copy when it exists
#                score = L3 reliability scoring
#   decision     blind = ignore data quality, graded = shrink by the quality score,
#                binary = pass/fail contract (fall back to a neutral priority when a check fails)
#                fallback = pass/fail contract with an informed fallback (a due date built from the
#                           job's physical arrival time and the allowance seen on trusted jobs)
CONFIGS = {
    'C0': (0, 0, 'latest', 'blind'), 'C1': (1, 0, 'latest', 'blind'), 'C2': (1, 1, 'latest', 'blind'),
    'C3': (1, 1, 'score', 'blind'), 'C4': (1, 1, 'score', 'graded'), 'C4b': (1, 1, 'score', 'binary'),
    'C4c': (1, 1, 'score', 'fallback'),
    'C3-noL1': (0, 1, 'score', 'blind'), 'C3-noL2': (1, 0, 'score', 'blind'),
    'C0-ERP': (0, 0, 'erp', 'blind'), 'C0-MES': (0, 0, 'mes', 'blind'),
    'C2-ERP': (1, 1, 'erp', 'blind'), 'C2-MES': (1, 1, 'mes', 'blind'),
}

LEVELS = (.1, .2, .3, .4)
SETTINGS = [('clean', 'none', 0, 0., 0., 0., {})]
for _typ in ('sem', 'temp', 'rel'):
    for _l in LEVELS:
        SETTINGS.append((f'{_typ}{int(_l*100)}', _typ, int(_l * 100), _l if _typ == 'sem' else 0.,
                         _l if _typ == 'temp' else 0., _l if _typ == 'rel' else 0., {}))
for _l in LEVELS:
    SETTINGS.append((f'joint{int(_l*100)}', 'joint', int(_l * 100), _l, _l, _l, {}))

# corruption patterns the layers were not designed for (all at the 40% level)
HELDOUT = [
    ('h_sem_swap', 'sem', 40, .4, 0., 0., dict(typo='swap')),
    ('h_sem_sub2', 'sem', 40, .4, 0., 0., dict(typo='sub2')),
    ('h_sem_typoheavy', 'sem', 40, .4, 0., 0., dict(mix=(0.3, 0.9))),
    ('h_temp_drift', 'temp', 40, 0., .4, 0., dict(drift=1.0)),
    ('h_temp_step', 'temp', 40, 0., .4, 0., dict(step=1.0)),
    ('h_rel_small', 'rel', 40, 0., 0., .4, dict(rel_mag='small')),
    ('h_rel_mesworse', 'rel', 40, 0., 0., .4, dict(pE=0.5, pM=1.0)),
    ('h_rel_equal', 'rel', 40, 0., 0., .4, dict(pE=1.0, pM=1.0)),
    ('h_joint_a', 'joint', 40, .4, .4, .4, dict(typo='swap', drift=1.0, rel_mag='small')),
    ('h_joint_b', 'joint', 40, .4, .4, .4, dict(typo='swap', step=1.0, pE=0.5, pM=1.0)),
]
MATCH = {'sem': 'C1', 'temp': 'C2', 'rel': 'C3', 'joint': 'C3', 'none': 'C3'}   # config holding the matching layer
SID = {s[0]: i for i, s in enumerate(SETTINGS + HELDOUT)}
BYNAME = {s[0]: s for s in SETTINGS + HELDOUT}


# ------------------------------------------------------------------ identifiers
def canonical(j):
    return f"WO-{j + 1:05d}"


_ID = re.compile(r'\s*WO[\s_\-/]*(\d{1,9})\s*', re.I)


def normalise(s):
    """L1, step 1. Map an identifier string to its order number, or -1 if it cannot be read.
    Handles case, separator, padding and surrounding white space."""
    m = _ID.fullmatch(s)
    return int(m.group(1)) if m else -1


def format_drift(j, c):
    """One of eight format variants that a source system might write for job j."""
    n = j + 1
    return [f"wo-{n:05d}", f"WO{n:05d}", f"WO_{n:05d}", f"WO {n:05d}", f"WO-{n}", f"WO-{n:07d}",
            f" WO-{n:05d} ", f"wo{n}"][c % 8]


def typo(j, kind, a, b):
    """A mistyped identifier for job j. a, b are random integers."""
    d = list(f"{j + 1:05d}")
    if kind == 'sub1':                         # one digit replaced (the designed case)
        p = a % 5
        d[p] = str((int(d[p]) + 1 + b % 9) % 10)
    elif kind == 'swap':                       # two adjacent digits swapped
        for q in range(4):
            p = (a + q) % 4
            if d[p] != d[p + 1]:
                d[p], d[p + 1] = d[p + 1], d[p]
                break
    elif kind == 'sub2':                       # two digits replaced
        p = a % 5; p2 = (p + 1 + b % 4) % 5
        d[p] = str((int(d[p]) + 1 + b % 9) % 10)
        d[p2] = str((int(d[p2]) + 1 + (b // 9) % 9) % 10)
    else:
        raise ValueError(kind)
    return "WO-" + ''.join(d)


# ------------------------------------------------------------------ ground truth
def gen_truth(seed):
    r = np.random.default_rng([seed, 0])
    A = np.cumsum(r.exponential(1 / LAM, N))
    cls = r.integers(0, 3, N)
    s1, s2 = CL_S1[cls], CL_S2[cls]
    sig = 0.3; mu = -sig ** 2 / 2                      # lognormal with mean 1
    p1 = s1 * np.exp(r.normal(mu, sig, N))
    p2 = s2 * np.exp(r.normal(mu, sig, N))
    defect = r.random(N) < P_DEF
    D = A + r.uniform(F_LO, F_HI, N) * (s1 + s2)
    return dict(A=A, D=D, s1=s1, s2=s2, p1=p1, p2tot=p2 + RW * p2 * defect, defect=defect)


# ------------------------------------------------------------------ what the source systems report
def make_plan(T, seed, name):
    """Everything the sources report that does not depend on the dispatching trajectory."""
    _, typ, lvl, ls, lt, lr, held = BYNAME[name]
    H = dict(DEFAULT_HELD); H.update(held)
    r = np.random.default_rng([seed, 1 + SID[name]])
    A, D, s1, s2, defect = T['A'], T['D'], T['s1'], T['s2'], T['defect']
    # --- identifiers: 0 unchanged, 1 format drift, 2 typo, 3 lost
    u = r.random((R, N)); v = r.random((R, N)); ia = r.integers(0, 10 ** 6, (R, N)); ib = r.integers(0, 10 ** 6, (R, N))
    m1, m2 = H['mix']
    ks = np.zeros((R, N), int)
    alt = u < ls
    ks[alt & (v < m1)] = 1; ks[alt & (v >= m1) & (v < m2)] = 2; ks[alt & (v >= m2)] = 3
    canon = {canonical(j): j for j in range(N)}
    raw = np.full((R, N), -1); norm = np.full((R, N), -1)
    ids = [[None] * N for _ in range(R)]
    for ri in range(R):
        for j in range(N):
            k = ks[ri, j]
            s = canonical(j) if k == 0 else format_drift(j, ia[ri, j]) if k == 1 else \
                typo(j, H['typo'], ia[ri, j], ib[ri, j]) if k == 2 else ''
            ids[ri][j] = s
            raw[ri, j] = canon.get(s, -1)          # naive join: exact match on the string as received
            norm[ri, j] = normalise(s)             # L1 step 1 applied to the string as received
    # --- timing: receipt latency, timestamp jitter, source clock offsets (the controller is the reference)
    # same random draws as v1.0 and v1.1; only the scales change, so all other faults are unchanged
    bg_lat = BG_LAT if typ != 'none' else 0.
    lat = (lt * LAT_SC[:, None] + bg_lat) * np.exp(r.normal(0, 0.5, (R, N)))
    bg = BG_JIT if typ != 'none' else 0.
    jit = r.normal(0, 1, (R, N)) * np.sqrt((2.0 * lt) ** 2 + (bg * BG_ROWS[:, None]) ** 2)
    base = r.normal(0, 1, 3) * 40 * lt
    extra = r.normal(0, 1, (2, 3)) * 40 * lt
    ck = {s: (base[i], extra[0, i] * H['drift'], extra[1, i] * H['step']) for i, s in enumerate('EMQ')}
    ck['C'] = (0., 0., 0.)
    span, mid = A[-1], A[N // 2]

    def clock(src, t):                            # offset of a source clock at true time t
        b, d, st = ck[src]
        return b + d * (t / span - 0.5) + st * (t > mid)
    # --- reliability: value errors, missing or wrong inspection results
    lat[QMS][r.random(N) < 0.5 * lr] = np.inf     # inspection result never arrives
    sh = r.choice([-1., 1.], (2, N)) * r.uniform(30, 100, (2, N))
    fac = np.array([0.1, 10., 0.5, 2.])
    if H['rel_mag'] == 'small':                   # held-out: errors that pass the validity rules
        sh = np.sign(sh) * (10 + (np.abs(sh) - 30) / 70 * 15)
        fac = np.array([0.8, 1.25, 0.8, 1.25])
    eE = r.random(N) < H['pE'] * lr; eM = r.random(N) < H['pM'] * lr
    fE = np.where(r.random(N) < H['pE'] * lr, fac[r.integers(0, 4, N)], 1.)
    fM = np.where(r.random(N) < H['pM'] * lr, fac[r.integers(0, 4, N)], 1.)
    qval = np.where(r.random(N) < 0.5 * lr, ~defect, defect)
    # every time value a source reports is on that source's clock, including the due date
    P = dict(name=name, ids=ids, raw=raw, norm=norm, ks=ks, lat=lat, jit=jit, clock=clock, ck=ck, qval=qval,
             ts0=A + clock('E', A) + jit[ERP], ts1=A + clock('M', A) + jit[MARR],
             vis0=A + lat[ERP], vis1=A + lat[MARR],
             due=(D + clock('E', A) + np.where(eE, sh[0], 0.), D + clock('M', A) + np.where(eM, sh[1], 0.)),
             s1=(s1 * fE, s1 * fM), s2=(s2 * fE, s2 * fM))
    P['inbox0'] = sorted([(P['vis0'][k], ERP, k) for k in range(N)] + [(P['vis1'][k], MARR, k) for k in range(N)])
    return P


# ------------------------------------------------------------------ the twin's data layer (online)
class Twin:
    def __init__(self, P, T, cfg):
        self.P, self.T = P, T
        self.sem, self.temp, self.merge, self.dec = CONFIGS[cfg]
        self.inbox = list(P['inbox0'])                       # (receipt time, record type, record index)
        self.ts = {ERP: P['ts0'], MARR: P['ts1'], MS1: np.full(N, np.nan), MF1: np.full(N, np.nan),
                   QMS: np.full(N, np.nan), CTRL: np.full(N, np.nan)}
        self.F1 = np.full(N, np.nan)                         # physical stage-1 finish times (set by the plant)
        self.links = {ERP: {}, MARR: {}, QMS: {}}            # job -> records linked to it
        self.linkmap = {}                                    # (record type, record index) -> job
        self.wait = {'EM': {}, 'MS': {}, 'QM': {}}           # half of a pair waiting for its partner
        self.samp = {'EM': [], 'MS': [], 'QM': []}           # sorted clock differences
        self.off = {'E': 0., 'M': 0., 'Q': 0., 'C': 0.}
        self.cnt = {0: [0, 0], 1: [0, 0]}                    # per source: [valid, seen]
        self.seen = set()
        self.allow = []; self.work = {1: [], 2: []}; self.learned = set()   # used by the informed fallback

    # ---- the plant tells the twin when physical events happen
    def on_s1(self, j, t):
        P = self.P
        if self.temp:
            self.ts[MS1][j] = t + P['clock']('M', t) + P['jit'][MS1, j]
            self.ts[CTRL][j] = t + P['jit'][CTRL, j]
            heapq.heappush(self.inbox, (t + P['lat'][MS1, j], MS1, j))
            heapq.heappush(self.inbox, (t + P['lat'][CTRL, j], CTRL, j))

    def on_f1(self, j, t):
        P = self.P
        self.F1[j] = t
        if self.temp:
            self.ts[MF1][j] = t + P['clock']('M', t) + P['jit'][MF1, j]
            heapq.heappush(self.inbox, (t + P['lat'][MF1, j], MF1, j))
        if np.isfinite(P['lat'][QMS, j]):
            self.ts[QMS][j] = t + P['clock']('Q', t) + P['jit'][QMS, j]
            heapq.heappush(self.inbox, (t + P['lat'][QMS, j], QMS, j))

    # ---- ingestion: runs once per record, at its receipt time
    def update(self, t):
        while self.inbox and self.inbox[0][0] <= t:
            now, ri, k = heapq.heappop(self.inbox)
            if self.temp:
                self._pair(ri, k)
            if ri in self.links:
                c = self._resolve(ri, k, now)
                self.linkmap[(ri, k)] = c
                if c >= 0:
                    self.links[ri].setdefault(c, []).append(k)

    def _key(self, ri, k):
        if self.sem:
            n = self.P['norm'][ri, k]
            return n if n >= 1 else None
        return self.P['ids'][ri][k] or None

    def _pair(self, ri, k):
        """L2. Two systems that record the same event give one sample of their clock difference."""
        key = self._key(ri, k)
        if key is None:
            return
        for name, a, b in (('EM', ERP, MARR), ('MS', MS1, CTRL), ('QM', QMS, MF1)):
            if ri == a or ri == b:
                w = self.wait[name]; o = w.get(key)
                if o is None:
                    w[key] = (ri, self.ts[ri][k])
                elif o[0] != ri:
                    ta, tb = (self.ts[ri][k], o[1]) if ri == a else (o[1], self.ts[ri][k])
                    bisect.insort(self.samp[name], ta - tb)
                    del w[key]
                    self._refresh()

    def _refresh(self):
        med = lambda x: 0.5 * (x[(len(x) - 1) // 2] + x[len(x) // 2])
        s = self.samp
        self.off['M'] = med(s['MS']) if s['MS'] else 0.
        self.off['E'] = self.off['M'] + med(s['EM']) if s['EM'] else 0.
        self.off['Q'] = self.off['M'] + med(s['QM']) if s['QM'] else 0.

    def _resolve(self, ri, k, now):
        """L1. Link a value record to a physical job, or return -1."""
        P = self.P
        if not self.sem:
            return P['raw'][ri, k]                           # naive join on the raw string
        n = P['norm'][ri, k]
        if n < 1 or n > 99999:
            return -1
        ts = self.ts[ri][k] - (self.off[SRC[ri]] if self.temp else 0.)
        ctx = self.T['A'] if ri != QMS else self.F1          # when each physical job reached this point

        def ok(c):                                           # job exists by now and the times agree
            # compared at the 3-decimal precision of the released files, so that a rule run on the files
            # makes exactly the same decision at the edge of the window
            if not 0 <= c < N:
                return False
            e = round(ctx[c], 3)
            return e <= round(now, 3) and abs(e - round(ts, 3)) <= WIN
        if ok(n - 1):
            return n - 1
        s = f"{n:05d}"; hits = set()
        for p in range(5):                                   # all identifiers one digit away
            for d in '0123456789':
                if d != s[p]:
                    c = int(s[:p] + d + s[p + 1:]) - 1
                    if ok(c):
                        hits.add(c)
        return hits.pop() if len(hits) == 1 else -1

    # ---- state estimate for one physical job
    def _rsrc(self, s):
        return (self.cnt[s][0] + 1) / (self.cnt[s][1] + 2)

    def estimate(self, j, t, stage):
        P = self.P
        self.update(t)
        Aj = self.T['A'][j]                                  # physical arrival, known to the plant
        cands = []
        for src in (0, 1):
            off = self.off['EM'[src]] if self.temp else 0.
            for k in self.links[src].get(j, ()):
                d = P['due'][src][k] - off
                a, b = P['s1'][src][k], P['s2'][src][k]; W = a + b
                dv = 1.2 * W <= d - Aj <= 7 * W              # validity rule for the due date
                sv = 4 <= a <= 30 and 4 <= b <= 30           # validity rule for the standard times
                if self.merge == 'score' and (src, k) not in self.seen:
                    self.seen.add((src, k)); self.cnt[src][1] += 1; self.cnt[src][0] += int(dv and sv)
                cands.append((src, P['vis0' if src == 0 else 'vis1'][k], d, a, b, dv, sv))
        dflag = None; best = -1.                             # inspection result: the latest one received
        for k in self.links[QMS].get(j, ()):
            v = self.F1[k] + P['lat'][QMS, k]
            if v > best:
                best = v; dflag = bool(P['qval'][k])
        if not cands:
            return dict(due=None, R=None, q=0.1, ok=False, sv=False, dflag=dflag)
        ok = True; svc = True
        if self.merge != 'score':
            pool = cands
            if self.merge in ('erp', 'mes'):
                pool = [x for x in cands if x[0] == (0 if self.merge == 'erp' else 1)] or cands
            c = max(pool, key=lambda x: (x[1], -x[0]))       # most recently received; ties go to the ERP copy
            due, a, b, q = c[2], c[3], c[4], 1.0
        else:                                                # L3
            cd = max(cands, key=lambda x: self._rsrc(x[0]) * (1.0 if x[5] else 0.2))
            cs = max(cands, key=lambda x: self._rsrc(x[0]) * (1.0 if x[6] else 0.2))
            n = len(cands)
            agree_d = n >= 2 and any(abs(x[2] - y[2]) <= 5 for i, x in enumerate(cands) for y in cands[i + 1:])
            agree_s = n >= 2 and any(abs(x[3] - y[3]) <= 1.5 and abs(x[4] - y[4]) <= 1.5
                                     for i, x in enumerate(cands) for y in cands[i + 1:])
            md = 1.0 if agree_d else (0.7 if n == 1 else 0.4)
            ms = 1.0 if agree_s else (0.7 if n == 1 else 0.4)
            q = (self._rsrc(cd[0]) * (1.0 if cd[5] else 0.3) * md) * (self._rsrc(cs[0]) * (1.0 if cs[6] else 0.3) * ms)
            due, a, b = cd[2], cs[3], cs[4]
            # pass/fail contract: values exist, pass their validity rules, and two copies do not conflict
            ok = bool(cd[5] and cs[6] and (n == 1 or (agree_d and agree_s))); svc = bool(cs[6])
        Rm = (a + b) if stage == 1 else b * (1 + (RW if dflag else 0.))
        if stage == 2 and dflag is None:
            q *= 0.8
        return dict(due=due, R=Rm, q=q, ok=ok, sv=svc, dflag=dflag)

    def fallback_ratio(self, j, e, t, stage):
        """Critical ratio for a job whose estimate failed the contract, from what the plant itself
        has seen: its arrival time plus the median allowance of trusted jobs, and their median work."""
        med = lambda x: 0.5 * (x[(len(x) - 1) // 2] + x[len(x) // 2])
        if not self.allow:
            return CR_DEF
        Rr = e['R'] if e['sv'] else (med(self.work[stage]) if self.work[stage] else None)
        if Rr is None:
            return CR_DEF
        return (self.T['A'][j] + med(self.allow) - t) / max(Rr, 1.0)

    def learn(self, j, e, stage):
        if (j, stage) not in self.learned:
            self.learned.add((j, stage))
            bisect.insort(self.work[stage], e['R'])
            if stage == 1:
                bisect.insort(self.allow, e['due'] - self.T['A'][j])


# ------------------------------------------------------------------ plant simulation, twin-driven dispatching
def run_sim(T, P=None, cfg=None, oracle=False, rule='CR'):
    A, D, p1, p2tot = T['A'], T['D'], T['p1'], T['p2tot']
    s1, s2, defect = T['s1'], T['s2'], T['defect']
    tw = None if oracle else Twin(P, T, cfg)
    S1 = np.full(N, np.nan); S2 = np.full(N, np.nan); F1 = np.full(N, np.nan); C = np.full(N, np.nan)
    ev = [(A[j], 0, j) for j in range(N)]; heapq.heapify(ev)
    q1, q2 = [], []; n1, n2 = K1, K2

    def pick(queue, t, stage):
        if len(queue) == 1:
            return 0
        if oracle:
            Rr = np.array([(s1[j] + s2[j]) if stage == 1 else s2[j] * (1 + RW * defect[j]) for j in queue])
            due = D[queue]
            key = (due - t) / np.maximum(Rr, 1.0) if rule == 'CR' else due if rule == 'EDD' else Rr
            return int(np.argmin(key))
        est = [tw.estimate(j, t, stage) for j in queue]
        known = [e for e in est if e['due'] is not None]
        if rule == 'CR':
            crs = np.array([(e['due'] - t) / max(e['R'], 1.0) if e['due'] is not None else CR_DEF for e in est])
            if tw.dec == 'blind':
                return int(np.argmin(crs))
            if tw.dec == 'graded':                           # shrink each ratio toward the trusted median
                qs = np.array([e['q'] for e in est])
                good = crs[qs >= Q_OK]
                prior = np.median(good) if len(good) else np.median(crs)
                return int(np.argmin(qs * crs + (1 - qs) * prior))
            ok = np.array([e['ok'] for e in est])
            if tw.dec == 'binary':                           # contract fails: neutral priority
                prior = np.median(crs[ok]) if ok.any() else np.median(crs)
                return int(np.argmin(np.where(ok, crs, prior)))
            for j, e in zip(queue, est):                     # contract fails: informed fallback
                if e['ok']:
                    tw.learn(j, e, stage)
            fb = np.array([c if e['ok'] else tw.fallback_ratio(j, e, t, stage) for j, e, c in zip(queue, est, crs)])
            return int(np.argmin(fb))
        if rule == 'EDD':
            fb = np.median([e['due'] for e in known]) if known else t
            return int(np.argmin([e['due'] if e['due'] is not None else fb for e in est]))
        fb = np.median([e['R'] for e in known]) if known else 0.     # SPT
        return int(np.argmin([e['R'] if e['due'] is not None else fb for e in est]))

    while ev:
        t, kind, j = heapq.heappop(ev)
        if kind == 0:
            q1.append(j)
        elif kind == 1:
            n1 += 1; F1[j] = t; q2.append(j)
            if tw: tw.on_f1(j, t)
        else:
            n2 += 1; C[j] = t
        while n1 > 0 and q1:
            jj = q1.pop(pick(q1, t, 1)); n1 -= 1; S1[jj] = t
            heapq.heappush(ev, (t + p1[jj], 1, jj))
            if tw: tw.on_s1(jj, t)
        while n2 > 0 and q2:
            jj = q2.pop(pick(q2, t, 2)); n2 -= 1; S2[jj] = t
            heapq.heappush(ev, (t + p2tot[jj], 2, jj))
    return dict(S1=S1, S2=S2, F1=F1, C=C)


def dec_metrics(T, traj):
    C, D, A = traj['C'], T['D'], T['A']
    sl = slice(WARM, None)
    tard = np.maximum(0, C[sl] - D[sl])
    return dict(tard=float(tard.mean()), ontime=float(np.mean(tard == 0)), flow=float(np.mean(C[sl] - A[sl])),
                p95=float(np.percentile(tard, 95)), late30=float(np.mean(tard > 30)),
                tard_late=float(tard[tard > 0].mean()) if (tard > 0).any() else 0.0)


# ------------------------------------------------------------------ analytics features and data-layer scores
FCOLS = ['slack', 'elapsed', 'qlen', 'dflag', 'q', 'corr', 'late']


def features(T, traj, P, cfg):
    """Replay the Oracle trajectory through one configuration. Returns the late-order features at
    stage-2 entry (float32 array, columns FCOLS) and the data-layer scores of that configuration.
    Slack and the inspection result come from records. Time since release and the number of jobs
    waiting at stage 2 are observed on the shop floor and are the same in every configuration."""
    tw = Twin(P, T, cfg)
    S1, F1, S2 = traj['S1'], traj['F1'], traj['S2']
    for j in range(N):
        tw.on_s1(j, S1[j]); tw.on_f1(j, F1[j])
    late = (traj['C'] > T['D'])
    out = np.full((N, len(FCOLS)), np.nan, np.float32)
    for j in np.argsort(F1):
        t = F1[j]
        e = tw.estimate(j, t, 2)
        waiting = np.sum((F1 <= t) & (S2 > t)) - (S2[j] > t)
        out[j] = (e['due'] - t - e['R'] if e['due'] is not None else np.nan,
                  t - T['A'][j], waiting, np.nan if e['dflag'] is None else float(e['dflag']),
                  e['q'], np.nan if e['due'] is None else float(abs(e['due'] - T['D'][j]) <= 5.0), float(late[j]))
    tw.update(np.inf)
    got = len(tw.linkmap); linked = sum(c >= 0 for c in tw.linkmap.values())
    right = sum(c == k for (ri, k), c in tw.linkmap.items())
    ty = [(ri, k) for (ri, k) in tw.linkmap if P['ks'][ri, k] == 2]
    info = dict(recall=right / got, precision=right / linked if linked else np.nan,
                typo_fixed=np.mean([tw.linkmap[x] == x[1] for x in ty]) if ty else np.nan,
                typo_wrong=np.mean([tw.linkmap[x] >= 0 and tw.linkmap[x] != x[1] for x in ty]) if ty else np.nan,
                offM_err=abs(tw.off['M'] - P['ck']['M'][0]), offE_err=abs(tw.off['E'] - P['ck']['E'][0]),
                offQ_err=abs(tw.off['Q'] - P['ck']['Q'][0]))
    return out[WARM:], info


# ------------------------------------------------------------------ per-seed drivers
def seed_main(seed):
    set_plant()
    T = gen_truth(seed); orc = run_sim(T, oracle=True)
    train = 1000 <= seed < 2000
    dec = [] if train else [dict(seed=seed, setting='all', cfg='Oracle', **dec_metrics(T, orc))]
    dl, feats = [], {}
    for name, typ, lvl, *_ in SETTINGS:
        P = make_plan(T, seed, name)
        if not train:
            cfgs = ['C0', 'C1', 'C2', 'C3', 'C4']
            if typ == 'joint':
                cfgs += ['C4b', 'C4c', 'C3-noL1', 'C3-noL2', 'C0-ERP', 'C0-MES', 'C2-ERP', 'C2-MES']
            elif typ == 'rel':
                cfgs += ['C2-ERP', 'C2-MES']
            for c in cfgs:
                dec.append(dict(seed=seed, setting=name, cfg=c, **dec_metrics(T, run_sim(T, P, c))))
        for c in ['C0', 'C1', 'C2', 'C3', 'C4']:
            F, info = features(T, orc, P, c)
            feats[(name, c)] = F
            if not train:
                dl += [dict(seed=seed, setting=name, cfg=c, metric=m, value=v) for m, v in info.items()]
    return dict(seed=seed, dec=dec, dl=dl, feats=feats)


def seed_heldout(seed):
    set_plant()
    T = gen_truth(seed); orc = run_sim(T, oracle=True)
    train = 1000 <= seed < 2000
    dec = [] if train else [dict(seed=seed, setting='all', cfg='Oracle', **dec_metrics(T, orc))]
    dl, feats = [], {}
    for name, typ, lvl, *_ in HELDOUT:
        P = make_plan(T, seed, name)
        cfgs = list(dict.fromkeys(['C0', MATCH[typ], 'C3'] + (['C2-MES'] if typ in ('rel', 'joint') else [])))
        for c in cfgs:
            if not train:
                dec.append(dict(seed=seed, setting=name, cfg=c, **dec_metrics(T, run_sim(T, P, c))))
            if c != 'C2-MES':
                F, info = features(T, orc, P, c)
                feats[(name, c)] = F
                if not train:
                    dl += [dict(seed=seed, setting=name, cfg=c, metric=m, value=v) for m, v in info.items()]
    return dict(seed=seed, dec=dec, dl=dl, feats=feats)


def seed_load(seed):
    dec = []
    for util in (0.80, 0.85, 0.90, 0.95):
        set_plant(util=util)
        T = gen_truth(seed)
        dec.append(dict(seed=seed, util=util, setting='all', cfg='Oracle', **dec_metrics(T, run_sim(T, oracle=True))))
        for name in ('joint20', 'joint40'):
            P = make_plan(T, seed, name)
            for c in ('C0', 'C3'):
                dec.append(dict(seed=seed, util=util, setting=name, cfg=c, **dec_metrics(T, run_sim(T, P, c))))
    set_plant()
    return dict(seed=seed, dec=dec)


def seed_rules(seed):
    set_plant()
    T = gen_truth(seed); dec = []
    for rule in ('CR', 'EDD', 'SPT'):
        dec.append(dict(seed=seed, rule=rule, setting='all', cfg='Oracle',
                        **dec_metrics(T, run_sim(T, oracle=True, rule=rule))))
        for name in ('joint20', 'joint40'):
            P = make_plan(T, seed, name)
            for c in ('C0', 'C3'):
                dec.append(dict(seed=seed, rule=rule, setting=name, cfg=c,
                                **dec_metrics(T, run_sim(T, P, c, rule=rule))))
    return dict(seed=seed, dec=dec)


# ------------------------------------------------------------------ analytics models
def make_model(kind):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    if kind == 'LR':
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=500))
    return make_pipeline(SimpleImputer(strategy='median'),
                         GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=0))


def analytics(res, test, train, base=(0, 1, 2, 3)):
    """Train on the pooled training seeds, score each test seed. One model per setting and configuration.
    base = feature columns used: all four, or (0, 3) for the two that come from records only."""
    from sklearn.metrics import roc_auc_score
    by = {r['seed']: r['feats'] for r in res}
    rows = []
    for key in by[test[0]]:
        name, c = key
        tr = np.vstack([by[s][key] for s in train])
        cols = list(base) + ([4] if c == 'C4' else [])
        for kind in ('LR', 'GB'):
            m = make_model(kind).fit(tr[:, cols], tr[:, 6])
            for s in test:
                te = by[s][key]
                if len(np.unique(te[:, 6])) == 2:
                    rows.append(dict(seed=s, setting=name, cfg=c, model=kind,
                                     auc=roc_auc_score(te[:, 6], m.predict_proba(te[:, cols])[:, 1])))
        for s in test if len(base) == 4 else []:
            te = by[s][key]
            rows.append(dict(seed=s, setting=name, cfg=c, model='due_ok', auc=np.nanmean(te[:, 5])))
            rows.append(dict(seed=s, setting=name, cfg=c, model='due_known', auc=np.mean(~np.isnan(te[:, 5]))))
            if CONFIGS[c][2] == 'score':
                z = te[~np.isnan(te[:, 5])]
                if len(np.unique(z[:, 5])) == 2:
                    rows.append(dict(seed=s, setting=name, cfg=c, model='qAUC', auc=roc_auc_score(z[:, 5], z[:, 4])))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ command line
def run_part(part, seeds, jobs, cache):
    fn = dict(main=seed_main, heldout=seed_heldout, load=seed_load, rules=seed_rules)[part]
    os.makedirs(cache, exist_ok=True)
    todo = [s for s in seeds if not os.path.exists(f'{cache}/{part}_{s}.pkl')]
    t0 = time.time()
    with Pool(jobs) as p:
        for r in p.imap_unordered(fn, todo):
            pickle.dump(r, open(f"{cache}/{part}_{r['seed']}.pkl", 'wb'))
            print(f"{part} seed {r['seed']} done  {time.time() - t0:.0f}s", flush=True)
    return [pickle.load(open(f'{cache}/{part}_{s}.pkl', 'rb')) for s in seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['test', 'main', 'heldout', 'load', 'rules', 'all'])
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    test, train = list(range(30)), list(range(1000, 1010))
    if a.part == 'test':
        test, train, a.out = [2000, 2001], [2002], 'results_test'
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, 'cache')
    parts = ['main', 'heldout', 'load', 'rules'] if a.part in ('all', 'test') else [a.part]
    for part in parts:
        if part in ('main', 'heldout'):
            res = run_part(part, test + train, a.jobs, cache)
            tag = '' if part == 'main' else '_heldout'
            pd.DataFrame([x for r in res for x in r['dec']]).to_csv(f'{a.out}/results_decision{tag}.csv', index=False)
            pd.DataFrame([x for r in res for x in r['dl']]).to_csv(f'{a.out}/results_datalayer{tag}.csv', index=False)
            analytics(res, test, train).to_csv(f'{a.out}/results_analytics{tag}.csv', index=False)
            if part == 'main':      # secondary analysis: features that come from records only (slack, inspection result)
                analytics(res, test, train, base=(0, 3)).to_csv(f'{a.out}/results_analytics_records.csv', index=False)
        else:
            res = run_part(part, test, a.jobs, cache)
            pd.DataFrame([x for r in res for x in r['dec']]).to_csv(f'{a.out}/results_{part}.csv', index=False)
        print('finished', part, flush=True)


if __name__ == '__main__':
    main()
