"""Export the CrossSysMfg benchmark: per-system records, fault labels and ground truth.

Every seed is one physical history of the plant (the clean-data critical-ratio schedule).
Every scenario applies a different set of faults to the records the source systems report
about that same history. Usage:  python export_benchmark.py --out ../data [--jobs 4]
"""
import os, sys, io, gzip, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dt_experiment as dt

SPLITS = {'train': list(range(1000, 1010)), 'dev': list(range(2000, 2005)), 'test': list(range(0, 30))}
SEEDS = [(s, k) for k in ('train', 'dev', 'test') for s in SPLITS[k]]
SCEN = dt.SETTINGS + dt.HELDOUT
SYSTEM = ['ERP', 'MES', 'MES', 'MES', 'QMS', 'CTRL']
RTYPE = ['release', 'arrival', 's1_start', 's1_finish', 'inspection', 'cycle_start']
IDF = np.array(['none', 'format', 'typo', 'lost'])
DEC = 3


def truth_frame(seed, split, T, orc):
    N = dt.N
    cls = np.searchsorted(dt.CL_S1, T['s1'])
    C, D = orc['C'], T['D']
    return pd.DataFrame(dict(
        seed=seed, split=split, job_no=np.arange(1, N + 1), order_id=[dt.canonical(j) for j in range(N)],
        product_class=cls, release_time=T['A'], due_date=D, std_time_s1=T['s1'], std_time_s2=T['s2'],
        proc_time_s1=T['p1'], proc_time_s2=T['p2tot'], inspection_fail=T['defect'].astype(int),
        s1_start=orc['S1'], s1_finish=orc['F1'], s2_start=orc['S2'], completion_time=C,
        tardiness=np.maximum(0, C - D), late=(C > D).astype(int), warmup=(np.arange(N) < dt.WARM).astype(int)))


def scenario_frames(seed, T, orc, name):
    """Records as delivered (sorted by receipt time) and one label row per generated record."""
    N = dt.N
    P = dt.make_plan(T, seed, name)
    A, S1, F1 = T['A'], orc['S1'], orc['F1']
    ev = {dt.ERP: A, dt.MARR: A, dt.MS1: S1, dt.MF1: F1, dt.QMS: F1, dt.CTRL: S1}
    rows = []
    nan = np.full(N, np.nan)
    for ri in range(dt.R):
        t = ev[ri]
        off = np.array([P['clock'](dt.SRC[ri], x) for x in t])
        ts = t + off + P['jit'][ri]
        rec = t + P['lat'][ri]
        src = 0 if ri == dt.ERP else 1 if ri == dt.MARR else None
        due = P['due'][src] if src is not None else nan
        a = P['s1'][src] if src is not None else nan
        b = P['s2'][src] if src is not None else nan
        derr = due - (T['D'] + np.array([P['clock']('EM'[src], x) for x in A])) if src is not None else nan
        fac = a / T['s1'] if src is not None else nan
        res = P['qval'].astype(float) if ri == dt.QMS else nan
        flip = (P['qval'] != T['defect']).astype(float) if ri == dt.QMS else nan
        rows.append(pd.DataFrame(dict(
            seed=seed, rtype_i=ri, job_no=np.arange(1, N + 1), system=SYSTEM[ri], record_type=RTYPE[ri],
            identifier=P['ids'][ri], timestamp=ts, received_time=rec, due_date=due, std_time_s1=a, std_time_s2=b,
            inspection_result=res, id_fault=IDF[P['ks'][ri]], clock_offset=off, jitter=P['jit'][ri],
            latency=P['lat'][ri], due_error=derr, std_factor=fac, result_flipped=flip)))
    df = pd.concat(rows, ignore_index=True)
    df['delivered'] = np.isfinite(df['received_time']).astype(int)
    df = df.sort_values(['delivered', 'received_time', 'rtype_i', 'job_no'], ascending=[False, True, True, True],
                        kind='mergesort').reset_index(drop=True)
    df['record_id'] = np.where(df['delivered'] == 1, np.arange(1, len(df) + 1), 0)
    for c in ('due_error',):
        df[c] = df[c].round(6)
    rec_cols = ['seed', 'record_id', 'system', 'record_type', 'identifier', 'timestamp', 'received_time',
                'due_date', 'std_time_s1', 'std_time_s2', 'inspection_result']
    lab_cols = ['seed', 'record_id', 'system', 'record_type', 'job_no', 'delivered', 'id_fault', 'clock_offset',
                'jitter', 'latency', 'due_error', 'std_factor', 'result_flipped']
    recs = df.loc[df['delivered'] == 1, rec_cols].copy()
    labs = df[lab_cols].copy()
    recs['inspection_result'] = recs['inspection_result'].astype('Int64')      # 0, 1 or empty
    labs['result_flipped'] = labs['result_flipped'].astype('Int64')
    labs.loc[labs['delivered'] == 0, ['latency']] = np.nan
    ck = pd.DataFrame([dict(scenario=name, seed=seed, system={'E': 'ERP', 'M': 'MES', 'Q': 'QMS', 'C': 'CTRL'}[s],
                            base_offset=v[0], drift_coef=v[1], step_coef=v[2], span=A[-1], step_time=A[N // 2])
                       for s, v in P['ck'].items()])
    return recs, labs, ck


def one_seed(arg):
    seed, split = arg
    dt.set_plant()
    T = dt.gen_truth(seed); orc = dt.run_sim(T, oracle=True)
    out = {'truth': truth_frame(seed, split, T, orc)}
    for s in SCEN:
        out[s[0]] = scenario_frames(seed, T, orc, s[0])
    return out


def scenario_table():
    rows = []
    for grp, lst in (('designed', dt.SETTINGS), ('held-out', dt.HELDOUT)):
        for name, typ, lvl, ls, lt, lr, held in lst:
            H = dict(dt.DEFAULT_HELD); H.update(held)
            rows.append(dict(scenario=name, group=grp, family={'none': 'clean', 'sem': 'identifier', 'temp': 'timing',
                             'rel': 'reliability', 'joint': 'joint'}[typ], level_pct=lvl, p_identifier=ls, p_timing=lt,
                             p_reliability=lr, typo_kind=H['typo'], share_format=H['mix'][0],
                             share_typo=round(H['mix'][1] - H['mix'][0], 3), share_lost=round(1 - H['mix'][1], 3),
                             clock_drift=H['drift'], clock_step=H['step'], value_error_size=H['rel_mag'],
                             erp_error_weight=H['pE'], mes_error_weight=H['pM'],
                             background_jitter_sd=dt.BG_JIT if typ != 'none' else 0.0,
                             background_latency_median=dt.BG_LAT if typ != 'none' else 0.0))
    return pd.DataFrame(rows)


class GzText:
    """Text writer for a gzip file with a fixed header (no file name, no time stamp),
    so that two exports in the same software environment are byte-identical."""
    def __init__(self, path):
        self.raw = open(path, 'wb')
        self.gz = gzip.GzipFile(filename='', mode='wb', compresslevel=6, fileobj=self.raw, mtime=0)
        self.txt = io.TextIOWrapper(self.gz, encoding='utf-8', newline='')

    def close(self):
        self.txt.close(); self.raw.close()


def tidy(df):
    """Write values that would print as -0.000 as 0.000. All other printed values are unchanged."""
    c = df.select_dtypes('float').columns
    df[c] = df[c].where(df[c].abs() >= 0.5 * 10 ** -DEC, 0.0).where(df[c].notna())
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='../data'); ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--seeds', type=int, default=0, help='limit the number of seeds (for a quick test)')
    a = ap.parse_args()
    seeds = SEEDS[:a.seeds] if a.seeds else SEEDS
    for d in ('truth', 'records', 'labels'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    fmt = f'%.{DEC}f'
    fh = {('truth', 'jobs'): GzText(os.path.join(a.out, 'truth', 'jobs.csv.gz'))}
    for s in SCEN:
        for d in ('records', 'labels'):
            fh[(d, s[0])] = GzText(os.path.join(a.out, d, s[0] + '.csv.gz'))
    cks = []
    with Pool(a.jobs) as pool:
        for i, r in enumerate(pool.imap(one_seed, seeds, chunksize=1)):
            hdr = i == 0
            tidy(r['truth']).to_csv(fh[('truth', 'jobs')].txt, index=False, header=hdr, float_format=fmt)
            for s in SCEN:
                recs, labs, ck = r[s[0]]
                tidy(recs).to_csv(fh[('records', s[0])].txt, index=False, header=hdr, float_format=fmt)
                tidy(labs).to_csv(fh[('labels', s[0])].txt, index=False, header=hdr, float_format=fmt)
                cks.append(ck)
    for f in fh.values():
        f.close()
    ckd = pd.concat(cks)
    num = ['base_offset', 'drift_coef', 'step_coef', 'span', 'step_time']
    ckd[num] = ckd[num].round(DEC) + 0.0
    ckd.to_csv(os.path.join(a.out, 'clocks.csv'), index=False, float_format=fmt)
    scenario_table().to_csv(os.path.join(a.out, 'scenarios.csv'), index=False)
    pd.DataFrame([dict(seed=s, split=k) for s, k in seeds]).to_csv(os.path.join(a.out, 'splits.csv'), index=False)
    print('seeds', len(seeds), 'scenarios', len(SCEN))


if __name__ == '__main__':
    main()
