"""Technical validation of the CrossSysMfg benchmark. Reads only the released files.

  python validate_dataset.py --data ../data --out ../validation

Writes integrity.csv, fault_rates.csv, baselines_by_seed.csv, baselines.csv, baselines_sd.csv and report.txt.
Stops with an error if an integrity check fails.
"""
import os, re, argparse
import numpy as np, pandas as pd

N = 1500; WIN = 60.0
ID = re.compile(r'\s*WO[\s_\-/]*(\d{1,9})\s*', re.I)
LINKED = ('release', 'arrival', 'inspection')          # record types that carry values and must be linked
LAT_SCALE = dict(release=20.0, arrival=4.0, s1_start=3.0, s1_finish=3.0, inspection=30.0, cycle_start=1.5)   # design: median latency (min) at level 1
EXACT_MAX = 0.005                                      # largest share of record times that may equal an event time


def norm(s):
    m = ID.fullmatch(s)
    return int(m.group(1)) if m else -1


def load(data, d, name):
    return pd.read_csv(os.path.join(data, d, name + '.csv.gz'), dtype={'identifier': str}, keep_default_na=False,
                       na_values={c: [''] for c in ('due_date', 'std_time_s1', 'std_time_s2', 'inspection_result',
                                                    'latency', 'due_error', 'std_factor', 'result_flipped')})


def integrity(name, rec, lab, truth):
    c = {}
    d = lab[lab.delivered == 1]
    c['rows_match'] = len(rec) == len(d)
    c['labels_complete'] = bool((lab.groupby(['seed', 'record_type']).job_no.nunique() == N).all()) and len(lab) == lab.seed.nunique() * 6 * N
    g = rec.groupby('seed').record_id
    c['record_id_contiguous'] = bool((g.min() == 1).all() and (g.max() == g.count()).all() and not rec.duplicated(['seed', 'record_id']).any())
    c['receipt_order'] = bool((rec.groupby('seed').received_time.diff().dropna() >= 0).all())
    c['times_finite'] = bool(np.isfinite(rec[['timestamp', 'received_time']].to_numpy()).all())
    m = rec.merge(d, on=['seed', 'record_id', 'system', 'record_type'], how='inner')
    c['join_one_to_one'] = len(m) == len(rec)
    c['latency_consistent'] = bool((m.latency >= 0).all())
    # Share of record times that equal a physical event time of the same seed, at the precision of the files.
    # The controller is the reference clock, so its timestamps are left out.
    key = lambda seed, t: seed.to_numpy().astype(np.int64) * 10 ** 10 + np.rint(t.to_numpy() * 1000).astype(np.int64) + 10 ** 9
    ev = np.unique(np.concatenate([key(truth.seed, truth[col]) for col in ('release_time', 's1_start', 's1_finish')]))
    nc = rec[rec.system != 'CTRL']
    x = dict(exact_receipt_share=float(np.isin(key(rec.seed, rec.received_time), ev).mean()),
             exact_timestamp_share=float(np.isin(key(nc.seed, nc.timestamp), ev).mean()))
    if name != 'clean':                                # no record can be linked by an exact match of its times
        c['no_exact_times'] = max(x.values()) < EXACT_MAX
    if name == 'clean':
        t = m.merge(truth, on=['seed', 'job_no'], suffixes=('', '_t'))
        ev = np.where(t.record_type.isin(['release', 'arrival']), t.release_time,
                      np.where(t.record_type.isin(['s1_start', 'cycle_start']), t.s1_start, t.s1_finish))
        v = t[t.record_type.isin(['release', 'arrival'])]
        q = t[t.record_type == 'inspection']
        c['clean_is_truth'] = bool((t.identifier == t.order_id).all() and np.allclose(t.timestamp, ev) and np.allclose(t.received_time, ev)
                                   and np.allclose(v.due_date, v.due_date_t) and np.allclose(v.std_time_s1, v.std_time_s1_t)
                                   and np.allclose(v.std_time_s2, v.std_time_s2_t) and (q.inspection_result == q.inspection_fail).all()
                                   and len(q) == len(truth))
    return c, m, x


def fault_rates(name, lab, sc):
    val = lab[lab.record_type.isin(['release', 'arrival'])]
    q = lab[lab.record_type == 'inspection']
    r = dict(scenario=name)
    for k in ('format', 'typo', 'lost'):
        r['id_' + k] = (lab.id_fault == k).mean()
    r['id_any'] = (lab.id_fault != 'none').mean(); r['id_any_nominal'] = sc.p_identifier
    for s, w in (('ERP', sc.erp_error_weight), ('MES', sc.mes_error_weight)):
        x = val[val.system == s]
        r[f'due_error_{s}'] = (x.due_error != 0).mean(); r[f'std_error_{s}'] = (x.std_factor != 1).mean()
        r[f'value_error_{s}_nominal'] = w * sc.p_reliability
    r['result_flipped'] = q[q.delivered == 1].result_flipped.mean(); r['result_undelivered'] = 1 - q.delivered.mean()
    r['result_fault_nominal'] = 0.5 * sc.p_reliability
    nr = lab[lab.system != 'CTRL']
    r['jitter_sd'] = nr.jitter.std(); r['jitter_sd_nominal'] = float(np.hypot(2.0 * sc.p_timing, sc.background_jitter_sd))
    for t in LAT_SCALE:
        r['latency_median_' + t] = lab[(lab.record_type == t) & (lab.delivered == 1)].latency.median()
        r[f'latency_median_{t}_nominal'] = sc.p_timing * LAT_SCALE[t] + sc.background_latency_median
    return r


def nearest(ev, x, now):
    """Index of the physical event nearest to time x among events that have happened by time now."""
    o = np.argsort(ev, kind='stable'); e = ev[o]              # stable: two events can share a time at three decimals
    out = np.full(len(x), -1)
    for i in range(len(x)):
        k = np.searchsorted(e, now[i], side='right')          # events that have happened
        if k == 0:
            continue
        j = np.clip(np.searchsorted(e[:k], x[i]), 1, k) if k > 1 else 1
        c = j - 1 if j == k or abs(e[j - 1] - x[i]) <= abs(e[j] - x[i]) else j
        out[i] = o[c]
    return out


def learn_times(mt):
    """Fitted on the training seeds only, for each linked record type: the median receipt latency, and the
    weight of the timestamp against the receipt time when both are used to estimate the event time (inverse
    error variance). The timestamp error is the jitter plus the part of the clock offset that one constant
    per seed and source does not remove. The receipt error is the spread of the latency."""
    out = {}
    for rt in LINKED:
        x = mt[mt.record_type == rt]
        res = x.clock_offset - x.groupby('seed').clock_offset.transform('median') + x.jitter
        vt, vr = float(res.var(ddof=0)), float(x.latency.var(ddof=0))
        w = 1.0 if vt == 0 else 0.0 if vr == 0 else (1 / vt) / (1 / vt + 1 / vr)
        out[rt] = (float(x.latency.median()), w)
    return out


def link_baselines(m, truth_seed, off, TM):
    """B0 exact string match, B1 normalised identifier, B2 normalised identifier with a time check
    and single-digit repair (the L1 function without clock correction).
    B3 time only: ignore the identifier. Estimate the event time from the timestamp (after removing the
    estimated clock offset) and from the receipt time (after removing the median latency of the record type),
    weighted as fitted on the training seeds, and take the nearest physical event that has happened by the
    receipt time. B4 combined: B2 on offset-corrected times, falling back to B3.
    B5 and B6 are B3 with one of the two times only: the timestamp, or the receipt time."""
    A = truth_seed.release_time.to_numpy(); F = truth_seed.s1_finish.to_numpy()
    x = m[m.record_type.isin(LINKED)]
    ids = x.identifier.to_numpy(); true = x.job_no.to_numpy() - 1
    ts = x.timestamp.to_numpy(); now = x.received_time.to_numpy(); isq = (x.record_type == 'inspection').to_numpy()
    canon = {f"WO-{j + 1:05d}": j for j in range(N)}
    b0 = np.array([canon.get(s, -1) for s in ids])
    nn = np.array([norm(s) for s in ids])
    b1 = np.where((nn >= 1) & (nn <= N), nn - 1, -1)
    b2 = np.full(len(ids), -1)
    for i in range(len(ids)):
        n = nn[i]
        if n < 1 or n > 99999:
            continue
        ctx = F if isq[i] else A
        ok = lambda c: 0 <= c < N and ctx[c] <= now[i] and abs(ctx[c] - ts[i]) <= WIN
        if ok(n - 1):
            b2[i] = n - 1; continue
        s = f"{n:05d}"; hits = set()
        for p in range(5):
            for d in '0123456789':
                if d != s[p]:
                    c = int(s[:p] + d + s[p + 1:]) - 1
                    if ok(c):
                        hits.add(c)
        if len(hits) == 1:
            b2[i] = hits.pop()
    src = x.system.map(off).to_numpy()
    tc = ts - src                                              # record time on the reference clock (estimated)
    med = x.record_type.map({k: v[0] for k, v in TM.items()}).to_numpy()
    w = x.record_type.map({k: v[1] for k, v in TM.items()}).to_numpy()
    tr = now - med                                             # event time estimated from the receipt time
    tb = w * tc + (1 - w) * tr                                 # event time estimated from both times
    b3 = np.full(len(ids), -1); b5 = np.full(len(ids), -1); b6 = np.full(len(ids), -1)
    for q in (False, True):
        sel = isq == q
        for b, t in ((b3, tb), (b5, tc), (b6, tr)):
            b[sel] = nearest(F if q else A, t[sel], now[sel])
    b4 = np.full(len(ids), -1)
    for i in range(len(ids)):
        n = nn[i]
        if 1 <= n <= 99999:
            ctx = F if isq[i] else A
            ok = lambda c: 0 <= c < N and ctx[c] <= now[i] and abs(ctx[c] - tc[i]) <= WIN
            if ok(n - 1):
                b4[i] = n - 1; continue
            s = f"{n:05d}"; hits = set()
            for p in range(5):
                for d in '0123456789':
                    if d != s[p]:
                        c = int(s[:p] + d + s[p + 1:]) - 1
                        if ok(c):
                            hits.add(c)
            if len(hits) == 1:
                b4[i] = hits.pop(); continue
        b4[i] = b3[i]
    out = {}
    ty = (x.id_fault == 'typo').to_numpy()
    for k, b in (('exact', b0), ('normalise', b1), ('repair', b2), ('time', b3), ('combined', b4)):
        out[f'recall_{k}'] = (b == true).mean()
        out[f'precision_{k}'] = (b == true).sum() / max((b >= 0).sum(), 1)
        out[f'typo_fixed_{k}'] = (b[ty] == true[ty]).mean() if ty.any() else np.nan
    out['recall_timestamp'] = (b5 == true).mean(); out['recall_receipt'] = (b6 == true).mean()
    return out, nn


def clock_baseline(m, ck):
    """Batch estimate of each source clock offset from pairs of records about the same event."""
    nn = np.array([norm(s) for s in m.identifier])
    m = m.assign(key=nn)
    m = m[m.key >= 1]

    def diff(a, b):
        x = m[m.record_type == a].drop_duplicates('key', keep=False).set_index('key').timestamp
        y = m[m.record_type == b].drop_duplicates('key', keep=False).set_index('key').timestamp
        d = (x - y).dropna()
        return d.median() if len(d) else 0.0
    oM = diff('s1_start', 'cycle_start'); oE = oM + diff('release', 'arrival'); oQ = oM + diff('inspection', 's1_finish')
    b = ck.set_index('system').base_offset
    return (dict(offset_err_MES=abs(oM - b['MES']), offset_err_ERP=abs(oE - b['ERP']), offset_err_QMS=abs(oQ - b['QMS'])),
            dict(ERP=oE, MES=oM, QMS=oQ, CTRL=0.0))


def value_baseline(m, truth_seed):
    t = m.merge(truth_seed[['job_no', 'due_date', 'std_time_s1', 'std_time_s2', 'inspection_fail']], on='job_no', suffixes=('', '_t'))
    out = {}
    for s, rt in (('ERP', 'release'), ('MES', 'arrival')):
        v = t[t.record_type == rt]
        out[f'due_ok_{s}'] = (np.abs(v.due_date - v.clock_offset - v.due_date_t) <= 5).mean()
        out[f'due_ok_raw_{s}'] = (np.abs(v.due_date - v.due_date_t) <= 5).mean()
        out[f'std_ok_{s}'] = ((np.abs(v.std_time_s1 - v.std_time_s1_t) <= 1.5) & (np.abs(v.std_time_s2 - v.std_time_s2_t) <= 1.5)).mean()
    q = t[t.record_type == 'inspection']
    out['result_ok'] = (q.inspection_result == q.inspection_fail).mean()
    out['result_received'] = len(q) / N
    return out


def learn_reconcile(truth, lab_train):
    """Fitted on the training seeds only: the catalogue of standard-time pairs, the range of the due-date
    allowance (due date minus release, divided by total standard time), and the source whose copies were
    wrong less often in this scenario."""
    tr = truth[truth.split == 'train']
    cat = set(zip(tr.std_time_s1.round(3), tr.std_time_s2.round(3)))
    ratio = (tr.due_date - tr.release_time) / (tr.std_time_s1 + tr.std_time_s2)
    v = lab_train[lab_train.record_type.isin(['release', 'arrival'])]
    err = v.assign(bad=(v.due_error != 0) | (v.std_factor != 1)).groupby('system').bad.mean()
    return dict(cat=cat, lo=ratio.min(), hi=ratio.max(), default='MES' if err.get('MES', 0) <= err.get('ERP', 0) else 'ERP')


def reconcile_baseline(m, truth_seed, off, R):
    """Given correct links (from the labels), pick one copy of each value per job. Standard times: the copy
    whose pair is in the catalogue. Due date: the copy whose allowance lies in the learned range, after
    removing the estimated clock offset. Ties go to the more reliable source learned on the training seeds."""
    v = m[m.record_type.isin(['release', 'arrival'])]
    t = truth_seed.set_index('job_no')
    E = v[v.system == 'ERP'].set_index('job_no'); M = v[v.system == 'MES'].set_index('job_no')
    jobs = t.index.intersection(E.index).intersection(M.index)
    t, E, M = t.loc[jobs], E.loc[jobs], M.loc[jobs]
    d, o = R['default'], 'ERP' if R['default'] == 'MES' else 'MES'
    X = {'ERP': E, 'MES': M}
    cat = {k: np.array([(a, b) in R['cat'] for a, b in zip(X[k].std_time_s1.round(3), X[k].std_time_s2.round(3))]) for k in X}
    use_o = cat[o] & ~cat[d]                                   # standard times: the copy in the catalogue
    s1 = np.where(use_o, X[o].std_time_s1, X[d].std_time_s1); s2 = np.where(use_o, X[o].std_time_s2, X[d].std_time_s2)
    rel = t.release_time.to_numpy()
    due = {k: (X[k].due_date - off[k]).to_numpy() for k in X}
    dok = {k: ((due[k] - rel) / (s1 + s2) >= R['lo']) & ((due[k] - rel) / (s1 + s2) <= R['hi']) for k in X}
    due = np.where(dok[o] & ~dok[d], due[o], due[d])          # due date: the copy with a plausible allowance
    return dict(recon_due_ok=float(np.mean(np.abs(due - t.due_date.to_numpy()) <= 5)),
                recon_std_ok=float(np.mean((np.abs(s1 - t.std_time_s1.to_numpy()) <= 1e-6) & (np.abs(s2 - t.std_time_s2.to_numpy()) <= 1e-6))))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='../data'); ap.add_argument('--out', default='../validation')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    truth = pd.read_csv(os.path.join(a.data, 'truth', 'jobs.csv.gz'))
    scen = pd.read_csv(os.path.join(a.data, 'scenarios.csv')); clocks = pd.read_csv(os.path.join(a.data, 'clocks.csv'))
    split = pd.read_csv(os.path.join(a.data, 'splits.csv'))
    tc = dict(rows=len(truth) == len(split) * N,
              order=bool(((truth.s1_start >= truth.release_time - 1e-6) & (truth.s1_finish > truth.s1_start) &
                          (truth.s2_start >= truth.s1_finish - 1e-6) & (truth.completion_time > truth.s2_start)).all()),
              tardiness=bool(np.allclose(truth.tardiness, np.maximum(0, truth.completion_time - truth.due_date), atol=2e-3)))
    assert all(tc.values()), tc
    test = set(split[split.split == 'test'].seed); train = set(split[split.split == 'train'].seed)
    integ, rates, base = [], [], []
    for sc in scen.itertuples():
        rec = load(a.data, 'records', sc.scenario); lab = load(a.data, 'labels', sc.scenario)
        c, m, x = integrity(sc.scenario, rec, lab, truth)
        assert all(c.values()), (sc.scenario, c)
        integ.append(dict(scenario=sc.scenario, records=len(rec), label_rows=len(lab), seeds=rec.seed.nunique(), checks_passed=len(c),
                          **{k: round(v, 5) for k, v in x.items()}))
        rates.append(fault_rates(sc.scenario, lab, sc))
        R = learn_reconcile(truth, lab[lab.seed.isin(train)])
        TM = learn_times(m[m.seed.isin(train)])
        for seed, ms in m[m.seed.isin(test)].groupby('seed'):
            ts_ = truth[truth.seed == seed]
            r = dict(scenario=sc.scenario, seed=seed)
            ce, off = clock_baseline(ms, clocks[(clocks.scenario == sc.scenario) & (clocks.seed == seed)])
            lk, _ = link_baselines(ms, ts_, off, TM); r.update(lk); r.update(ce)
            r.update(value_baseline(ms, ts_))
            r.update(reconcile_baseline(ms, ts_, off, R))
            base.append(r)
        print(sc.scenario, 'ok', flush=True)
    pd.DataFrame(integ).to_csv(os.path.join(a.out, 'integrity.csv'), index=False)
    pd.DataFrame(rates).round(4).to_csv(os.path.join(a.out, 'fault_rates.csv'), index=False)
    b = pd.DataFrame(base); b.round(5).to_csv(os.path.join(a.out, 'baselines_by_seed.csv'), index=False)
    order = list(scen.scenario)
    mean = b.drop(columns='seed').groupby('scenario').mean().loc[order]
    mean.round(4).to_csv(os.path.join(a.out, 'baselines.csv'))
    sd = b.drop(columns='seed').groupby('scenario').std(ddof=1).loc[order]
    sd.round(4).to_csv(os.path.join(a.out, 'baselines_sd.csv'))
    tot = pd.DataFrame(integ)
    with open(os.path.join(a.out, 'report.txt'), 'w') as f:
        f.write(f"scenarios {len(scen)}  seeds {len(split)}  jobs {len(truth)}  delivered records {tot.records.sum()}  label rows {tot.label_rows.sum()}\n")
        f.write(f"truth checks {tc}\nall integrity checks passed for {len(integ)} scenario files\n")
    print(open(os.path.join(a.out, 'report.txt')).read())


if __name__ == '__main__':
    main()
