# CrossSysMfg

A synthetic benchmark dataset of cross-system manufacturing records with injected faults and ground truth.

Version 1.2.0. DOI: [10.5281/zenodo.24633472](https://doi.org/10.5281/zenodo.24633472). Authors: Ashwin Krishnappa Kumar (ORCID [0009-0007-7020-4227](https://orcid.org/0009-0007-7020-4227)), Tesla, Inc., Austin, TX 78725, USA; Srihari Srithar (ORCID [0009-0007-3658-2371](https://orcid.org/0009-0007-3658-2371)), Independent Researcher, Leander, TX 78641, USA.

The first author is employed by Tesla, Inc. This work is independent of that employment. It was not funded or endorsed by Tesla, Inc., uses no data from Tesla, Inc. and does not represent the views or opinions of Tesla, Inc.

## What this is

Four source systems report on the same simulated two-stage plant: a planning system (ERP), an execution system (MES), a quality system (QMS) and a machine controller. Their records disagree about identity, timing and values, at rates that are set by design. Every fault is labelled, and the full ground truth is included.

**The data are fully synthetic.** No plant data were used. The parameters are stylised values, not measurements from a factory.

| Item | Count |
|---|---|
| Scenarios | 27 (17 designed, 10 held-out) |
| Seeds (replications) | 45 (10 train, 5 dev, 30 test) |
| Jobs | 67,500 (1,500 per seed) |
| Delivered records | 10,799,969 |
| Label rows (one per generated record) | 10,935,000 |
| Size of the data files | about 295 MB (gzip) |

Use it for record linkage, clock-offset estimation, value reconciliation (truth discovery), data-quality scoring, and prediction or decisions under data faults.

## Folder layout

```
data/
  records/<scenario>.csv.gz   records as the integration layer receives them
  labels/<scenario>.csv.gz    one row per generated record: true job and faults
  truth/jobs.csv.gz           ground truth for every job
  scenarios.csv               design parameters of each scenario
  clocks.csv                  true clock of each source system, per scenario and seed
  splits.csv                  seed to split
validation/                   outputs of the technical validation
figures/                      figures of the data descriptor (PNG and PDF)
code/                         generator, export, validation, figures, checksums
checksums.csv                 SHA-256 of every data file, stored and uncompressed
LICENSE-DATA.txt, LICENSE-CODE.txt, CITATION.cff
```

All times are in minutes from the start of a replication. Numbers have three decimals. Empty cells mean "does not apply".

## Quick start

```python
import pandas as pd

rec = pd.read_csv("data/records/joint20.csv.gz", dtype={"identifier": str}, keep_default_na=False,
                  na_values={c: [""] for c in ("due_date", "std_time_s1", "std_time_s2", "inspection_result")})
lab = pd.read_csv("data/labels/joint20.csv.gz")
truth = pd.read_csv("data/truth/jobs.csv.gz")

# join each delivered record to its label, then to the true job
m = rec.merge(lab[lab.delivered == 1], on=["seed", "record_id", "system", "record_type"])
m = m.merge(truth, on=["seed", "job_no"], suffixes=("", "_true"))
```

Read `identifier` as text and keep empty strings. A lost identifier is an empty string, not a missing value.

## Columns

### data/records/&lt;scenario&gt;.csv.gz

| Column | Description |
|---|---|
| seed | Replication seed. One seed is one physical history of the plant. |
| record_id | Running number in order of receipt within a seed. Joins a record to its label. |
| system | ERP, MES, QMS or CTRL (controller). |
| record_type | release (ERP); arrival, s1_start, s1_finish (MES); inspection (QMS); cycle_start (CTRL). |
| identifier | Order identifier as the source wrote it. May be reformatted, mistyped or empty. |
| timestamp | Event time on the clock of the source system. |
| received_time | Time on the reference clock at which the record is received. |
| due_date | Due date on the source clock. Release and arrival records only. |
| std_time_s1, std_time_s2 | Standard processing times of stage 1 and stage 2. Release and arrival records only. |
| inspection_result | 1 if the job is reported as failed, else 0. Inspection records only. |

### data/labels/&lt;scenario&gt;.csv.gz

| Column | Description |
|---|---|
| seed, record_id | Join keys. record_id is 0 for a record that was never delivered. |
| system, record_type | As in the record file. |
| job_no | True job of the record. |
| delivered | 1 if the record is in the record file. |
| id_fault | none, format, typo or lost. |
| clock_offset | Offset of the source clock from the reference clock at the event time. |
| jitter | Random error added to the timestamp. |
| latency | Delay between the event and the receipt. Empty if not delivered. |
| due_error | Error added to the due date. 0 if correct. Release and arrival records only. |
| std_factor | Factor applied to both standard times. 1 if correct. Release and arrival records only. |
| result_flipped | 1 if the reported inspection result is wrong. Inspection records only. |

For a delivered record: `timestamp = event time + clock_offset + jitter` and `received_time = event time + latency`. The event is the release of the job (release, arrival), the start of stage 1 (s1_start, cycle_start) or the finish of stage 1 (s1_finish, inspection).

### data/truth/jobs.csv.gz

| Column | Description |
|---|---|
| seed, split | Replication seed and its split. |
| job_no, order_id | Job number (1 to 1500) and canonical identifier, for example WO-00042. |
| product_class | 0, 1 or 2. Fixes the standard times. |
| release_time, due_date | True release time and true due date. |
| std_time_s1, std_time_s2 | True standard processing times. |
| proc_time_s1, proc_time_s2 | Actual processing times. Stage 2 includes rework after a failed inspection. |
| inspection_fail | 1 if the job failed inspection after stage 1. |
| s1_start, s1_finish, s2_start, completion_time | Physical schedule of the job. |
| tardiness, late | max(0, completion_time - due_date) and its indicator. |
| warmup | 1 for the first 300 jobs of a seed (start-up phase). |

### data/scenarios.csv

| Column | Description |
|---|---|
| scenario, group, family | Name, designed or held-out, and fault family (clean, identifier, timing, reliability, joint). |
| level_pct | Level in percent. |
| p_identifier, p_timing, p_reliability | Level of each fault family as a fraction. |
| typo_kind | sub1 (one digit replaced), swap (two adjacent digits swapped), sub2 (two digits replaced). |
| share_format, share_typo, share_lost | Shares of the three identifier faults among altered identifiers. |
| clock_drift, clock_step | 1 if clocks drift or step in this scenario. |
| value_error_size | large or small. |
| erp_error_weight, mes_error_weight | Probability of a value error in each copy, as a multiple of p_reliability. |
| background_jitter_sd | Background timestamp noise (SD, minutes) on ERP, MES and QMS records. 2 in every scenario except clean, where it is 0. |
| background_latency_median | Background receipt latency (median, minutes) on every record. 2 in every scenario except clean, where it is 0. |

### data/clocks.csv

One row per scenario, seed and source system. The offset of a clock at time t is

`base_offset + drift_coef * (t / span - 0.5) + step_coef * (t > step_time)`

The controller is the reference clock, so its coefficients are zero.

## Scenarios

| Scenario | What differs from the clean scenario |
|---|---|
| clean | Nothing. Records equal the ground truth. |
| sem10 to sem40 | 10 to 40% of identifiers altered: 60% reformatted, 30% mistyped (one digit replaced), 10% lost. |
| temp10 to temp40 | Constant clock offsets per source, timestamp jitter and receipt latency, scaled by the level. |
| rel10 to rel40 | Wrong due dates and standard times, more often in the ERP copy than in the MES copy. Wrong or undelivered inspection results. |
| joint10 to joint40 | All three families at the same level. |
| h_sem_swap | Typos swap two adjacent digits. |
| h_sem_sub2 | Typos replace two digits. |
| h_sem_typoheavy | 60% of altered identifiers are typos. |
| h_temp_drift | Clock offsets drift linearly. |
| h_temp_step | Clock offsets jump once, at mid-replication. |
| h_rel_small | Value errors are small enough to pass simple validity rules. |
| h_rel_mesworse | The MES copy is wrong more often than the ERP copy. |
| h_rel_equal | Both copies are wrong equally often. |
| h_joint_a | Swap typos, clock drift and small value errors. |
| h_joint_b | Swap typos, clock step and a less reliable MES copy. |

The held-out scenarios (prefix `h_`) all use the 40% level. Do not tune on them.

Every scenario except `clean` also adds two kinds of background noise, on top of any timing faults:

- **Timestamp noise** with a standard deviation of 2 minutes on the ERP, MES and QMS records. Source systems never stamp an event at exactly the time the shop floor records it.
- **Receipt latency** with a median of 2 minutes on every record. A record always takes some time to reach the integration layer. The median latency of a record type is the level times its latency scale, plus 2 minutes.

Without them, a record in the identifier scenarios would carry the exact time of its physical event, and could be linked by time alone.

## Rules for fair use of the benchmark

- **Inputs.** A method may use the record files. It may also use the physical event times of a job from the truth file (`release_time`, `s1_start`, `s1_finish`, `s2_start`, `completion_time`), looked up by `job_no`. `job_no` is also the canonical order number (`order_id` is `WO-` plus `job_no` in five digits), so this lookup works like an MES dispatch list keyed by order.
- **Not inputs.** The attributes of a job in the truth file (`due_date`, `std_time_s1`, `std_time_s2`, `inspection_fail`) and every column of a label file are targets only.
- **Say what you use.** Records can be linked partly by time alone (see `recall_time`, `recall_timestamp` and `recall_receipt` in `validation/baselines.csv`). The two copies of a value also agree unless one is faulty, so a release record and an arrival record can be paired by their values. Report whether a method uses identifiers, timestamps, receipt times or values.
- **Splits.** Fit on the train seeds (1000 to 1009). Tune on the dev seeds (2000 to 2004). Report on the test seeds (0 to 29), as a mean over seeds with a measure of spread.
- **Warm-up.** Exclude jobs with `warmup = 1` from schedule-based metrics such as tardiness. Record-level scores such as linkage recall use all jobs.

## Validation

`validation/` holds the outputs of the checks reported in the data descriptor.

| File | Content |
|---|---|
| report.txt | Totals and the pass message of the integrity checks. |
| integrity.csv | Row counts and number of checks passed per scenario, with the share of record times that equal a physical event time. |
| fault_rates.csv | Realised against designed fault rates, timestamp noise and latency medians per scenario. |
| baselines.csv, baselines_by_seed.csv, baselines_sd.csv | Baseline scores on the test seeds (mean, per seed, standard deviation over seeds): five linkage rules (exact, normalised, repaired, time only, combined), the time-only rule with the timestamp alone and with the receipt time alone, a clock-offset estimate, value agreement per source and a reconciliation rule fitted on the training seeds. |
| generator_agreement.csv | Linkage scores from the generator's own streaming rules against the scores computed from the files. |
| closed_loop.csv, closed_loop_by_seed.csv | Mean tardiness when dispatching uses the faulty records, with paired differences and 95% confidence intervals. |

## Reproduce

Python 3 with NumPy and pandas. Run from the `code/` folder.

```bash
pip install -r requirements.txt

python checksums.py --data ../data --verify ../checksums.csv     # check the download
python validate_dataset.py --data ../data --out ../validation    # integrity, fault rates, baselines
python generator_checks.py --validation ../validation            # agreement with the generator, closed loop

python export_benchmark.py --out ../data_regenerated --jobs 4    # regenerate the dataset (one to three minutes)
python checksums.py --data ../data_regenerated --verify ../checksums.csv
```

Release 1.2 was produced with Python 3.9.25, NumPy 2.0.2 and pandas 2.3.3. A second run in that environment gave byte-identical files. Python 3.13.18 with NumPy 2.5.3 and pandas 3.0.5 gave the same content in every file, with different compressed bytes in 55 of the 58 files, and identical validation outputs. Other versions may differ, because NumPy does not guarantee identical random streams across releases. The checksum tool reports both cases.

| Script | Purpose |
|---|---|
| dt_experiment.py | Plant simulation, fault model and streaming data-layer functions. Its command-line modes (`main`, `heldout`, `load`, `rules`) run a wider experiment and are not needed for the dataset. |
| export_benchmark.py | Writes the dataset. The seeds and splits are at the top of the file. |
| validate_dataset.py | Technical validation. Reads only the released files. |
| generator_checks.py | Checks that need the generator: agreement and closed-loop example. |
| make_figures.py | Figures of the data descriptor. |
| checksums.py | Writes or verifies checksums. |

## Limitations

- The data are synthetic. Fault rates and magnitudes are design choices. Scores on this benchmark do not predict scores on plant data.
- One plant layout, one routing and one dispatching rule. Records cover stage 1 and inspection. Stage 2 appears only in the ground truth.
- Faults are independent across records, apart from the shared clock of a source system. Real faults are often bursty.
- One identifier pattern. No free text and no master data.
- The background timestamp noise (SD 2 minutes) and the background receipt latency (median 2 minutes) are design choices. How well records can be linked by time alone depends on them and on the arrival rate.

## Version history

Versions 1.0 and 1.1 were development versions and were not released. Version 1.2 is the first public release.

### Changes in version 1.2 (from 1.1)

- Background receipt latency (median 2 minutes) on every record in every scenario except `clean`. In 1.1 the latency was zero whenever the timing level was zero, so `received_time` equalled the physical event time in the identifier and reliability scenarios, and records could be linked by an exact match of receipt time and event time (100% in `sem40`). All other random draws are unchanged: identifiers, timestamps, values, clocks, the ground truth and the `clean` scenario are the same as in 1.1.
- The time-only linkage baseline now uses both times of a record (timestamp and receipt time), with weights fitted on the training seeds. `baselines.csv` also reports each time alone (`recall_timestamp`, `recall_receipt`).
- New integrity check: outside `clean`, no more than 0.5% of receipt times, or of ERP, MES and QMS timestamps, may equal a physical event time. The realised shares are in `integrity.csv` (at most 0.07%, the level expected by chance at three decimals).
- `fault_rates.csv` compares realised latency medians with their design values.
- The time-only rule sorts events with a stable sort, so that jobs whose events share a time at three decimals are linked the same way on every platform.
- New column `background_latency_median` in `scenarios.csv`.

### Changes in version 1.1 (from 1.0)

- Background timestamp noise (SD 2 minutes) on ERP, MES and QMS records in every scenario except `clean`. In 1.0 the timestamps of the identifier scenarios equalled the physical event times, so records could be linked by time alone (99.99% in `sem40`). All other random draws are unchanged.
- New baselines: time-only and combined linkage, and a value reconciliation rule fitted on the training seeds. Standard deviations over seeds in `baselines_sd.csv`. Paired differences with 95% confidence intervals in `closed_loop.csv`.
- The generator compares times at the three-decimal precision of the files, so that its linkage decisions match a rule run on the files at the edge of the time window.
- New column `background_jitter_sd` in `scenarios.csv`. Clearer rules on permitted inputs and the warm-up flag.

## Related code

The generator extends the simulation script of an earlier study by the first author on data-layer functions for a plant-level digital twin. That study was not published. Its script and result tables are at https://github.com/ashwinkrkumar/data-centric-digital-twin. The records, labels and ground-truth files of CrossSysMfg were not part of it.

## How the code was written

The generator, export and validation code were written with the help of an AI coding assistant (Claude, Anthropic) under the first author's direction. The version 1.1 revisions were made with the same assistant under the second author's direction, and the version 1.2 revisions under the first author's direction. The authors ran the code and reviewed its output.

## Licence

Data, validation outputs and documentation: CC BY 4.0 (see `LICENSE-DATA.txt`). Code: MIT (see `LICENSE-CODE.txt`).

## How to cite

Krishnappa Kumar, A.; Srithar, S. CrossSysMfg: A Synthetic Benchmark Dataset of Cross-System Manufacturing Records with Injected Faults and Ground Truth (version 1.2.0). Zenodo, 2026. https://doi.org/10.5281/zenodo.24633472

Development repository: https://github.com/ashwinkrkumar/crosssysmfg
