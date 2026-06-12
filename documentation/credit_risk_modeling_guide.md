# Credit Risk Modeling Guide — Fannie Mae Single-Family Loan Performance Data
### PD · LGD · EAD + Macro Stress Testing (20-year dataset)

> Scope: a practitioner's guide / roadmap. No code is run here — this is the plan you
> implement. Field references use the position numbers from
> `crt-file-layout-and-glossary.xlsx` (108-field SF Loan Performance layout).

---

## 0. Why 20 years matters

The full history spans **multiple complete credit cycles**, which is what makes a
*credible* risk-modeling and stress-testing exercise possible:

| Period | Regime | What it gives you |
|---|---|---|
| 2000–2006 | Benign / housing boom | Low-default baseline, prepayment behaviour |
| **2007–2012** | **Global Financial Crisis** | The defaults & realized losses that anchor LGD and the tail of PD |
| 2013–2019 | Recovery | Normal-cycle calibration |
| **2020–2021** | **COVID shock + forbearance** | Policy-driven delinquency, mass forbearance, fast cure |
| 2022–2024 | Rate shock | Prepayment collapse, affordability stress |

Without the GFC vintages, LGD and the PD tail are calibrated only to benign data and
**every stress test will understate severity**. With 20 years you can fit
*through-the-cycle* (TTC) and *point-in-time* (PIT) models and decompose the macro
sensitivity properly.

---

## 1. Data architecture & ETL pipeline

The raw data is ~1.5 GB per quarter, pipe-delimited, **no header**, loan-month panel
(one row per loan per monthly reporting period). 20 years ≈ **80 quarterly files,
hundreds of GB raw**. Do not use pandas on raw CSV.

### Recommended stack
- **DuckDB** or **Polars** (lazy) for ETL and aggregation — both stream from disk.
- **Parquet** as the storage format (columnar, compressed, partitioned).
- Optional orchestration: a simple `Makefile` or Python script per stage.

### Pipeline stages

```
STAGE 0  Acquire        download all quarterly Primary files
STAGE 1  Parse+slim     CSV -> Parquet, assign 108 column names, keep ~30 needed
STAGE 2  Partition      write Parquet partitioned by reporting_year (and/or state)
STAGE 3  Loan-level     collapse panel -> one row per loan with derived events
STAGE 4  Join macro     attach macro variables on (reporting_period, state/MSA)
STAGE 5  Modeling marts build the 3 model-ready tables (PD / LGD / EAD)
```

**Stage 1 — parse & slim.** Read pipe-delimited, no header, apply the 108-name schema,
cast types, and immediately drop to the ~30 fields you actually use (see §2). Write
Parquet. This one-time conversion turns hundreds of GB of CSV into a fraction of the
size and makes everything downstream fast.

**Stage 3 — loan-level event table.** From the monthly panel, derive per loan:
- origination attributes (static fields, taken from first observation)
- `default_flag` and `default_date` (first month meeting the default definition, §3.1)
- `prepay_flag` / `prepay_date` (Zero Balance Code `01`)
- `ead` = Current Actual UPB (12) at the default month
- realized-loss components for defaulted loans (§4)
- `censoring_date` for loans still alive at end of data

Keep **both** the monthly panel (for hazard/PD term-structure models) and the
loan-level table (for cohort models, LGD, EAD).

### Minimum field set to retain (~30 of 108)

| Purpose | Fields (position) |
|---|---|
| Keys / time | Loan Identifier(2), Monthly Reporting Period(3), Origination Date(14), First Payment Date(15) |
| Static risk drivers | Channel(4), Orig Rate(8), Orig UPB(10), Orig Term(13), LTV(20), CLTV(21), #Borrowers(22), DTI(23), Credit Score B/Co(24,25), FTHB(26), Purpose(27), Property Type(28), #Units(29), Occupancy(30), State(31), MSA(32), Amort Type(35) |
| Dynamic / event | Current UPB(12), Loan Age(16), Rem Months to Maturity(18), **Delinquency Status(40)**, Mod Flag(42), **Zero Balance Code(44)**, ZB Effective Date(45) |
| Loss / resolution | UPB at Removal(46), Foreclosure Date(52), Disposition Date(53), Foreclosure Costs(54), Preservation(55), Asset Recovery(56), Misc Holding(57), Taxes(58), Net Sales Proceeds(59), Credit Enhancement Proceeds(60), Other Foreclosure Proceeds(62), Delinquent Accrued Interest(85), **Cumulative Credit Event Net Gain/Loss(78)** |

---

## 2. Definitions you must lock down first

These choices drive everything; document them before modeling.

### 2.1 Default definition (pick and be consistent)
- **D180 / Basel default**: Delinquency Status (40) reaches `6` (180+ days past due), **OR**
- **Credit-event default**: Zero Balance Code (44) ∈ {`02` Third-Party Sale, `03` Short
  Sale, `09` Deed-in-Lieu/REO, `15` Non-Performing Note Sale, `97` D180 credit event,
  `98` Other credit event}.

Recommended: **default = first occurrence of (D180 OR a credit-event ZB code)**.
Treat `01` (Prepaid/Matured) as **prepayment** (competing risk, not default).
Treat `06` Repurchased and `96` Removal as **censoring** (drop / right-censor).

### 2.2 Performance window & seasoning
Decide observation window (e.g. first 60–120 months of life) and exclude loans with
too little seasoning at the data cut for cohort models.

### 2.3 COVID forbearance handling
2020–2021 delinquency is policy-driven. Either (a) flag forbearance months and treat
as a separate state, or (b) censor them. Do **not** silently let forbearance count as
default — it distorts both PD and cure rates. Document the choice.

---

## 3. PD — Probability of Default

### 3.1 Candidate models (build in this order)

| # | Model | Type | Output | Use it for |
|---|---|---|---|---|
| P1 | **Cohort / vintage default-rate** | Descriptive | Annual marginal default rate by vintage & risk band | Benchmarking, sanity baseline |
| P2 | **Logistic regression (discrete-time hazard)** | PIT, interpretable | Monthly default prob given survival | Regulatory baseline, transparent |
| P3 | **Survival / competing-risks (Cox, Fine-Gray)** | Time-to-event | Hazard with prepayment as competing risk | Lifetime PD term structure (IFRS9/CECL) |
| P4 | **Gradient boosting (XGBoost/LightGBM)** | PIT, ML | Monthly default prob, high accuracy | Challenger / benchmark for P2 |
| P5 | **Discrete-time survival ML** | PIT, ML | Hazard curve | Production challenger |

> **Primary recommendation: P2 (discrete-time hazard logit)** as the champion —
> one row = one loan-month, target = "defaults this month given alive". It naturally
> produces a **PD term structure** (lifetime curves) and plugs straight into macro
> stress testing. Use P4 as the challenger.

### 3.2 PD pipeline

```
1. Build loan-month panel (Stage 1–2 output), restricted to "alive" loan-months.
2. Create target: default_this_month ∈ {0,1} per §2.1.
3. Construct features:
     - Static: FICO, LTV, CLTV, DTI, purpose, occupancy, channel, property type, units.
     - Time axes: loan_age (seasoning) + spline/dummies; calendar period (vintage).
     - Time-varying: mark-to-market LTV  = current UPB / (orig value * HPI_now/HPI_orig),
       current note rate vs prevailing market rate (refi incentive),
       delinquency transition state.
     - Macro (joined): unemployment (national+state), HPI growth, rates, GDP.
4. Train/validation split BY TIME (out-of-time), not random — e.g. train <=2017,
   validate 2018-2020, test 2021+. Also hold out vintages for out-of-sample.
5. Fit champion (P2 logit) + challenger (P4 GBM).
6. Calibrate probabilities (Platt / isotonic) so predicted PD ~ observed default rate.
7. Produce lifetime PD term structure per loan (cumulative survival curve).
8. Validate: AUC/KS (rank), calibration plots, PSI stability, by-vintage backtest.
```

### 3.3 Key modeling notes
- **Mark-to-market LTV is the single strongest dynamic driver.** Build it from current
  UPB + an external HPI indexed to the property's state/MSA and origination quarter.
- Model **prepayment explicitly** (competing risk) — ignoring it biases lifetime PD.
- Add **loan age** (the seasoning hump: defaults peak ~3–5 years) and **vintage**
  effects; the macro variables then explain the residual calendar-time variation.

---

## 4. LGD — Loss Given Default

Only estimable on **defaulted, resolved** loans. The 20-year window is essential here:
most resolved losses come from GFC vintages.

### 4.1 Loss computation (per defaulted loan)

```
Costs    = Foreclosure(54) + Preservation(55) + AssetRecovery(56)
           + MiscHolding(57) + Taxes(58) + DelinquentAccruedInterest(85)
Proceeds = NetSalesProceeds(59) + CreditEnhancementProceeds(60) + OtherProceeds(62)
Exposure = UPB at Removal(46)   (≈ EAD)

Loss = Exposure + Costs - Proceeds
LGD  = Loss / Exposure          (floor at 0, cap at ~1.x; can be negative-> set 0)
```

> Cross-check against the pre-computed **Cumulative Credit Event Net Gain/Loss (78)**.
> If they disagree materially, investigate before trusting either.

Expect a **bimodal LGD**: a spike near 0 (cured / MI-covered / strong proceeds) and a
heavy cluster at high severity. Model accordingly.

### 4.2 Candidate models

| # | Model | Why |
|---|---|---|
| L1 | **Empirical LGD tables** by state × LTV-band × vintage | Baseline, transparent |
| L2 | **Two-stage: cure model + severity model** | Stage A: logit P(loss>0 / no-cure). Stage B: regression of severity given loss. Handles the zero-spike — **recommended** |
| L3 | **Fractional response / Beta regression** | LGD bounded in [0,1] directly |
| L4 | **Tobit** | Censoring at 0 |
| L5 | **GBM / random forest on LGD** | ML challenger, captures interactions |

### 4.3 LGD drivers
- **Mark-to-market LTV at default** (collateral coverage — dominant).
- **State** → judicial vs non-judicial foreclosure drives time-to-liquidation & cost.
- Loan size, property type, occupancy, vintage, time-in-default.
- **Macro at resolution**: HPI path between default and disposition (sale proceeds).

### 4.4 LGD pipeline
```
1. Filter loan-level table to defaulted AND resolved loans (disposition date present).
2. Compute Loss / LGD per §4.1; winsorize outliers; flag MI-covered.
3. EDA: LGD distribution, by-state, by-vintage, vs MtM-LTV.
4. Fit L2 (two-stage) champion + L5 (GBM) challenger.
5. Link LGD to macro (HPI, unemployment) for downside / stressed LGD.
6. Validate out-of-time; check GFC vs benign-period severities separately.
7. Produce a "downturn LGD" (regulatory) = LGD conditioned on stressed HPI.
```

> **Caveat:** loans defaulting recently are **unresolved** (right-censored) — exclude or
> model resolution time separately, else you bias LGD downward.

---

## 5. EAD — Exposure at Default

For amortizing fixed-rate mortgages this is the **simplest** of the three. No revolving
credit / CCF complexity.

### 5.1 Candidate models

| # | Model | Notes |
|---|---|---|
| E1 | **EAD = Current Actual UPB (12) at default month** | Direct, accurate for most loans |
| E2 | **Amortization-schedule projection** | Project UPB to default using rate/term — for forward-looking EAD of still-alive loans |
| E3 | **UPB + arrears adjustment** | Add unpaid accrued interest/escrow (delinquent loans stop amortizing & accrue arrears) — closest to true exposure |

> **Recommendation:** E1 for the historical model build; **E3** for production economic
> loss (it captures the arrears that inflate exposure on delinquent loans). E2 is needed
> only to project EAD for loans that haven't defaulted yet (stress-test forward path).

### 5.2 EAD pipeline
```
1. For each defaulted loan, take Current UPB(12) at default month -> EAD_base.
2. Add Delinquent Accrued Interest(85) + escrow advances -> EAD_adjusted (E3).
3. For forward-looking stress: amortize each alive loan's UPB along its schedule
   to the projected default month (E2).
4. Validate EAD_base vs UPB at Removal(46) — they should be close.
```

---

## 6. Macro variables & stress testing

The dataset contains **no macro variables** — you supply them and join on
`Monthly Reporting Period (3)` + `State(31)/MSA(32)`.

### 6.1 Variables to pull (all free)
| Variable | Source | Drives |
|---|---|---|
| Unemployment rate (national + state) | BLS | PD |
| **Home Price Index (state/MSA)** | FHFA / Case-Shiller | **MtM-LTV → PD & LGD** |
| Mortgage rate / Treasury yields | Freddie PMMS, FRED | Prepayment, affordability |
| Real GDP growth | BEA / FRED | PD (systemic) |
| (optional) DTI-relevant income, CPI | BEA / BLS | Affordability |

### 6.2 Scenarios
Use the **Federal Reserve CCAR / DFAST** scenarios (published yearly, free):
**Baseline, Adverse, Severely Adverse** — each a 9-quarter (or longer) path for
unemployment, HPI, rates, GDP. Optionally add your own custom shocks.

### 6.3 Stress-testing engine
```
1. Estimate macro sensitivity: regress the PD model's calendar/time effect (and LGD)
   on the macro variables -> macro-to-risk transfer functions.
2. For each scenario, feed the macro path into:
       PD(t)  = f(loan features, MtM-LTV(scenario HPI), unemployment(scenario), ...)
       LGD(t) = g(MtM-LTV(scenario HPI), state, ...)
       EAD(t) = amortized UPB path
3. Expected Loss path:   EL(t) = PD(t) * LGD(t) * EAD(t)   (per loan, then aggregate)
4. Lifetime / cumulative loss = sum over horizon of survival-weighted EL.
5. Report EL and loss rate per scenario; compare Baseline vs Severely Adverse.
```

This is also directly reusable for **IFRS 9 ECL** (probability-weighted scenarios,
lifetime vs 12-month) and **CECL** (lifetime expected loss).

---

## 7. Validation, governance & reproducibility

- **Out-of-time validation** everywhere (split by calendar date, not random rows).
- **Out-of-sample by vintage** (hold out whole origination cohorts).
- Discrimination: **AUC, KS, Gini**. Calibration: **observed vs predicted**, Brier.
- Stability: **PSI / CSI** across time.
- **Backtest** stressed predictions against the actual GFC and COVID outcomes — your
  Severely Adverse scenario should roughly reproduce 2008–2010 losses.
- **Benchmark** champion (logit) vs challenger (GBM) and document why champion chosen.
- Version data snapshots, feature definitions, and model artifacts.

---

## 8. Suggested build order (end-to-end roadmap)

```
Phase 0  ETL: all CSV -> slim partitioned Parquet (panel + loan-level tables)
Phase 1  Definitions: lock default, prepay, censoring, forbearance handling
Phase 2  EAD model (E1/E3)            <- quickest win
Phase 3  PD champion: discrete-time hazard logit (P2) + GBM challenger (P4)
Phase 4  Macro join + PD term structure with macro sensitivity
Phase 5  LGD: two-stage (L2) on pooled defaults incl. GFC vintages + GBM (L5)
Phase 6  Stress engine: PD*LGD*EAD under CCAR Baseline/Adverse/Severe
Phase 7  Validation, backtest vs GFC/COVID, documentation
Phase 8  (optional) IFRS9 ECL / CECL packaging, scenario probability weighting
```

---

## 9. Pitfalls checklist

- [ ] Don't load raw CSV in pandas — Parquet + DuckDB/Polars.
- [ ] Right-censoring: recent defaults are **unresolved** → bias LGD if included.
- [ ] Competing risk: model **prepayment**, don't treat it as censoring-only for PD.
- [ ] COVID forbearance: handle explicitly, don't let it pollute default rates.
- [ ] Always split **by time**, never random — credit risk is non-stationary.
- [ ] Build **mark-to-market LTV** — static origination LTV alone is weak.
- [ ] Calibrate PD probabilities; ranking ≠ calibrated probability.
- [ ] Reconcile your computed Loss vs field (78) before trusting LGD.
- [ ] Keep GFC vintages — they carry the tail your stress test depends on.
```
