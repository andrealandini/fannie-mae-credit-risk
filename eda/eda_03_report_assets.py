"""Stage 3 — build every table, figure and number used by report/eda_report.tex.

Consumes the Stage 1/2 outputs in output/ and writes:

  output/tables/*.tex      booktabs/longtable fragments, \\input{} by the report
  output/tables/stats_macros.tex  \\newcommand macros for numbers quoted in prose
  output/figures/*.pdf     figures (also .png for quick viewing)
  output/stats.json        the same headline numbers, machine-readable
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import schema

plt.rcParams.update({
    "figure.dpi": 110, "savefig.bbox": "tight", "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False,
})
C = plt.get_cmap("tab10").colors

OUT, TAB, FIG = config.OUTPUT_DIR, config.TABLES_DIR, config.FIGURES_DIR

DLQ_LABELS = {
    "00": "Current", "01": "30--59 days", "02": "60--89 days",
    "03": "90--119 days", "04": "120--149 days", "05": "150--179 days",
    "XX": "Unknown / REO",
}
OUTCOME_LABELS = ["prepaid", "active", "credit_event", "repurchased",
                  "reperforming_sale", "removed"]


# --------------------------------------------------------------- tex helpers
def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("~", r"\textasciitilde{}")]:
        s = s.replace(a, b)
    return s


def num(x, dec=0):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:,.{dec}f}"


def write_tex(name, body):
    (TAB / name).write_text(body)
    print(f"wrote tables/{name}")


def tabular(cols, header, rows, caption=None):
    lines = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def main():
    inv = pd.read_csv(OUT / "inventory.csv")
    inv_meta = json.loads((OUT / "inventory_meta.json").read_text())
    prof = pd.read_csv(OUT / "field_profile.csv")
    vc = json.loads((OUT / "value_counts.json").read_text())
    pmeta = json.loads((OUT / "profile_meta.json").read_text())
    loans = pd.read_parquet(OUT / "loans.parquet")
    lpf = pd.read_csv(OUT / "loans_per_file.csv")
    dlq_age = pd.read_csv(OUT / "panel_dlq_by_age.csv")
    dlq_per = pd.read_csv(OUT / "panel_dlq_by_period.csv")

    lpf["vintage_year"] = lpf["vintage"].str[:4].astype(int)
    stats = {}

    # =============================== TABLES ================================
    # ---- inventory by acquisition year ----
    inv["year"] = inv["quarter"].str[:4].astype(int)
    est_loans_y = lpf.groupby("vintage_year")["est_loans_m"].sum()
    g = inv.groupby("year").agg(files=("quarter", "size"), gb=("size_gb", "sum"),
                                rows=("est_rows_m", "sum"))
    rows = [[str(y), str(r.files), num(r.gb, 1), num(r.rows, 0),
             num(est_loans_y.get(y), 2)] for y, r in g.iterrows()]
    rows.append([r"\textbf{Total}", rf"\textbf{{{g.files.sum()}}}",
                 rf"\textbf{{{num(g.gb.sum(), 0)}}}",
                 rf"\textbf{{{num(g.rows.sum(), 0)}}}",
                 rf"\textbf{{{num(est_loans_y.sum(), 1)}}}"])
    write_tex("tab_inventory_year.tex", tabular(
        "lrrrr",
        ["Vintage year", "Files", "Size (GB)", r"Rows (M, est.)", r"Loans (M, est.)"],
        rows))

    # ---- full inventory (appendix, longtable) ----
    lt = [r"\begin{longtable}{lrrrll}",
          r"\caption{Per-file inventory of the 104 quarterly acquisition files."
          r" Row counts are estimated from file size and mean sampled line"
          r" length; reporting-period ranges are read from the file head and"
          r" tail.}\label{tab:inventory-full}\\",
          r"\toprule",
          r"Quarter & Size (GB) & Rows (M, est.) & Loans (k, est.) & First period & Last period \\",
          r"\midrule\endfirsthead",
          r"\toprule",
          r"Quarter & Size (GB) & Rows (M, est.) & Loans (k, est.) & First period & Last period \\",
          r"\midrule\endhead", r"\bottomrule\endfoot"]
    el = lpf.set_index("vintage")["est_loans_m"]
    for _, r in inv.iterrows():
        per = lambda p: f"{p // 100}-{p % 100:02d}"
        lt.append(f"{r.quarter} & {num(r.size_gb,2)} & {num(r.est_rows_m,1)} & "
                  f"{num(el.get(r.quarter, np.nan)*1e3, 0)} & "
                  f"{per(int(r.first_period))} & {per(int(r.last_period))} \\\\")
    lt.append(r"\end{longtable}")
    write_tex("tab_inventory_full.tex", "\n".join(lt) + "\n")

    # ---- schema / field profile (longtable, the centerpiece) ----
    lt = [r"\begin{longtable}{rlllrrl}",
          r"\caption{Profile of all 113 raw fields, measured on the pooled"
          r" sample. \emph{Miss.} is the share of empty values across sampled"
          r" loan-months; \emph{Dist.} the number of distinct values observed."
          r" Fields marked $\dagger$ are not disclosed in the SF Loan"
          r" Performance dataset and are 100\% empty placeholder columns."
          r" For numeric and date fields the range column shows observed"
          r" min--max, otherwise an example value.}\label{tab:schema}\\",
          r"\toprule",
          r"\# & Column & Field name & Type & Miss.\,\% & Dist. & Range / example \\",
          r"\midrule\endfirsthead",
          r"\toprule",
          r"\# & Column & Field name & Type & Miss.\,\% & Dist. & Range / example \\",
          r"\midrule\endhead", r"\bottomrule\endfoot"]
    for _, r in prof.iterrows():
        dt = r["dtype"]
        if not r.in_sf:
            rng = "--"
        elif dt in ("int", "float") and pd.notna(r["min"]):
            dec = 2 if dt == "float" else 0
            rng = f"{num(r['min'], dec)} -- {num(r['max'], dec)}"
        elif dt == "date_mmyyyy" and pd.notna(r["min"]):
            f = lambda v: f"{int(v) // 100}-{int(v) % 100:02d}"
            rng = f"{f(r['min'])} -- {f(r['max'])}"
        else:
            ex = str(r.example) if pd.notna(r.example) else ""
            rng = rf"\texttt{{{esc(ex[:22])}}}" if ex else "--"
        name = esc(r["name"])
        if len(name) > 42:
            name = name[:40] + r"\dots"
        dag = "" if r.in_sf else r"$\dagger$"
        dist = esc(r.n_distinct) if r.missing_pct < 100 else "--"
        miss = "100" if r.missing_pct == 100 else f"{min(r.missing_pct, 99.9):.1f}"
        lt.append(rf"{r.pos} & \texttt{{{esc(r.column)}}}{dag} & {name} & "
                  rf"{dt.replace('_mmyyyy', '')} & {miss} & "
                  rf"{dist} & {rng} \\")
    lt.append(r"\end{longtable}")
    write_tex("tab_schema.tex", "\n".join(lt) + "\n")

    # ---- numeric summary on the loan-level table ----
    fields = [
        ("borrower_credit_score", "Borrower credit score", 0),
        ("oltv", "Original LTV (\\%)", 0),
        ("ocltv", "Original CLTV (\\%)", 0),
        ("dti", "DTI (\\%)", 0),
        ("orig_rate", "Original note rate (\\%)", 2),
        ("orig_upb", "Original UPB (\\$)", 0),
        ("orig_term", "Original term (months)", 0),
        ("mi_pct", "MI coverage (\\%)", 0),
        ("n_obs", "Observations per loan", 1),
        ("max_dlq", "Lifetime max delinquency", 1),
    ]
    rows = []
    for col, label, d in fields:
        v = loans[col].dropna().astype(float)
        q = v.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
        rows.append([label, num(len(v)), num(v.mean(), d if d else 1),
                     num(v.std(), d if d else 1)] +
                    [num(q[p], d) for p in (0.01, 0.25, 0.5, 0.75, 0.99)])
    write_tex("tab_numeric_summary.tex", tabular(
        "lrrrrrrrr",
        ["Field", "N", "Mean", "Std", "P1", "P25", "Median", "P75", "P99"],
        rows))

    # ---- categorical origination fields (loan level) ----
    cat_fields = ["channel", "loan_purpose", "property_type", "occupancy",
                  "first_time_buyer", "amort_type", "num_units", "mi_type",
                  "high_balance_flag"]
    rows = []
    for c in cat_fields:
        f = schema.BY_SHORT[c]
        share = loans[c].value_counts(normalize=True, dropna=False)
        first = True
        for val, s in share.items():
            if s < 0.0005:
                continue
            if pd.isna(val):
                code, meaning = "(blank)", "Not disclosed / not applicable"
            elif c == "num_units":
                code, meaning = str(int(val)), ""
            else:
                code, meaning = str(val), f["enum"].get(str(val), "")
            rows.append([rf"\texttt{{{esc(c)}}}" if first else "",
                         rf"\texttt{{{esc(code)}}}", esc(meaning),
                         f"{100 * s:.1f}"])
            first = False
    write_tex("tab_categorical.tex", tabular(
        "lllr", ["Field", "Code", "Meaning", r"Share of loans (\%)"], rows))

    # ---- top sellers (loan level) / servicers (loan-month level) ----
    rows = []
    seller = loans["seller_name"].fillna("(blank)").value_counts(normalize=True)
    for i, (val, s) in enumerate(seller.head(8).items()):
        rows.append(["Seller" if i == 0 else "", esc(val[:40]), f"{100 * s:.1f}"])
    serv = pd.Series(vc["servicer_name"]).astype(float)
    serv = (serv / serv.sum()).sort_values(ascending=False)
    for i, (val, s) in enumerate(serv.head(8).items()):
        rows.append(["Servicer" if i == 0 else "", esc(val[:40]), f"{100 * s:.1f}"])
    write_tex("tab_sellers.tex", tabular(
        "llr", ["Role", "Name", r"Share (\%)"], rows))

    # ---- delinquency status (row level) and ZB codes (loan level) ----
    dlq = pd.Series(vc["dlq_status"]).astype(float)
    dlq_share = dlq / dlq.sum() * 100
    rows = []
    for code, s in dlq_share.sort_values(ascending=False).head(10).items():
        key = code.zfill(2)
        lab = DLQ_LABELS.get(
            key, f"{int(code) * 30}+ days" if code.isdigit() else "")
        rows.append([rf"\texttt{{{esc(code)}}}", lab, f"{s:.2f}"])
    write_tex("tab_dlq_status.tex", tabular(
        "llr", ["Code", "Meaning", r"Share of loan-months (\%)"], rows))

    zb_enum = schema.BY_SHORT["zb_code"]["enum"]
    zb = loans["zb_code"].fillna("(blank)").value_counts()
    rows = []
    from eda_02_profile import ZB_OUTCOME
    for code, n in zb.items():
        mean = "Loan still active" if code == "(blank)" else zb_enum.get(code.zfill(2), "")
        out = "active" if code == "(blank)" else ZB_OUTCOME.get(code.zfill(2), "")
        rows.append([rf"\texttt{{{esc(code)}}}", esc(mean),
                     esc(out.replace("_", " ")), num(n), f"{100 * n / len(loans):.2f}"])
    write_tex("tab_zb_codes.tex", tabular(
        "lllrr", ["Code", "Meaning", "Outcome class", "Loans", r"Share (\%)"], rows))

    # ---- outcomes & credit profile by vintage year ----
    loans["outcome3"] = loans["outcome"].astype(str).replace(
        {"repurchased": "other", "reperforming_sale": "other", "removed": "other"})
    by = loans.groupby("vintage_year")
    out_share = (loans.pivot_table(index="vintage_year", columns="outcome3",
                                   values="loan_id", aggfunc="size", fill_value=0))
    out_share = out_share.div(out_share.sum(axis=1), axis=0) * 100
    perf = pd.DataFrame({
        "loans": by.size(),
        "est_m": est_loans_y,
        "prepaid": out_share["prepaid"], "active": out_share["active"],
        "credit": out_share["credit_event"], "other": out_share["other"],
        "d90": by["ever_d90"].mean() * 100,
        "dflt": by["default_flag"].mean() * 100,
    })
    rows = [[str(y), num(r.loans), num(r.est_m, 2), num(r.prepaid, 1),
             num(r.active, 1), num(r.credit, 2), num(r.other, 2),
             num(r.d90, 2), num(r.dflt, 2)] for y, r in perf.iterrows()]
    write_tex("tab_outcomes_vintage.tex", tabular(
        "lrrrrrrrr",
        ["Vintage", "Sampled", "Est.\\,M", r"Prepaid\,\%", r"Active\,\%",
         r"Credit ev.\,\%", r"Other\,\%", r"Ever D90\,\%", r"Default\,\%"],
        rows))

    cred = by.agg(fico=("borrower_credit_score", "mean"), oltv=("oltv", "mean"),
                  cltv=("ocltv", "mean"), dti=("dti", "mean"),
                  rate=("orig_rate", "mean"), upb=("orig_upb", "mean"),
                  fthb=("first_time_buyer", lambda s: (s == "Y").mean() * 100))
    rows = [[str(y), num(r.fico), num(r.oltv, 1), num(r.cltv, 1), num(r.dti, 1),
             num(r.rate, 2), num(r.upb / 1e3, 0), num(r.fthb, 1)]
            for y, r in cred.iterrows()]
    write_tex("tab_credit_vintage.tex", tabular(
        "lrrrrrrr",
        ["Vintage", "FICO", "LTV", "CLTV", "DTI", r"Rate\,\%", r"UPB (\$k)",
         r"FTHB\,\%"], rows))

    # ---- geography ----
    st = loans.groupby("state").agg(
        n=("loan_id", "size"), d90=("ever_d90", "mean"),
        dflt=("default_flag", "mean"), fico=("borrower_credit_score", "mean"),
        upb=("orig_upb", "mean")).sort_values("n", ascending=False)
    rows = [[esc(s), f"{100 * r.n / len(loans):.1f}", num(r.upb / 1e3),
             num(r.fico), f"{100 * r.d90:.2f}", f"{100 * r.dflt:.2f}"]
            for s, r in st.head(15).iterrows()]
    write_tex("tab_states.tex", tabular(
        "lrrrrr",
        ["State", r"Share\,\%", r"Mean UPB (\$k)", "Mean FICO",
         r"Ever D90\,\%", r"Default\,\%"], rows))

    # =============================== FIGURES ===============================
    # F1: acquisition volume + note rate by vintage
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(est_loans_y.index, est_loans_y.values, color=C[0], alpha=0.75,
           label="Loans acquired (est., M)")
    ax.set_ylabel("Loans acquired (millions, est.)")
    ax.set_xlabel("Acquisition vintage year")
    ax2 = ax.twinx()
    rate = loans.groupby("vintage_year")["orig_rate"].mean()
    ax2.plot(rate.index, rate.values, color=C[3], lw=2, label="Mean note rate")
    ax2.set_ylabel("Mean original note rate (%)", color=C[3])
    ax2.tick_params(axis="y", colors=C[3])
    ax2.grid(False); ax2.spines.right.set_visible(True)
    savefig(fig, "fig_volume")

    # F2: credit profile distributions
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.0), layout="constrained")
    for ax, (col, lab, rng) in zip(axes.flat, [
            ("borrower_credit_score", "Borrower credit score", (550, 850)),
            ("oltv", "Original LTV (%)", (0, 110)),
            ("dti", "DTI (%)", (0, 65)),
            ("orig_upb", "Original UPB ($k)", (0, 900))]):
        v = loans[col].dropna().astype(float)
        if col == "orig_upb":
            v = v / 1e3
        ax.hist(v, bins=60, range=rng, color=C[0])
        ax.set_xlabel(lab); ax.set_yticks([])
        ax.axvline(v.median(), color=C[3], lw=1.2, ls="--")
        ax.text(0.98, 0.92, f"median {v.median():,.0f}", transform=ax.transAxes,
                ha="right", fontsize=8, color=C[3])
    savefig(fig, "fig_credit_profile")

    # F3: outcome composition by vintage
    fig, ax = plt.subplots(figsize=(7, 3))
    bottom = np.zeros(len(out_share))
    for k, lab, col in [("prepaid", "Prepaid", C[0]), ("active", "Active", C[2]),
                        ("credit_event", "Credit event", C[3]),
                        ("other", "Other removal", C[7])]:
        ax.bar(out_share.index, out_share[k], bottom=bottom, color=col, label=lab)
        bottom += out_share[k].values
    ax.set_xlabel("Acquisition vintage year"); ax.set_ylabel("Share of loans (%)")
    ax.legend(ncol=4, fontsize=8, loc="lower left")
    ax.set_ylim(0, 100)
    savefig(fig, "fig_outcomes_vintage")

    # F4: default / D90 by vintage
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(perf.index, perf.d90, "-o", ms=3, color=C[0], label="Ever 90+ days delinquent")
    ax.plot(perf.index, perf.dflt, "-o", ms=3, color=C[3],
            label="Default (D180 or credit-event ZB)")
    ax.plot(perf.index, perf.credit, "-o", ms=3, color=C[1], label="Credit-event removal")
    ax.set_xlabel("Acquisition vintage year"); ax.set_ylabel("Share of loans (%)")
    ax.legend(fontsize=8)
    savefig(fig, "fig_default_vintage")

    # F5: seasoning curves by vintage era
    eras = [(2000, 2004), (2005, 2008), (2009, 2014), (2015, 2019), (2020, 2025)]
    fig, ax = plt.subplots(figsize=(7, 3))
    d = dlq_age[dlq_age.loan_age.between(0, 180)]
    d = d.assign(serious=d.dlq_bucket.isin(["90-179d", "180d+"]))
    for (a, b), col in zip(eras, C):
        e = d[d.vintage_year.between(a, b)]
        tot = e.groupby("loan_age")["rows"].sum()
        tot = tot[tot >= 10_000]  # mask thin denominators at the age frontier
        ser = e[e.serious].groupby("loan_age")["rows"].sum().reindex(tot.index, fill_value=0)
        curve = (ser / tot * 100).rolling(3, center=True).mean()
        ax.plot(curve.index, curve.values, color=col, lw=1.6, label=f"{a}--{b}")
    ax.set_xlabel("Loan age (months)")
    ax.set_ylabel("Share of active loans 90+ days\ndelinquent (%)")
    ax.legend(title="Vintage era", fontsize=8)
    savefig(fig, "fig_seasoning")

    # F6: serious delinquency through calendar time
    piv = dlq_per.pivot_table(index="report_period", columns="dlq_bucket",
                              values="rows", aggfunc="sum", fill_value=0)
    x = pd.to_datetime(piv.index.astype(int).astype(str), format="%Y%m")
    serious = piv[["90-179d", "180d+"]].sum(axis=1) / piv.sum(axis=1) * 100
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(x, serious.values, color=C[3], lw=1.5)
    for a, b, lab in [("2008-01", "2012-12", "GFC"), ("2020-04", "2021-09", "COVID-19")]:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="grey", alpha=0.18)
        ax.text(pd.Timestamp(a), ax.get_ylim()[1] * 0.95, f" {lab}", fontsize=8,
                va="top")
    ax.set_xlabel("Reporting period")
    ax.set_ylabel("Share of active loans 90+ days\ndelinquent (%)")
    savefig(fig, "fig_dlq_timeseries")

    # F7: missingness profile
    fig, ax = plt.subplots(figsize=(7, 3))
    colors = [C[3] if not s else C[0] for s in prof.in_sf]
    ax.bar(prof.pos, prof.missing_pct, color=colors, width=0.9)
    ax.set_xlabel("Field position (1--113)")
    ax.set_ylabel("Missing (% of loan-months)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C[0], label="Disclosed in SF dataset"),
                       Patch(color=C[3], label="Placeholder (not in SF)")],
              fontsize=8, loc="lower right")
    savefig(fig, "fig_missingness")

    # F8: default rate by FICO x LTV
    fico_b = pd.cut(loans.borrower_credit_score,
                    [300, 620, 660, 700, 740, 780, 850],
                    labels=["<620", "620-659", "660-699", "700-739", "740-779", "780+"])
    ltv_b = pd.cut(loans.oltv, [0, 60, 70, 80, 90, 97],
                   labels=["<=60", "61-70", "71-80", "81-90", "91-97"])
    piv = loans.pivot_table(index=fico_b, columns=ltv_b, values="default_flag",
                            aggfunc="mean", observed=True) * 100
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    im = ax.imshow(piv.values, cmap="Reds", aspect="auto")
    ax.set_xticks(range(len(piv.columns)), piv.columns)
    ax.set_yticks(range(len(piv.index)), piv.index)
    ax.set_xlabel("Original LTV band (%)"); ax.set_ylabel("Credit score band")
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > np.nanmax(piv.values) * 0.6 else "black")
    fig.colorbar(im, label="Default rate (%)")
    savefig(fig, "fig_fico_ltv")

    # =============================== MACROS ================================
    qc = pmeta["quality_checks"]
    stats = dict(
        TotalFiles=num(inv_meta["n_files"]),
        TotalTB=num(inv_meta["total_gb"] / 1000, 2),
        EstRowsB=num(inv_meta["est_total_rows_m"] / 1000, 2),
        EstLoansM=num(pmeta["est_total_loans_m"], 0),
        FirstVintage="2000Q1", LastVintage="2025Q4",
        LastPeriod="December 2025",
        SampleMB=num(pmeta["sample_mb_per_file"]),
        RowsSampledM=num(pmeta["rows_sampled"] / 1e6, 1),
        LoansSampled=num(pmeta["loans_sampled"]),
        SampleSharePct=num(pmeta["sample_share_pct"], 2),
        MeanObsPerLoan=num(pmeta["mean_obs_per_loan"], 1),
        UpbMaskPct=num(qc["curr_upb_zero_share_age_le5"] * 100, 1),
        ParseFailures=num(qc["numeric_parse_failures"]),
        PrepaidPct=num(100 * (loans.outcome == "prepaid").mean(), 1),
        ActivePct=num(100 * (loans.outcome == "active").mean(), 1),
        CreditEventPct=num(100 * (loans.outcome == "credit_event").mean(), 2),
        DefaultPct=num(100 * loans.default_flag.mean(), 2),
        EverDNinetyPct=num(100 * loans.ever_d90.mean(), 2),
        ModifiedPct=num(100 * (loans.mod_flag == "Y").mean(), 2),
        PeakVintage=str(perf.dflt.idxmax()),
        PeakVintageDefaultPct=num(perf.dflt.max(), 1),
        PeakDlqPct=num(serious.max(), 1),
        PeakDlqPeriod=pd.to_datetime(str(int(serious.idxmax())), format="%Y%m")
                        .strftime("%B %Y"),
        CovidPeakPct=num(serious.loc[202000:202200].max(), 1),
        MedianFICO=num(loans.borrower_credit_score.median()),
        MedianOLTV=num(loans.oltv.median()),
        MedianDTI=num(loans.dti.median()),
        MedianUPBk=num(loans.orig_upb.median() / 1e3),
        FRMPct=num(100 * (loans.amort_type == "FRM").mean(), 1),
        TopStatePct=num(100 * st.n.iloc[0] / len(loans), 1),
        TopState=st.index[0],
        OtherSellerPct=num(100 * (loans.seller_name == "Other").mean(), 1),
    )
    with open(TAB / "stats_macros.tex", "w") as fh:
        fh.write("% AUTO-GENERATED by eda_03_report_assets.py — numbers quoted in prose\n")
        for k, v in stats.items():
            fh.write(f"\\newcommand{{\\Stat{k}}}{{{v}}}\n")
    with open(OUT / "stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    print("wrote tables/stats_macros.tex and stats.json")


if __name__ == "__main__":
    main()
