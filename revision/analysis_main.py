# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Analyses on the baseline predictions (no perturbation):

  A. statistics: per-subject, per-joint-group, left vs right, median/IQR,
     subject-cluster bootstrap CIs, paired tests across trials
  B. error by gait phase and drift per metre walked
  C. gait parameters re-check: robust cadence, stance/swing durations,
     stride length, Bland-Altman per parameter

Usage: .venv/bin/python -m revision.analysis_main
Writes analysis_main.md and .json to revision.common.OUT (runs/revision3d_leg by default)
"""

import json

import numpy as np
from scipy import stats
from scipy.signal import butter, filtfilt, find_peaks

from revision.common import OUT, build_trials, metrics, frame_errors, fmt_table

METHODS = {
    "analytical": "Analytical",
    "tcn_released": "TCN Lite (released)",
    "trans_released": "Transformer (released)",
}
FS = 100.0
rng = np.random.default_rng(0)


def lp(x, fc=6.0, order=4):
    b, a = butter(order, fc / (FS / 2))
    return filtfilt(b, a, x, axis=0)


def common_mask(t):
    m = np.ones(len(t["gt"]), dtype=bool)
    for k in METHODS:
        m &= t["valid"][k]
    return m


# ───────────────────────────── A. statistics ─────────────────────────────
def section_stats(trials, md, res):
    md.append("## A. Statistics\n")
    # A1 global metrics incl. untrimmed
    rows = []
    for k, name in METHODS.items():
        m = metrics(trials, k)
        rows.append({"Method": name, **{c: m[c] for c in ["MPJPE", "MPJPE_untrimmed", "MAE", "RMSE", "RelMPJPE"]}, "frames": m["frames"]})
    res["global"] = rows
    md.append("### A1. Global metrics (P95-trimmed as in the paper, and untrimmed)\n")
    md.append(fmt_table(rows, ["Method", "MPJPE", "MPJPE_untrimmed", "MAE", "RMSE", "RelMPJPE", "frames"]))

    # A2 frame-error distribution: mean, median, IQR, P95 (common frames, untrimmed)
    rows = []
    for k, name in METHODS.items():
        e = np.concatenate([frame_errors_common(t, k).mean(1) for t in trials])
        q1, med, q3, p95 = np.percentile(e, [25, 50, 75, 95])
        rows.append({"Method": name, "mean": e.mean(), "median": med, "IQR": f"{q1:.3f}–{q3:.3f}", "P95": p95, "max": e.max()})
    md.append("\n### A2. Distribution of per-frame mean joint error (m), common frames, untrimmed\n")
    md.append(fmt_table(rows, ["Method", "mean", "median", "IQR", "P95", "max"]))
    res["distribution"] = rows

    # A3 per joint group and side (untrimmed mean, and median)
    groups = {"Hip": [0, 1], "Knee": [2, 3], "Ankle": [4, 5], "Right leg": [0, 2, 4], "Left leg": [1, 3, 5]}
    rows = []
    for k, name in METHODS.items():
        E = np.concatenate([frame_errors_common(t, k) for t in trials])
        r = {"Method": name}
        for g, idx in groups.items():
            r[g] = f"{E[:, idx].mean()*100:.1f} ({np.median(E[:, idx])*100:.1f})"
        rows.append(r)
    md.append("\n### A3. Error by joint group and side, cm: mean (median), common frames, untrimmed\n")
    md.append(fmt_table(rows, ["Method"] + list(groups)))
    res["joint_groups"] = rows

    # Left vs right paired test per trial
    md.append("\nLeft vs right (per-trial mean error, paired Wilcoxon over 20 trials):\n")
    for k, name in METHODS.items():
        r_ = [frame_errors_common(t, k)[:, [0, 2, 4]].mean() for t in trials]
        l_ = [frame_errors_common(t, k)[:, [1, 3, 5]].mean() for t in trials]
        p = stats.wilcoxon(r_, l_).pvalue
        md.append(f"- {name}: right {np.mean(r_)*100:.1f} cm, left {np.mean(l_)*100:.1f} cm, p = {p:.3f}")
    # camera side: the near leg is the one facing the camera
    md.append("\nNear-camera vs far leg (direction R → right leg faces the camera, per dataset README):\n")
    for k, name in METHODS.items():
        near, far = [], []
        for t in trials:
            E = frame_errors_common(t, k)
            n_idx, f_idx = ([0, 2, 4], [1, 3, 5]) if t["direction"] == "R" else ([1, 3, 5], [0, 2, 4])
            near.append(E[:, n_idx].mean())
            far.append(E[:, f_idx].mean())
        p = stats.wilcoxon(near, far).pvalue
        md.append(f"- {name}: near {np.mean(near)*100:.1f} cm, far {np.mean(far)*100:.1f} cm, p = {p:.3f}")

    # A4 per subject
    subs = sorted({t["subject"] for t in trials}, key=int)
    rows = []
    per_subj = {}
    for s in subs:
        r = {"Subject": s}
        for k in METHODS:
            ts = [t for t in trials if t["subject"] == s]
            v = np.mean([frame_errors_common(t, k).mean() for t in ts])
            r[k] = v
            per_subj.setdefault(k, []).append(v)
        rows.append(r)
    cols = list(rows[0].keys())
    md.append("\n### A4. Per-subject mean error (m), 4 trials each, common frames, untrimmed\n")
    md.append(fmt_table(rows, cols))
    res["per_subject"] = rows

    # A5 per trial: paired tests vs analytical, win counts
    md.append("\n### A5. Paired comparisons with the analytical pipeline (per-trial mean error, 20 trials)\n")
    ana = np.array([frame_errors_common(t, "analytical").mean() for t in trials])
    rows = []
    for k, name in METHODS.items():
        if k == "analytical":
            continue
        x = np.array([frame_errors_common(t, k).mean() for t in trials])
        w = stats.wilcoxon(x, ana)
        d = x - ana
        # subject-level (mean of 4 trials) paired t-test, n=5
        xs = np.array(per_subj[k])
        as_ = np.array(per_subj["analytical"])
        tt = stats.ttest_rel(xs, as_)
        nb = int((xs < as_).sum())
        sign_p = stats.binomtest(nb, len(xs), 0.5).pvalue  # exact sign test over subjects
        rows.append({
            "Method": name,
            "trials better": f"{int((d < 0).sum())}/20",
            "median diff (cm)": float(np.median(d) * 100),
            "Wilcoxon p (trials)": float(w.pvalue),
            "subjects better": f"{nb}/{len(xs)}",
            "sign test p (subjects)": float(sign_p),
            "paired t p (subjects)": float(tt.pvalue),
        })
    md.append(fmt_table(rows, list(rows[0].keys()), floatfmt="{:.3g}"))
    res["paired"] = rows

    # A6 subject-cluster bootstrap CI of P95-trimmed MPJPE and of the reduction vs analytical
    md.append("\n### A6. Subject-cluster bootstrap 95 % CI (5000 resamples of the 5 test subjects)\n")
    by_s = {s: [t for t in trials if t["subject"] == s] for s in subs}
    B = 5000
    rows = []
    boot = {k: np.empty(B) for k in METHODS}
    for b in range(B):
        pick = rng.choice(subs, size=len(subs), replace=True)
        tb = [t for s in pick for t in by_s[s]]
        for k in METHODS:
            boot[k][b] = metrics_fast(tb, k)
    for k, name in METHODS.items():
        point = metrics(trials, k)["MPJPE"]
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        r = {"Method": name, "MPJPE": point, "95% CI": f"{lo:.4f}–{hi:.4f}"}
        if k != "analytical":
            red = 1 - boot[k] / boot["analytical"]
            rlo, rhi = np.percentile(red * 100, [2.5, 97.5])
            r["reduction vs analytical, 95% CI"] = f"{rlo:+.1f} to {rhi:+.1f} %"
            r["P(reduction>0)"] = float((red > 0).mean())
        rows.append(r)
    md.append(fmt_table(rows, ["Method", "MPJPE", "95% CI", "reduction vs analytical, 95% CI", "P(reduction>0)"]))
    md.append("\nWith only five test subjects the subject-level CIs are wide; they quantify the between-subject generalisation uncertainty that the SD over five runs of Table III does not capture.")
    res["bootstrap"] = rows


_FE_CACHE = {}


def frame_errors_common(t, k):
    key = (t["id"], k)
    if key not in _FE_CACHE:
        m = common_mask(t)
        _FE_CACHE[key] = np.linalg.norm(t["preds"][k][m] - t["gt"][m], axis=2)
    return _FE_CACHE[key]


def metrics_fast(trials, k, pct=95.0):
    E = np.concatenate([frame_errors(t, k) for t in trials])
    out = []
    for j in range(6):
        e = E[:, j]
        out.append(e[e <= np.percentile(e, pct)].mean())
    return float(np.mean(out))


# ───────────────────────── B. gait phase and drift ─────────────────────────
def gt_stance(t):
    """Per-leg stance flag from the GT ankle forward speed (100 Hz)."""
    out = {}
    for side, j in (("r", 4), ("l", 5)):
        x = lp(t["gt"][:, j, 0], 4.0)
        v = np.abs(np.gradient(x) * FS)
        thr = 0.25 * np.percentile(v, 95)
        out[side] = v < thr
    return out


def heel_strikes(stance):
    return np.where(np.diff(stance.astype(int)) == 1)[0] + 1


def section_phase_drift(trials, md, res):
    md.append("\n## B. Error by gait phase and drift\n")
    # B1 stance vs swing per leg (ipsilateral knee+ankle)
    rows = []
    for k, name in METHODS.items():
        st_e, sw_e = [], []
        for t in trials:
            m = common_mask(t)
            E = np.linalg.norm(t["preds"][k][m] - t["gt"][m], axis=2)
            st = gt_stance(t)
            for side, idx in (("r", [2, 4]), ("l", [3, 5])):
                s = st[side][m]
                st_e.append(E[s][:, idx].ravel())
                sw_e.append(E[~s][:, idx].ravel())
        st_e, sw_e = np.concatenate(st_e), np.concatenate(sw_e)
        rows.append({"Method": name, "stance (cm)": st_e.mean() * 100, "swing (cm)": sw_e.mean() * 100, "swing/stance": sw_e.mean() / st_e.mean()})
    md.append("### B1. Knee and ankle error in the stance vs swing phase of the same leg (GT phase from ankle forward speed)\n")
    md.append(fmt_table(rows, list(rows[0].keys()), "{:.2f}"))
    res["stance_swing"] = rows

    # B2 pelvis-relative error vs %gait cycle (right leg), 10 bins
    md.append("\n### B2. Pelvis-relative error (cm) over the right-leg gait cycle (10 % bins, heel strike = 0 %)\n")
    bins = np.linspace(0, 1, 11)
    rows = []
    for k, name in METHODS.items():
        acc = [[] for _ in range(10)]
        for t in trials:
            m = common_mask(t)
            p = t["preds"][k][m]
            g = t["gt"][m]
            pr = p - p[:, :2].mean(1, keepdims=True)
            gr = g - g[:, :2].mean(1, keepdims=True)
            e = np.linalg.norm(pr - gr, axis=2)[:, 2:].mean(1)  # knees+ankles
            hs = heel_strikes(gt_stance(t)["r"][m])
            for a, b in zip(hs[:-1], hs[1:]):
                if not (60 <= b - a <= 250):
                    continue
                ph = (np.arange(a, b) - a) / (b - a)
                idx = np.clip(np.digitize(ph, bins) - 1, 0, 9)
                for i in range(10):
                    acc[i].extend(e[a:b][idx == i])
        rows.append({"Method": name, **{f"{i*10}-{i*10+10}%": float(np.mean(acc[i]) * 100) if acc[i] else np.nan for i in range(10)}})
    md.append(fmt_table(rows, list(rows[0].keys()), "{:.1f}"))
    res["gait_cycle"] = rows

    # B3 drift per metre walked
    md.append("\n### B3. Pelvis drift vs distance walked (per trial)\n")
    rows = []
    drift = {}
    for k, name in METHODS.items():
        slopes, ends, ates, dist = [], [], [], []
        for t in trials:
            m = t["valid"][k]
            gp = t["gt"][m][:, :2].mean(1)
            pp = t["preds"][k][m][:, :2].mean(1)
            e = np.linalg.norm(pp - gp, axis=1)
            d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lp(gp[:, [0, 1]], 2.0), axis=0), axis=1))])
            slopes.append(float(np.sum(d * e) / max(np.sum(d * d), 1e-9)))
            ends.append(e[-1])
            ates.append(e.mean())
            dist.append(d[-1])
        drift[k] = dict(slope=np.array(slopes), end=np.array(ends), ate=np.array(ates), dist=np.array(dist))
        rows.append({
            "Method": name,
            "ATE (cm)": np.mean(ates) * 100,
            "endpoint (cm)": np.mean(ends) * 100,
            "endpoint median (cm)": np.median(ends) * 100,
            "drift rate (cm/m)": np.mean(slopes) * 100,
            "drift rate median (cm/m)": np.median(slopes) * 100,
            "worst endpoint (cm)": np.max(ends) * 100,
        })
    md.append(fmt_table(rows, list(rows[0].keys()), "{:.1f}"))
    md.append(f"\nWalked distance per trial: {np.mean(drift['analytical']['dist']):.2f} ± {np.std(drift['analytical']['dist']):.2f} m (range {np.min(drift['analytical']['dist']):.2f}–{np.max(drift['analytical']['dist']):.2f} m).")
    md.append("Drift rate = least-squares slope through the origin of pelvis error vs distance walked; a value of 5 cm/m extrapolates to ~0.5 m after 10 m.")
    res["drift"] = rows

    # per-trial table for subject 21 and drift rates
    md.append("\n### B4. Per-trial pelvis endpoint error (cm) and drift rate (cm/m)\n")
    rows = []
    for i, t in enumerate(trials):
        r = {"trial": t["id"], "dist (m)": drift["analytical"]["dist"][i]}
        for k in ["analytical", "tcn_released", "trans_released"]:
            r[f"{k} end"] = drift[k]["end"][i] * 100
            r[f"{k} rate"] = drift[k]["slope"][i] * 100
        rows.append(r)
    md.append(fmt_table(rows, list(rows[0].keys()), "{:.1f}"))
    res["per_trial_drift"] = rows


# ───────────────────────────── C. gait parameters ─────────────────────────────
def knee_angle(v, side):
    h, k_, a = (0, 2, 4) if side == "r" else (1, 3, 5)
    u = v[:, h] - v[:, k_]
    w = v[:, a] - v[:, k_]
    c = np.sum(u * w, 1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-9)
    return 180 - np.degrees(np.arccos(np.clip(c, -1, 1)))


def stride_period_autocorr(x):
    """Dominant stride period (s) from the autocorrelation of a periodic signal."""
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1 :]
    ac /= ac[0] + 1e-12
    lo, hi = int(0.7 * FS), int(2.0 * FS)
    if len(ac) <= hi:
        hi = len(ac) - 1
    if hi <= lo:
        return np.nan
    pk, _ = find_peaks(ac[lo:hi])
    if len(pk) == 0:
        return np.nan
    best = pk[np.argmax(ac[lo:hi][pk])] + lo
    return best / FS


def paper_cadence(v, time_s):
    """Exact copy of the manuscript's heel-strike cadence (generate_manuscript_figures)."""
    cad, n_peaks = [], []
    for j in (4, 5):
        z = v[:, j, 2]
        peaks, _ = find_peaks(-z, distance=70, prominence=0.008)
        n_peaks.append(len(peaks))
        for i in range(len(peaks) - 1):
            dt = time_s[peaks[i + 1]] - time_s[peaks[i]]
            if 0.8 <= dt <= 2.2:
                d = np.linalg.norm(v[peaks[i + 1], j, :2] - v[peaks[i], j, :2])
                if 0.5 <= d <= 2.2:
                    cad.append(120.0 / dt)
    return (np.mean(cad) if cad else np.nan), np.mean(n_peaks)


def stance_fraction(v):
    out = []
    for j in (4, 5):
        x = lp(v[:, j, 0], 4.0)
        s = np.abs(np.gradient(x) * FS)
        out.append(np.mean(s < 0.25 * np.percentile(s, 95)))
    return float(np.mean(out))


def ba(a, b):
    d = np.asarray(a) - np.asarray(b)
    return d.mean(), d.mean() - 1.96 * d.std(ddof=1), d.mean() + 1.96 * d.std(ddof=1)


def section_gait(trials, md, res):
    md.append("\n## C. Gait parameters (per trial, n = 20)\n")
    P = {k: {"cad_paper": [], "npk": [], "cad_knee": [], "stance": [], "speed": [], "kpeak": [], "rom": []} for k in ["gt"] + list(METHODS)}
    for t in trials:
        m = common_mask(t)
        ts = np.arange(m.sum()) / FS
        series = {"gt": t["gt"][m], **{k: t["preds"][k][m] for k in METHODS}}
        for k, v in series.items():
            c, npk = paper_cadence(v, ts)
            P[k]["cad_paper"].append(c)
            P[k]["npk"].append(npk)
            per = np.nanmean([stride_period_autocorr(knee_angle(v, s)) for s in "rl"])
            P[k]["cad_knee"].append(120.0 / per)
            P[k]["stance"].append(stance_fraction(v) * 100)
            pel = v[:, :2].mean(1)
            P[k]["speed"].append(abs(pel[-1, 0] - pel[0, 0]) / (ts[-1] - ts[0]))
            ka = knee_angle(v, "r")
            P[k]["kpeak"].append(ka.max())
            P[k]["rom"].append(ka.max() - ka.min())
    rows = []
    for k in ["gt"] + list(METHODS):
        rows.append({
            "Method": "Optical GT" if k == "gt" else METHODS[k],
            "cadence, ankle minima (not in Table V)": f"{np.nanmean(P[k]['cad_paper']):.1f} ± {np.nanstd(P[k]['cad_paper']):.1f}",
            "minima/ankle": f"{np.mean(P[k]['npk']):.1f}",
            "cadence, knee autocorr.": f"{np.nanmean(P[k]['cad_knee']):.1f} ± {np.nanstd(P[k]['cad_knee']):.1f}",
            "stance %": f"{np.mean(P[k]['stance']):.1f} ± {np.std(P[k]['stance']):.1f}",
            "net speed (m/s)": f"{np.mean(P[k]['speed']):.2f} ± {np.std(P[k]['speed']):.2f}",
            "R knee peak (°)": f"{np.mean(P[k]['kpeak']):.1f} ± {np.std(P[k]['kpeak']):.1f}",
            "R knee ROM (°)": f"{np.mean(P[k]['rom']):.1f} ± {np.std(P[k]['rom']):.1f}",
        })
    md.append(fmt_table(rows, list(rows[0].keys())))
    md.append("\n'cadence, ankle minima' uses the stride detector of the manuscript (Sec. III-C) (consecutive same-foot ankle-height minima, ≥ 0.7 s apart with prominence ≥ 8 mm, taken as one stride if 0.8 ≤ Δt ≤ 2.2 s and 0.5 ≤ d ≤ 2.2 m). 'minima/ankle' is the mean number of minima it found per ankle and trial. 'cadence, knee autocorr.' uses the stride period from the autocorrelation of the knee-flexion angle, which does not depend on the ankle height. Stance % uses the ankle forward-speed threshold of B1. Table V of the paper reports the knee-autocorrelation cadence.\n")
    md.append("### C2. Bland–Altman (method − GT) per trial\n")
    rows = []
    for k in METHODS:
        r = {"Method": METHODS[k]}
        for p, lab in [("cad_knee", "cadence (knee) steps/min"), ("stance", "stance %"), ("speed", "net speed m/s"), ("kpeak", "knee peak °")]:
            a = np.array(P[k][p], float)
            g = np.array(P["gt"][p], float)
            ok = np.isfinite(a) & np.isfinite(g)
            b, lo, hi = ba(a[ok], g[ok])
            rr = stats.pearsonr(a[ok], g[ok])[0] if ok.sum() > 2 else np.nan
            r[lab] = f"{b:+.2f} [{lo:+.2f}, {hi:+.2f}] r={rr:.2f}"
        rows.append(r)
    md.append(fmt_table(rows, list(rows[0].keys())))
    res["gait"] = {k: {p: list(map(float, v)) for p, v in d.items()} for k, d in P.items()}


def main():
    trials = build_trials(nets=("released",), cache="baseline.pkl")
    md = ["# Analyses on the baseline predictions\n", f"Test set: {len(trials)} trials of subjects {sorted({t['subject'] for t in trials}, key=int)}.\n"]
    res = {}
    section_stats(trials, md, res)
    section_phase_drift(trials, md, res)
    section_gait(trials, md, res)
    (OUT / "analysis_main.md").write_text("\n".join(md) + "\n")
    (OUT / "analysis_main.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
