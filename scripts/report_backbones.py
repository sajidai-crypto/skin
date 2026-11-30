"""Tables and figures for the AISA'27 paper from a ``run_backbones.py`` output directory.

Every number is recomputed from ``predictions_<task>.npz`` (probabilities after the common
decision rule), with **one shared set of case-bootstrap resamples** for all methods, so
that every comparison is paired. For a method trained with several seeds, the point
estimate is the mean over seeds, the 95% CI is the bootstrap CI of that seed mean, and
the across-seed SD is reported separately.

Outputs (in ``<run>/report/``):

- ``table_costs.tex/.md``: parameters, GMACs and measured times (``costs.json`` from
  ``measure_costs.py`` when present, otherwise the costs stored in ``summary.json``);
- ``table_<task>.tex/.md``: balanced accuracy and AUC with 95% CIs, and per-class recall;
- ``paired_<task>.md/.json``: three pre-defined families of paired contrasts (balanced
  accuracy and AUC), Holm-adjusted within each family: fine-tuning vs. linear probe for
  each backbone, each deep model vs. the best hand-crafted model, and the best method vs.
  every other method;
- ``strata_binary.md``: descriptive analysis by estimated skin type and shot type;
- ``fig_binary_summary.pdf/.png``: balanced accuracy and AUC per backbone and regime
  (rows sorted by GMACs);
- ``fig_roc_binary.pdf/.png``: case-level ROC curves of the linear probes (deterministic,
  one run each) and of the best hand-crafted model;
- ``fig_confusion_multiclass.pdf/.png``: row-normalised confusion matrix of the best
  five-class model (seeds pooled when several).

Text is in English (language of the paper). Colours follow a fixed categorical order
(one hue per backbone, identical in every figure) validated for colour-vision
deficiency; identity is always carried by a legend or a direct label as well.

Example (from ``psoriasis_surface_app``):

    .venv\\Scripts\\python.exe -I scripts\\report_backbones.py --run outputs\\backbones\\v1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification import (  # noqa: E402
    aggregate_cases,
    balanced_accuracy_from_proba,
    bootstrap_indices,
    bootstrap_metric_runs,
    classification_metrics,
    holm_adjust,
    paired_difference_from_bootstrap,
    roc_auc,
)
from src.scin_dataset import CLASS_LABELS_EN, load_manifest, task_labels  # noqa: E402

BACKBONE_ORDER = ["resnet50", "densenet121", "efficientnet_b0", "vit_b_16"]
BACKBONE_LABELS = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121",
                   "efficientnet_b0": "EfficientNet-B0", "vit_b_16": "ViT-B/16"}
# Categorical slots 1–4 (validated palette, light mode); reference method in neutral gray.
BACKBONE_COLORS = {"resnet50": "#257de0", "densenet121": "#f47230",
                   "efficientnet_b0": "#00b894", "vit_b_16": "#f2a600"}
REFERENCE_GRAY = "#7a7a7a"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
HANDCRAFTED_LABELS = {"svm_rbf": "SVM (RBF)", "random_forest": "Random forest"}
HANDCRAFTED_FULL = {"svm_rbf": "Hand-crafted + SVM (RBF)",
                    "random_forest": "Hand-crafted + random forest"}
REGIME_HEADINGS = {"handcrafted": "Hand-crafted features",
                   "probe": "Linear probe (frozen backbone)",
                   "finetune": "Full fine-tuning"}
CLASS_SHORT = {"psoriasis": "Pso.", "eczema": "Ecz.", "lichen_planus": "LP",
               "pityriasis_rosea": "PR", "rosacea": "Ros."}
LNCS_WIDTH_IN = 4.8   # LNCS text width ≈ 12.2 cm
METRICS = {"bal": ("balanced accuracy", balanced_accuracy_from_proba), "auc": ("AUC", roc_auc)}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "grid.color": GRID, "grid.linewidth": 0.5, "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


# --------------------------------------------------------------------------- methods

def parse_key(key: str) -> tuple[str, str, int | None]:
    """'finetune_resnet50_seed0' → ('finetune', 'resnet50', 0)."""
    match = re.match(r"^(handcrafted|probe|finetune)_(.+?)(?:_seed(\d+))?$", key)
    if not match:
        return "other", key, None
    seed = int(match.group(3)) if match.group(3) is not None else None
    return match.group(1), match.group(2), seed


def short_label(regime: str, model: str) -> str:
    if regime == "handcrafted":
        return HANDCRAFTED_LABELS.get(model, model)
    return BACKBONE_LABELS.get(model, model)


def method_label(regime: str, model: str) -> str:
    if regime == "handcrafted":
        return HANDCRAFTED_FULL.get(model, f"Hand-crafted + {model}")
    suffix = {"probe": "linear probe", "finetune": "fine-tuned"}.get(regime, regime)
    return f"{BACKBONE_LABELS.get(model, model)} ({suffix})"


def method_order(regime: str, model: str) -> tuple[int, int]:
    regime_rank = {"handcrafted": 0, "probe": 1, "finetune": 2}.get(regime, 3)
    model_rank = BACKBONE_ORDER.index(model) if model in BACKBONE_ORDER else 0
    return regime_rank, model_rank


def _bootstrap_key(case_true: np.ndarray, case_proba: np.ndarray,
                   indices: np.ndarray) -> dict[str, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # classes absentes de certains rééchantillons
        return {name: bootstrap_metric_runs(case_true, [case_proba], fn, indices)
                for name, (_, fn) in METRICS.items()}


def build_methods(case_true: np.ndarray, case_probas: dict[str, np.ndarray],
                  classes: list[str], indices: np.ndarray, n_jobs: int = -1) -> list[dict]:
    """One entry per (regime, model): seed-mean point estimates, bootstrap of the seed mean."""
    keys = list(case_probas)
    boots = dict(zip(keys, Parallel(n_jobs=n_jobs)(
        delayed(_bootstrap_key)(case_true, case_probas[k], indices) for k in keys),
        strict=True))
    grouped: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for key in keys:
        regime, model, seed = parse_key(key)
        grouped.setdefault((regime, model), []).append((-1 if seed is None else seed, key))
    methods = []
    for (regime, model), runs in grouped.items():
        run_keys = [k for _, k in sorted(runs)]
        per_run = [classification_metrics(case_true, case_probas[k], classes) for k in run_keys]
        entry = {"regime": regime, "model": model, "label": method_label(regime, model),
                 "short": short_label(regime, model), "keys": run_keys,
                 "n_seeds": len(run_keys), "per_run": per_run,
                 "f1": float(np.mean([m["macro_f1"] for m in per_run])),
                 "recall": {c: float(np.mean([m["recall_per_class"][c] for m in per_run]))
                            for c in classes},
                 "confusion": np.sum([m["confusion_matrix"] for m in per_run], axis=0).tolist()}
        for name, source in (("bal", "balanced_accuracy"), ("auc", "roc_auc")):
            values = [m[source] for m in per_run if m[source] is not None]
            boot = np.mean([boots[k][name] for k in run_keys], axis=0)
            finite = boot[np.isfinite(boot)]
            entry[name] = float(np.mean(values)) if values else None
            entry[f"{name}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            entry[f"{name}_ci"] = (tuple(float(v) for v in np.percentile(finite, (2.5, 97.5)))
                                   if finite.size else (float("nan"), float("nan")))
            entry[f"boot_{name}"] = boot
        methods.append(entry)
    methods.sort(key=lambda m: method_order(m["regime"], m["model"]))
    return methods


def check_against_summary(methods: list[dict], results: dict) -> list[str]:
    """Les métriques ponctuelles recalculées doivent égaler celles de ``summary.json``."""
    problems = []
    for m in methods:
        for key, metrics in zip(m["keys"], m["per_run"], strict=True):
            stored = results.get(key, {}).get("balanced_accuracy")
            if stored is not None and abs(stored - metrics["balanced_accuracy"]) > 1e-9:
                problems.append(f"{key}: {stored} (summary) vs {metrics['balanced_accuracy']}")
    return problems


def best_method(methods: list[dict], regimes: tuple[str, ...] | None = None) -> dict | None:
    pool = [m for m in methods if regimes is None or m["regime"] in regimes]
    return max(pool, key=lambda m: m["bal"], default=None)


# --------------------------------------------------------------------------- contrasts

def contrast_families(methods: list[dict]) -> dict[str, list[tuple[dict, dict]]]:
    """Pre-defined contrasts (A − B), grouped into families for the Holm correction."""
    by = {(m["regime"], m["model"]): m for m in methods}
    best = best_method(methods)
    best_hand = best_method(methods, ("handcrafted",))
    deep = [m for m in methods if m["regime"] in ("probe", "finetune")]
    families = {
        "finetune_vs_probe": [(by[("finetune", b)], by[("probe", b)]) for b in BACKBONE_ORDER
                              if ("finetune", b) in by and ("probe", b) in by],
        "deep_vs_best_handcrafted": [(m, best_hand) for m in deep] if best_hand else [],
        "best_vs_others": [(best, m) for m in methods if m is not best] if best else [],
    }
    return {name: pairs for name, pairs in families.items() if pairs}


def compute_contrasts(methods: list[dict]) -> dict[str, list[dict]]:
    out = {}
    for family, pairs in contrast_families(methods).items():
        rows = []
        for a, b in pairs:
            row = {"a": a["label"], "b": b["label"]}
            for name in METRICS:
                if a[name] is None or b[name] is None:
                    row[name] = None
                    continue
                row[name] = paired_difference_from_bootstrap(a[name], b[name], a[f"boot_{name}"],
                                                             b[f"boot_{name}"])
            rows.append(row)
        for name in METRICS:
            tested = [r for r in rows if r[name] is not None and r[name]["p_value"] is not None]
            adjusted = holm_adjust([r[name]["p_value"] for r in tested])
            for r, p in zip(tested, adjusted, strict=True):
                r[name]["p_holm"] = p
        out[family] = rows
    return out


FAMILY_TITLES = {
    "finetune_vs_probe": "Fine-tuning − linear probe, per backbone",
    "deep_vs_best_handcrafted": "Deep model − best hand-crafted model",
    "best_vs_others": "Best method − every other method",
}


def write_contrasts(task: str, contrasts: dict[str, list[dict]], n_boot: int, out: Path) -> None:
    lines = [f"Paired case-level bootstrap ({n_boot} shared resamples). Multi-seed methods: "
             "mean over seeds. p: two-sided bootstrap p-value; p_Holm: Holm-adjusted within "
             "each family and metric.", ""]
    for family, rows in contrasts.items():
        lines += [f"### {FAMILY_TITLES.get(family, family)}", "",
                  "| A − B | Δ bal. acc. [95% CI] | p | p_Holm | Δ AUC [95% CI] | p | p_Holm |",
                  "|---|---|---|---|---|---|---|"]
        for r in rows:
            cells = [f"{r['a']} − {r['b']}"]
            for name in METRICS:
                res = r[name]
                if res is None:
                    cells += ["--", "--", "--"]
                    continue
                ci = res["ci95"]
                cells += [f"{res['difference']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]",
                          fmt(res["p_value"]), fmt(res.get("p_holm"))]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    (out / f"paired_{task}.md").write_text("\n".join(lines), encoding="utf-8")
    (out / f"paired_{task}.json").write_text(json.dumps(contrasts, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- tables

def gmacs(cost: dict) -> float | None:
    """GMACs (multiplications-additions), convention de torchvision et de la littérature."""
    if "gmacs_224" in cost:
        return cost["gmacs_224"]
    return cost["gflops_224"] / 2 if "gflops_224" in cost else None


def load_costs(run: Path, summary: dict) -> tuple[dict, dict]:
    """Costs from ``costs.json`` (controlled measurement) when present, else ``summary.json``."""
    path = run / "costs.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = {k: v for k, v in data.items() if k != "backbones"}
        return data["backbones"], meta
    costs = {name: dict(c, gpu_ms_per_image_b32=c.get("inference_ms_per_image"))
             for name, c in summary.get("costs", {}).items()}
    return costs, {"gpu": summary.get("device"), "source": "summary.json"}


def fmt(value: float | None, digits: int = 3) -> str:
    return "--" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def fmt_ci(ci) -> str:
    return "" if ci is None or not np.all(np.isfinite(ci)) else f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def fmt_metric(m: dict, name: str, tex: bool = False) -> str:
    value = fmt(m[name])
    if m[f"{name}_sd"] is not None:
        value += (r"$\,\pm\,$" if tex else " ± ") + f"{m[f'{name}_sd']:.3f}"
    return f"{value} {fmt_ci(m[f'{name}_ci'])}"


def write_cost_table(costs: dict, meta: dict, out: Path) -> None:
    names = [b for b in BACKBONE_ORDER if b in costs]
    cols = [("params_million", "Params (M)", 1), ("gmacs", "GMACs", 2),
            ("gpu_ms_per_image_b32", "GPU ms/img (batch 32)", 2),
            ("gpu_latency_ms_b1", "GPU latency (ms)", 1),
            ("cpu_latency_ms_b1", "CPU latency (ms)", 1)]
    cols = [c for c in cols if c[0] == "gmacs" or any(c[0] in costs[b] for b in names)]

    def value(b: str, field: str, digits: int) -> str:
        v = gmacs(costs[b]) if field == "gmacs" else costs[b].get(field)
        return fmt(v, digits)

    md = ["| Backbone | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    md += [f"| {BACKBONE_LABELS[b]} | " + " | ".join(value(b, f, d) for f, _, d in cols) + " |"
           for b in names]
    md += ["", f"Measured on: GPU {meta.get('gpu')}, CPU {meta.get('cpu', '?')}, "
           f"power on AC: {meta.get('power_on_ac', '?')}. {meta.get('notes', '')}"]
    (out / "table_costs.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    header = {"params_million": "Params (M)", "gmacs": "GMACs",
              "gpu_ms_per_image_b32": r"GPU ms/img$^a$", "gpu_latency_ms_b1": r"GPU lat.$^b$",
              "cpu_latency_ms_b1": r"CPU lat.$^b$"}
    gpu_name = str(meta.get("gpu") or "GPU").replace("NVIDIA GeForce ", "")
    cpu_name = re.sub(r"\s+\d+-Core Processor$", "", str(meta.get("cpu") or "CPU"))
    threads = f" ({meta['cpu_threads']} threads)" if meta.get("cpu_threads") else ""
    power = ", on mains power" if meta.get("power_on_ac") else ""
    tex = [r"\begin{table}", r"\centering",
           rf"\caption{{Backbone costs at $224\times224$ (2-class head), measured on an "
           rf"{gpu_name} and an {cpu_name} CPU{threads}{power}. $^a$Milliseconds per image, "
           r"batches of 32, bfloat16. $^b$Latency for one image in ms (GPU bfloat16, "
           r"CPU float32).}",
           r"\label{tab:costs}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
           "Backbone & " + " & ".join(header[c[0]] for c in cols) + r" \\", r"\midrule"]
    tex += [f"{BACKBONE_LABELS[b]} & " + " & ".join(value(b, f, d) for f, _, d in cols) + r" \\"
            for b in names]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out / "table_costs.tex").write_text("\n".join(tex), encoding="utf-8")


def write_tables(task: str, methods: list[dict], classes: list[str], out: Path) -> None:
    best = best_method(methods)
    n_seeds = max(m["n_seeds"] for m in methods)
    binary = task == "binary"
    if binary:
        extra = [("Sens.", lambda m: fmt(m["recall"]["psoriasis"], 2)),
                 ("Spec.", lambda m: fmt(m["recall"]["other"], 2)),
                 ("F1$_\\mathrm{macro}$", lambda m: fmt(m["f1"]))]
    else:
        extra = [(CLASS_SHORT.get(c, c), lambda m, c=c: fmt(m["recall"][c], 2)) for c in classes]

    md = ["| Method | Bal. acc. [95% CI] | AUC [95% CI] | "
          + " | ".join(h.replace("$_\\mathrm{macro}$", " macro") for h, _ in extra) + " |",
          "|---" * (3 + len(extra)) + "|"]
    for m in methods:
        cells = [m["label"], fmt_metric(m, "bal"), fmt_metric(m, "auc")]
        cells += [fn(m) for _, fn in extra]
        if m is best:
            cells[1] = f"**{cells[1]}**"
        md.append("| " + " | ".join(cells) + " |")
    (out / f"table_{task}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    ncol = 3 + len(extra)
    rows, current = [], None
    for m in methods:
        if m["regime"] != current:
            current = m["regime"]
            heading = REGIME_HEADINGS.get(current, current)
            if current == "finetune" and n_seeds > 1:
                heading += rf" (mean $\pm$ SD over {n_seeds} seeds)"
            rows.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{heading}}}}} \\")
        cells = [r"\quad " + m["short"], fmt_metric(m, "bal", tex=True),
                 fmt_metric(m, "auc", tex=True)] + [fn(m) for _, fn in extra]
        if m is best:
            cells[1] = r"\textbf{" + cells[1] + "}"
        rows.append(" & ".join(cells) + r" \\")
    if binary:
        caption = (r"Task T-A, psoriasis vs.\ other conditions (SCIN, 507 cases, case level, "
                   r"5-fold case-grouped CV). 95\% CIs by case bootstrap (of the seed mean "
                   r"for fine-tuning). Sens./Spec.: recall of psoriasis / of other conditions.")
        header = (r"Method & Bal.\ acc.\ [95\% CI] & AUC [95\% CI] & Sens. & Spec. & "
                  r"F1$_\mathrm{macro}$ \\")
    else:
        caption = (r"Task T-B, five classes (exploratory). Balanced accuracy and macro "
                   r"one-vs-rest AUC with 95\% CIs; per-class recall (Pso.\ psoriasis, Ecz.\ "
                   r"eczema, LP lichen planus, PR pityriasis rosea, Ros.\ rosacea).")
        header = (r"Method & Bal.\ acc.\ [95\% CI] & AUC [95\% CI] & "
                  + " & ".join(CLASS_SHORT.get(c, c) for c in classes) + r" \\")
    tex = "\n".join([
        r"\begin{table}", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:{task}}}",
        r"\scriptsize", r"\setlength{\tabcolsep}{%spt}" % ("3" if binary else "2.4"),
        r"\begin{tabular}{@{}l" + "l" * 2 + "c" * len(extra) + "@{}}", r"\toprule", header,
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (out / f"table_{task}.tex").write_text(tex, encoding="utf-8")


FST_GROUPS = {"FST1": "I–II", "FST2": "I–II", "FST3": "III–IV", "FST4": "III–IV",
              "FST5": "V–VI", "FST6": "V–VI"}
MIN_POSITIVES = 5   # en dessous : estimation par strate jugée non interprétable


def write_strata(methods: list[dict], predictions: dict, items: list[dict], y: np.ndarray,
                 out: Path) -> None:
    """Analyse descriptive par teinte estimée (eFST, niveau cas) et par prise de vue (images).

    Tâche binaire uniquement ; métriques moyennées sur les graines. Les strates avec moins
    de ``MIN_POSITIVES`` cas de psoriasis sont signalées : elles ne sont pas interprétables.
    """
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    case_ids = [i["case_id"] for i in items]
    efst_by_case = {i["case_id"]: FST_GROUPS.get(i["efst"], "unknown") for i in items}
    groups = ["I–II", "III–IV", "V–VI", "unknown"]
    lines = ["Case-level metrics by estimated Fitzpatrick skin type (eFST, dermatologists); "
             "mean over seeds.",
             f"Strata with fewer than {MIN_POSITIVES} psoriasis cases are flagged (*) and "
             "should not be interpreted.", "",
             "| Method | " + " | ".join(f"eFST {g}" for g in groups) + " |",
             "|---" * (len(groups) + 1) + "|"]
    for m in methods:
        cells = []
        for g in groups:
            bals, aucs, n, pos = [], [], 0, 0
            for key in m["keys"]:
                cases, truth, proba = aggregate_cases(case_ids, y, predictions[key])
                sel = np.array([efst_by_case[c] for c in cases]) == g
                n, pos = int(sel.sum()), int(truth[sel].sum())
                if 0 < pos < n:
                    bals.append(balanced_accuracy_score(truth[sel], proba[sel].argmax(axis=1)))
                    aucs.append(roc_auc_score(truth[sel], proba[sel][:, 1]))
            if not bals:
                cells.append(f"n={n}, pos={pos}: --")
                continue
            flag = "*" if pos < MIN_POSITIVES else ""
            cells.append(f"n={n}, pos={pos}: BA {np.mean(bals):.2f}, AUC {np.mean(aucs):.2f}"
                         f"{flag}")
        lines.append(f"| {m['label']} | " + " | ".join(cells) + " |")

    lines += ["", "Image-level balanced accuracy by shot type (no case aggregation); mean over "
              "seeds.", "", "| Method | Close-up | At an angle | At a distance |",
              "|---|---|---|---|"]
    shots = np.array([i["shot_type"] for i in items])
    for m in methods:
        cells = []
        for shot in ("CLOSE_UP", "AT_AN_ANGLE", "AT_DISTANCE"):
            sel = shots == shot
            if np.unique(y[sel]).size < 2:
                cells.append("--")
                continue
            bal = np.mean([balanced_accuracy_score(y[sel], predictions[k][sel].argmax(axis=1))
                           for k in m["keys"]])
            cells.append(f"{bal:.2f} (n={int(sel.sum())})")
        lines.append(f"| {m['label']} | " + " | ".join(cells) + " |")
    (out / "strata_binary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- figures

def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)


def figure_roc(methods: list[dict], case_true: np.ndarray, case_probas: dict,
               out: Path) -> None:
    """ROC curves of the linear probes (one deterministic run each) and best hand-crafted."""
    fig, ax = plt.subplots(figsize=(LNCS_WIDTH_IN * 0.62, LNCS_WIDTH_IN * 0.55))
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    curves = [(m, BACKBONE_LABELS[m["model"]] + " (LP)", BACKBONE_COLORS[m["model"]], "-")
              for m in methods if m["regime"] == "probe" and m["model"] in BACKBONE_COLORS]
    best_hand = best_method(methods, ("handcrafted",))
    if best_hand is not None:
        curves.append((best_hand, f"Hand-crafted ({best_hand['short']})", REFERENCE_GRAY,
                       (0, (4, 2))))
    for m, label, color, style in curves:
        fpr, tpr, _ = roc_curve(case_true, case_probas[m["keys"][0]][:, 1])
        ax.plot(fpr, tpr, color=color, linewidth=1.4, linestyle=style, zorder=3,
                label=f"{label}  AUC {m['auc']:.2f}", solid_capstyle="round")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False-positive rate (cases)")
    ax.set_ylabel("True-positive rate (cases)")
    ax.grid(True, zorder=0)
    ax.legend(loc="lower right", frameon=False, handlelength=2.2)
    save(fig, out, "fig_roc_binary")


def figure_binary_summary(methods: list[dict], costs: dict, out: Path) -> None:
    """Dot plot, two panels (balanced accuracy, AUC): one row per backbone sorted by GMACs,
    linear probe (open circle) and fine-tuning (filled circle) with 95% CIs, best
    hand-crafted model as a dashed reference line.

    A dot plot rather than a cost × accuracy scatter: labels cannot collide.
    """
    from matplotlib.lines import Line2D

    rows = [b for b in sorted(costs, key=lambda b: gmacs(costs[b])) if b in BACKBONE_COLORS]
    fig, axes = plt.subplots(1, 2, sharey=True,
                             figsize=(LNCS_WIDTH_IN, 0.36 * len(rows) + 0.75))
    best_hand = best_method(methods, ("handcrafted",))
    offsets = {"probe": 0.14, "finetune": -0.14}
    for ax, name, xlabel in ((axes[0], "bal", "Balanced accuracy"), (axes[1], "auc", "AUC")):
        if best_hand is not None:
            ax.axvline(best_hand[name], color=REFERENCE_GRAY, linewidth=0.9,
                       linestyle=(0, (4, 2)), zorder=1)
        for m in methods:
            if m["regime"] not in offsets or m["model"] not in rows or m[name] is None:
                continue
            yy = rows.index(m["model"]) + offsets[m["regime"]]
            color = BACKBONE_COLORS[m["model"]]
            low, high = m[f"{name}_ci"]
            ax.plot([low, high], [yy, yy], color=color, linewidth=1.0, alpha=0.75, zorder=2,
                    solid_capstyle="round")
            filled = m["regime"] == "finetune"
            ax.scatter([m[name]], [yy], s=30, zorder=3, linewidths=1.2, edgecolors=color,
                       facecolors=color if filled else "white")
        ax.set_xlabel(f"{xlabel} (cases), 95% CI")
        ax.grid(True, axis="x", zorder=0)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    labels = [f"{BACKBONE_LABELS[b]}\n{gmacs(costs[b]):.1f} GMACs, "
              f"{costs[b]['params_million']:.1f} M params" for b in rows]
    axes[0].set_yticks(range(len(rows)), labels)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=TEXT,
                      markeredgecolor=TEXT, label="Fine-tuned (mean of seeds)"),
               Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor="white",
                      markeredgecolor=TEXT, label="Linear probe")]
    if best_hand is not None:
        handles.append(Line2D([], [], color=REFERENCE_GRAY, linestyle=(0, (4, 2)),
                              label=f"Best hand-crafted ({best_hand['short'].lower()})"))
    axes[0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=3,
                   frameon=False, borderaxespad=0.0, handletextpad=0.4, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.08)
    save(fig, out, "fig_binary_summary")


def figure_confusion(method: dict, classes: list[str], out: Path) -> None:
    matrix = np.array(method["confusion"], dtype=float)
    rows = matrix.sum(axis=1, keepdims=True)
    norm = np.divide(matrix, rows, out=np.zeros_like(matrix), where=rows > 0)
    labels = [CLASS_LABELS_EN[c] for c in classes]
    fig, ax = plt.subplots(figsize=(LNCS_WIDTH_IN * 0.6, LNCS_WIDTH_IN * 0.52))
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#6aabf1",
                                                          "#2370cd", "#0e3d7e"])
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    pooled = method["n_seeds"] > 1
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            count = f"{matrix[i, j]:.0f}"
            ax.text(j, i, f"{norm[i, j]:.2f}\n({count})", ha="center", va="center",
                    fontsize=6, color="white" if norm[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Reference class")
    ax.spines[:].set_visible(False)
    title = method["label"] + (f", {method['n_seeds']} seeds pooled" if pooled else "")
    ax.set_title(title, fontsize=8)
    save(fig, out, "fig_confusion_multiclass")


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paper tables and figures")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT.parent / "scin")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    setup_style()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    out = args.run / "report"
    out.mkdir(parents=True, exist_ok=True)
    items, _ = load_manifest(args.root)
    case_ids = [i["case_id"] for i in items]
    costs, cost_meta = load_costs(args.run, summary)
    if costs:
        write_cost_table(costs, cost_meta, out)
    digest = {"n_bootstrap": args.bootstrap, "cost_source": cost_meta, "tasks": {}}
    for task, task_summary in summary["tasks"].items():
        if not task_summary.get("results"):
            continue
        y, classes = task_labels(items, task)
        with np.load(args.run / f"predictions_{task}.npz") as data:
            predictions = {k: data[k] for k in data.files}
        case_probas, case_true = {}, None
        for key, proba in predictions.items():
            _, case_true, case_probas[key] = aggregate_cases(case_ids, y, proba)
        indices = bootstrap_indices(len(case_true), args.bootstrap)
        methods = build_methods(case_true, case_probas, classes, indices, args.n_jobs)
        for problem in check_against_summary(methods, task_summary["results"]):
            print(f"ATTENTION ({task}) : {problem}", file=sys.stderr)
        contrasts = compute_contrasts(methods)
        write_tables(task, methods, classes, out)
        write_contrasts(task, contrasts, args.bootstrap, out)
        digest["tasks"][task] = {
            "best": best_method(methods)["label"],
            "methods": {m["label"]: {k: m[k] for k in ("n_seeds", "bal", "bal_sd", "bal_ci",
                                                       "auc", "auc_sd", "auc_ci", "f1",
                                                       "recall")}
                        for m in methods}}
        if task == "binary":
            figure_binary_summary(methods, costs, out)
            figure_roc(methods, case_true, case_probas, out)
            write_strata(methods, predictions, items, y, out)
        else:
            best_deep = best_method(methods, ("probe", "finetune"))
            if best_deep is not None:
                figure_confusion(best_deep, classes, out)
    (out / "report_summary.json").write_text(json.dumps(digest, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print(f"Report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
