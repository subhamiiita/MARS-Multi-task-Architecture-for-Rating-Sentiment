"""Format experiment results as Markdown versions of Tables 2-4."""

from __future__ import annotations

import numpy as np

from .config import TABLE2_VARIANTS, TABLE3_VARIANTS, TABLE4_VARIANTS


def _cell(runs, getter, digits=3, percent=False) -> str:
    """Mean over seeds, with the standard deviation when there are several."""
    values = [getter(r["test"]) for r in runs]
    if "n/a" in values:
        return "-"
    values = np.array(values, dtype=float)
    if percent:
        values, digits = values * 100, 2
    text = f"{values.mean():.{digits}f}"
    if len(values) > 1:
        text += f" ± {values.std(ddof=1):.{digits}f}"
    return text + ("%" if percent else "")


def _metric(key):
    return lambda test: test.get(key, "n/a")


def _table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def build_tables(results: dict, class_names) -> str:
    """`results` maps a variant name to a list of result dicts, one per seed."""
    sections = []

    rows = []
    for name in TABLE2_VARIANTS:
        if name in results:
            runs = results[name]
            rows.append(
                [
                    runs[0]["label"],
                    _cell(runs, _metric("rmse")),
                    _cell(runs, _metric("mae")),
                    _cell(runs, _metric("accuracy"), percent=True),
                    _cell(runs, _metric("macro_f1")),
                    _cell(runs, _metric("weighted_f1")),
                    f"{runs[0]['parameters'] / 1e6:.1f}",
                ]
            )
    if rows:
        header = ["Model", "RMSE", "MAE", "Acc", "F1 (macro)", "F1 (weighted)", "Params (M)"]
        sections.append("## Table 2: Performance on the test set\n\n" + _table(header, rows))

    rows = []
    for name in TABLE3_VARIANTS:
        if name in results:
            runs = results[name]
            for class_name in class_names:
                rows.append(
                    [runs[0]["label"], class_name]
                    + [
                        _cell(runs, lambda t, k=key, c=class_name: t["per_class"][c][k])
                        for key in ("precision", "recall", "f1")
                    ]
                )
    if rows:
        header = ["Model", "Class", "Precision", "Recall", "F1"]
        sections.append("## Table 3: Per-class sentiment performance\n\n" + _table(header, rows))

    rows = []
    for name in TABLE4_VARIANTS:
        if name in results:
            runs = results[name]
            rows.append(
                [
                    "Full model" if name == "multitask" else runs[0]["label"],
                    _cell(runs, _metric("rmse")),
                    _cell(runs, _metric("mae")),
                    _cell(runs, _metric("accuracy"), percent=True),
                ]
            )
    if rows:
        header = ["Model variant", "RMSE", "MAE", "Accuracy"]
        sections.append("## Table 4: Ablation study\n\n" + _table(header, rows))

    return "\n\n".join(sections) + "\n"
