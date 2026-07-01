"""
Fill the README result tables/charts from the artifacts produced by the
experiments -- so the report populates itself once you have actually run them.

Sources
-------
* Part-1 hyper-parameter table : ``<experiments_dir>/results.csv``
                                 (written by ``run_experiments.py``)
* Part-1 loss curve (optional)  : ``<part1_run>/loss_curve.png``
                                 (written by ``train.py`` / ``run_experiments.py``)
* Part-2 comparison table+chart : ``<part2_dir>/summary.json`` and
                                 ``<part2_dir>/f1_comparison.png``
                                 (written by ``part2_llm.py``)

It only rewrites the text *between* marker comments in the README, e.g.

    <!-- BEGIN:part1_table -->
    ... auto-generated ...
    <!-- END:part1_table -->

No numbers are ever invented: if an artifact is missing the block keeps a clear
"not run yet" note and the exact command to produce it.  Pure stdlib, so it runs
in the same torch-free environment as ``sanity_check.py``.

Usage
-----
    python src/make_report.py
    python src/make_report.py --experiments_dir outputs/experiments \
        --part2_dir outputs/part2 --part1_run outputs/bilstm_h256 \
        --readme README.md
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from typing import Dict, List, Optional


# --------------------------------------------------------------------------- #
# Marker helpers                                                              #
# --------------------------------------------------------------------------- #
def replace_between_markers(text: str, name: str, new_content: str) -> str:
    """Replace the text between ``<!-- BEGIN:name -->`` / ``<!-- END:name -->``.

    The markers themselves are preserved.  Raises if they are absent so a typo
    in the README is loud rather than silent.
    """
    begin = f"<!-- BEGIN:{name} -->"
    end = f"<!-- END:{name} -->"
    pattern = re.compile(
        re.escape(begin) + r".*?" + re.escape(end), flags=re.DOTALL
    )
    if not pattern.search(text):
        raise ValueError(f"markers for '{name}' not found in README")
    block = f"{begin}\n{new_content.strip()}\n{end}"
    return pattern.sub(lambda _m: block, text, count=1)


def _not_run_note(command: str) -> str:
    return (
        "_Not generated yet._ Run the following, then re-run "
        "`python src/make_report.py`:\n\n"
        f"```bash\n{command}\n```"
    )


# --------------------------------------------------------------------------- #
# Part 1 -- hyper-parameter comparison table                                  #
# --------------------------------------------------------------------------- #
PART1_COLS = [
    ("config", "config"),
    ("head", "head"),
    ("hidden_dim", "hidden"),
    ("num_head_layers", "layers"),
    ("dropout", "dropout"),
    ("val_micro_f1", "val micro-F1"),
    ("val_macro_f1", "val macro-F1"),
    ("test_micro_f1", "test micro-F1"),
    ("test_macro_f1", "test macro-F1"),
    ("test_accuracy", "test acc"),
]


def render_part1_table(experiments_dir: str) -> str:
    csv_path = os.path.join(experiments_dir, "results.csv")
    if not os.path.exists(csv_path):
        return _not_run_note(
            "python src/run_experiments.py --epochs 8 "
            f"--output_dir {experiments_dir}"
        )

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows: List[Dict[str, str]] = list(csv.DictReader(f))
    if not rows:
        return _not_run_note(
            "python src/run_experiments.py --epochs 8 "
            f"--output_dir {experiments_dir}"
        )

    # results.csv is already sorted by val_micro_f1 desc; bold the winner.
    header = "| " + " | ".join(label for _, label in PART1_COLS) + " |"
    sep = "|" + "|".join(["---"] * len(PART1_COLS)) + "|"
    lines = [header, sep]
    for i, r in enumerate(rows):
        cells = [r.get(key, "") for key, _ in PART1_COLS]
        if i == 0:  # best validation micro-F1
            cells = [f"**{c}**" for c in cells]
        lines.append("| " + " | ".join(cells) + " |")

    note = (
        "\n\n_Best config by validation micro-F1 in **bold** "
        f"(source: `{csv_path}`)._"
    )
    return "\n".join(lines) + note


# --------------------------------------------------------------------------- #
# Part 1 -- loss curve image                                                   #
# --------------------------------------------------------------------------- #
def render_part1_losscurve(part1_run: Optional[str]) -> str:
    if not part1_run:
        return (
            "_Provide `--part1_run <dir>` (a `train.py` output dir) to embed its "
            "`loss_curve.png` here._"
        )
    img = os.path.join(part1_run, "loss_curve.png")
    if not os.path.exists(img):
        return _not_run_note(
            f"python src/train.py --head bilstm --output_dir {part1_run}"
        )
    return f"![Training / validation loss]({img.replace(os.sep, '/')})"


# --------------------------------------------------------------------------- #
# Part 2 -- comparison table + bar chart                                       #
# --------------------------------------------------------------------------- #
def render_part2_table(part2_dir: str) -> str:
    summ_path = os.path.join(part2_dir, "summary.json")
    if not os.path.exists(summ_path):
        return _not_run_note(
            "python src/part2_llm.py --model gpt-4o-mini "
            f"--part1_run outputs/bilstm_h256 --output_dir {part2_dir}"
        )
    with open(summ_path, "r", encoding="utf-8") as f:
        s = json.load(f)

    def fmt(key: str) -> str:
        v = s.get(key)
        return f"{v:.4f}" if isinstance(v, (int, float)) else "_…_"

    lines = [
        "| method | micro-F1 |",
        "|---|---|",
        f"| BERT + CRF (Part 1) | {fmt('bert_part1_micro_f1')} |",
        f"| LLM zero-shot | {fmt('llm_zero_shot_micro_f1')} |",
        f"| LLM few-shot | {fmt('llm_few_shot_micro_f1')} |",
    ]
    n = s.get("n_samples", "?")
    note = f"\n\n_Micro-F1 on the same {n} stratified test samples (source: `{summ_path}`)._"

    chart = os.path.join(part2_dir, "f1_comparison.png")
    if os.path.exists(chart):
        note += f"\n\n![F1 comparison]({chart.replace(os.sep, '/')})"
    return "\n".join(lines) + note


# --------------------------------------------------------------------------- #
# Driver                                                                      #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--experiments_dir", default="outputs/experiments")
    ap.add_argument("--part2_dir", default="outputs/part2")
    ap.add_argument("--part1_run", default=None,
                    help="a train.py output dir to embed its loss_curve.png")
    args = ap.parse_args()

    with open(args.readme, "r", encoding="utf-8") as f:
        text = f.read()

    updates = {
        "part1_table": render_part1_table(args.experiments_dir),
        "part1_losscurve": render_part1_losscurve(args.part1_run),
        "part2_table": render_part2_table(args.part2_dir),
    }
    for name, content in updates.items():
        text = replace_between_markers(text, name, content)

    with open(args.readme, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Updated {args.readme}: " + ", ".join(updates))


if __name__ == "__main__":
    main()
