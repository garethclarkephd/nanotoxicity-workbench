# Reviewer checklist scripts

One script per step of an end-to-end review of this repository. Each step either
proves something mechanically or gathers the evidence you need to judge it, and
nothing here writes to the repository.

```powershell
uv run python scripts\review\review.py --list                      # every check and what it needs
uv run python scripts\review\review.py --section 0 --section 7     # static checks (also works before uv sync)
uv run python scripts\review\review.py --all                       # the full run inside .venv
uv run python scripts\review\review.py --all --slow --network --report review-report.md
```

`--section N` and `--id X.Y` combine, so you can run a section plus one extra check.
`--report <path>` writes the Markdown report instead of printing it; `--json` emits the
same results as JSON.

## Verdicts

| Verdict | Meaning |
| :--- | :--- |
| `PASS` | The script verified the claim. |
| `FAIL` | The script disproved it. Read the evidence before believing it: a check can be wrong. |
| `WARN` | Not a defect on its own, but something to decide about. |
| `INFO` | The script gathered the facts; the judgement is yours. |
| `SKIP` | `--slow` or `--network` was not passed. |

The exit status is 1 if any check returned `FAIL`.

## What runs where

Sections 0, 2 (static items), 5 (static items), 6, 7 and 8 need only `py` and `git`.
Sections 1, 3, 4 and the runtime items in 2 and 5 import the project, so run `review.py`
itself under `uv run`.

| Section | Checks | Needs |
| :--- | :--- | :--- |
| 0 — tree reviewable | 0.1–0.4 | git; 0.4 reads `clean_clone.ps1`'s report |
| 1 — first contact | 1.1–1.3 | installed project; 1.3 needs `--slow` |
| 2 — claim versus code | 2.1–2.11 | 2.1–2.4 need the project; 2.4 needs `--network` |
| 3 — scientific correctness | 3.1–3.13 | the project and its scientific stack |
| 4 — tests | 4.1–4.8 | 4.1 runs the suite; 4.2 needs `--slow` |
| 5 — evaluation honesty | 5.1–5.4 | 5.1 and 5.4 need the project |
| 6 — CI and tooling | 6.1–6.7 | `uv`; 6.7 needs `--network` and `gh` |
| 7 — docs and licence | 7.1–7.7 | nothing |
| 8 — release readiness | 8.1–8.3 | git |

## The standalone scripts

### `clean_clone.ps1` — section 0.4 and section 1

Clones the repo into a scratch directory and times `uv sync`, `nanotox doctor` (plain,
`--json` and `--compile-bytecode`), `pytest`, the Marimo HTML export and a cold MCP
handshake. Writes `review-clone-report.json`, which check 0.4 reads.

```powershell
.\scripts\review\clean_clone.ps1
.\scripts\review\clean_clone.ps1 -Dest D:\scratch\nanotox-review -SkipTutorial
uv run python scripts\review\review.py --id 0.4 --clone-dir D:\scratch\nanotox-review
```

This is the one step that proves what a reviewer actually receives: the working tree's
`.venv`, caches and untracked files cannot influence it.

### `mcp_cold_start.py` — check 1.2

Spawns `python -m nanotox_workbench.mcp_server` and performs a real JSON-RPC
`initialize` plus `tools/list` over stdio, timing both and reporting the tool names that
came over the wire rather than the ones the source declares.

```powershell
uv run python scripts\review\mcp_cold_start.py --repeat 3
```

### `svg_contrast.py` — check 7.6

Computes WCAG contrast ratios for the colours in a figure. Backgrounds default to the
fills of the largest rectangles, which are the page and card backgrounds; override with
`--background`. It cannot know which colours actually touch, so treat a `FAIL` as a pair
to look at in the file, not a defect.

```powershell
uv run python scripts\review\svg_contrast.py assets\visual_abstract.svg
uv run python scripts\review\svg_contrast.py assets\visual_abstract_dark.svg --threshold 4.5
```

## How the science checks work

Section 3 does not trust the repository's own tests. Each check recomputes the quantity
inside the probe — the Bragg law from λ and 2θ, the SA/V moment ratio from the radius
distribution, Henderson–Hasselbalch from each group's own pKa, the Debye length from the
physical constants, Beer–Lambert from the attenuation — and compares. A mistake shared
between the implementation and its unit test still shows up here.

Check 3.7 is a probe rather than a comparison: it builds a batch-structured fixture,
scores it once with leaked scaling on random folds and once honestly with `GroupKFold`,
and fails if leakage does not inflate R² or if `audit_replicate_leakage` does not flag the
leaky split.

## Adding a check

Append a function to the matching `checks_*.py`:

```python
@check("7.8", S7, "Short statement of what must be true")
def my_check(ctx: Context) -> Result:
    return Result(PASS, "one-line verdict").with_evidence("what you measured")
```

`ctx` gives you `ctx.repo`, `ctx.read("README.md")`, `ctx.git("status", "--porcelain")`
and `ctx.tracked()`. Add `needs=("network",)` or `needs=("slow",)` to gate it behind a
flag, and `manual=True` to mark an item the script can only prepare.
