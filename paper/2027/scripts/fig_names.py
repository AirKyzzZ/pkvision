import math
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "figures/fig_names.tex"
NAMES = Path.home() / "pkvision-work/swarm/fresh/test/result_names.txt"
CM, HALF = 0.0345, 0.135


def find(pattern, text):
    match = re.search(pattern, text, re.M)
    if not match:
        raise ValueError(f"no match for {pattern!r}")
    return tuple(int(g) for g in match.groups())


def wilson(k, n, z=1.96):
    p = k / n
    center = (p + z * z / 2 / n) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return 100 * (center - half), 100 * (center + half)


scores = NAMES.read_text()
total, chain = find(r"^final\s+read \d+/(\d+) exact (\d+)", scores)
_, single = find(r"^batch1\s+read \d+/(\d+) exact (\d+)", scores)
twist, twist_n = find(r"^final .* twist (\d+)/(\d+)", scores)
lost, won = find(r"^batch1 only (\d+), final only (\d+)", scores)

GROUPS = [
    (f"{total} catalogue clips, exact name among 2,103", "clip",
     [("one reading", single, total), ("chain of five", chain, total)]),
    ("The chain, by kind of trick", "clip",
     [("without a twist", chain - twist, total - twist_n), ("with a twist", twist, twist_n)]),
]

lines, y = [], 0.0
for title, style, rows in GROUPS:
    lines.append(f"\\node[anchor=base west, inner sep=0pt, font=\\footnotesize\\bfseries] at (-2.42,{y:.2f}) {{{title}}};")
    y -= 0.34
    top, foot = y + 0.2, y + 0.2 - 0.42 * len(rows)
    lines += [
        f"\\draw[pkgry!35, line width=0.4pt] ({v * CM:.3f},{foot:.2f}) -- ({v * CM:.3f},{top:.2f});"
        for v in (25, 50, 75, 100)
    ]
    for label, k, n in rows:
        low, high = wilson(k, n)
        print(f"{label:16} {k}/{n} {100 * k / n:.1f}% ({low:.1f} to {high:.1f})")
        lines += [
            f"\\filldraw[{style}] (0,{y - HALF:.3f}) rectangle ({k / n * 100 * CM:.3f},{y + HALF:.3f});",
            f"\\draw[ci] ({low * CM:.3f},{y:.2f}) -- ({high * CM:.3f},{y:.2f});",
            f"\\node[row, anchor=east] at (-0.1,{y:.2f}) {{{label}}};",
            f"\\node[row, anchor=west] at ({100 * CM + 0.1:.3f},{y:.2f}) {{{k} of {n}, {100 * k / n:.0f}\\%}};",
        ]
        y -= 0.42
    lines.append(f"\\draw[pkink, line width=0.5pt] (0,{foot:.2f}) -- (0,{top:.2f});")
    y -= 0.16
bottom = foot
axis = [f"\\node[row, anchor=north] at ({v * CM:.3f},{bottom - 0.05:.2f}) {{{v}}};" for v in (0, 25, 50, 75, 100)]
axis += [
    f"\\node[row, anchor=north] at ({50 * CM:.3f},{bottom - 0.36:.2f}) {{right names, \\%}};",
]

HEAD = r"""\begin{figure}[t]
\centering
\definecolor{pkpic}{HTML}{2F6DB5}
\definecolor{pkgry}{HTML}{8A8A8A}
\definecolor{pkink}{HTML}{222222}
\begin{tikzpicture}[x=1cm, y=1cm, text=pkink,
  row/.style={font=\footnotesize, inner sep=1pt, text height=1.5ex, text depth=0.3ex},
  clip/.style={draw=pkpic, fill=pkpic!38, line width=0.6pt},
  ci/.style={draw=pkink, line width=0.9pt, {Bar[width=4pt]}-{Bar[width=4pt]}}]
"""
CAPTION = (
    r"\textbf{A chain of five readings finds more names than one reading.} "
    r"Share of right names on 142 fresh clips, with 95\% intervals. "
    r"Top: fixed in advance. Bottom: the 97 of the chain, a split that was not planned."
)
OUT.write_text(
    HEAD + "\n".join(lines + axis) + "\n\\end{tikzpicture}\n\\caption{" + CAPTION + "}\n\\label{fig:names}\n\\end{figure}\n"
)
