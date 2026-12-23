import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "figures"
SCORES = Path(__file__).resolve().parent / "run_scores.json"

COLORS = r"""\definecolor{pkblue}{HTML}{257DE0}
\definecolor{pkorange}{HTML}{F47230}
\definecolor{pkink}{HTML}{191919}
\definecolor{pkmuted}{HTML}{666666}
\definecolor{pkgrid}{HTML}{E3E3E3}
"""
AXIS = (
    "axis line style={draw=pkmuted!60}, tick style={draw=none}, axis lines*=left, "
    "grid style={pkgrid, line width=0.4pt}, label style={font=\\footnotesize, text=pkink}, "
    "tick label style={font=\\footnotesize, text=pkmuted}, "
)


def wilson(k, n, z=1.96):
    p = k / n
    center = (p + z * z / 2 / n) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return 100 * (center - half), 100 * (center + half)


def intervals(rows, color, mark):
    out = []
    for y, k, n in rows:
        low, high = wilson(k, n)
        out.append(f"\\draw[{color}, line width=1.1pt] (axis cs:{low:.1f},{y}) -- (axis cs:{high:.1f},{y});")
        out.append(
            f"\\addplot[only marks, mark={mark}, mark size=2.6pt, mark options={{fill={color}, draw=white, line width=0.5pt}}] "
            f"coordinates {{({100 * k / n:.1f},{y})}};"
        )
    return "\n".join(out)


def write(name, body, caption, wide=False):
    env = "figure*" if wide else "figure"
    label = name.removeprefix("fig_")
    text = f"\\begin{{{env}}}[t]\n\\centering\n{COLORS}{body}\n\\caption{{{caption}}}\n\\label{{fig:{label}}}\n\\end{{{env}}}\n"
    (OUT / f"{name}.tex").write_text(text)


def counts_values():
    data = json.loads((ROOT / "data/fig_tricks_2025.json").read_text())
    groups = defaultdict(list)
    for key, category in data["categories"].items():
        if key == "pk_basics":
            continue
        for trick in category["tricks"]:
            groups[float(trick["flip"] or 0), float(trick["twist"] or 0)].append(trick["score"])
    pairs = sorted(k for k, v in groups.items() if len(v) >= 3)
    left_out = sum(len(v) for k, v in groups.items() if k not in pairs)
    total = sum(map(len, groups.values()))
    number = lambda x: f"{x:g}"
    labels = ",".join(f"{{{number(f)} flip{'s' if f != 1 else ''}, {number(t)} twist{'s' if t != 1 else ''}}}" for f, t in pairs)
    marks, notes = [], []
    for y, pair in enumerate(pairs):
        values = sorted(groups[pair])
        marks.append(f"\\draw[pkblue!35, line width=2pt] (axis cs:{values[0]},{y}) -- (axis cs:{values[-1]},{y});")
        points = " ".join(f"({v},{y})" for v in values)
        marks.append(f"\\addplot[only marks, mark=*, mark size=2pt, mark options={{fill=pkblue, fill opacity=0.55, draw=white, line width=0.3pt}}] coordinates {{{points}}};")
        notes.append(f"\\node[anchor=west, font=\\scriptsize, text=pkmuted] at (axis cs:{values[-1] + 0.12},{y}) {{{len(values)}}};")
    body = (
        "\\begin{tikzpicture}\n\\begin{axis}[" + AXIS
        + f"width=0.80\\columnwidth, height={0.46 * len(pairs) + 1.3:.1f}cm, scale only axis=false, xmin=0, xmax=8.2, ymin=-0.6, ymax={len(pairs) - 0.4}, y dir=reverse, "
        + f"ytick={{0,...,{len(pairs) - 1}}}, yticklabels={{{labels}}}, xmajorgrids, xlabel={{Starting value in the FIG table}}]\n"
        + "\n".join(marks + notes) + "\n\\end{axis}\n\\end{tikzpicture}"
    )
    write("fig_counts_values", body, f"The same counts, many values. Each dot is one entry of our annotated copy of the FIG table, and the number at the right is how many entries share the counts. The basic moves are not shown, and pairs of counts with fewer than three entries are left out ({left_out} of {total} entries). Flips and twists are our annotation, not part of the official document.")


def names():
    rows = [("Final (chosen)", 97), ("Solo", 86), ("Vote of three batch runs", 80), ("Batch, first run", 79)]
    ticks = ",".join(f"{{{n}}}" for n, _ in rows)
    marks = intervals([(y, k, 142) for y, (_, k) in enumerate(rows)], "pkblue", "*")
    notes = "\n".join(f"\\node[anchor=west, font=\\footnotesize, text=pkink] at (axis cs:{wilson(k, 142)[1] + 1:.1f},{y}) {{{100 * k / 142:.0f}\\%}};" for y, (_, k) in enumerate(rows))
    body = "\\begin{tikzpicture}\n\\begin{axis}[" + AXIS + f"width=0.74\\columnwidth, height=3.7cm, xmin=0, xmax=100, ymin=-0.6, ymax=3.6, y dir=reverse, ytick={{0,...,3}}, yticklabels={{{ticks}}}, xmajorgrids, xlabel={{Exact names, \\% of 142 test clips}}]\n{marks}\n{notes}\n\\end{{axis}}\n\\end{{tikzpicture}}"
    write("fig_names", body, "Exact names on the 142 test clips, read once. Lines are 95\\% Wilson intervals. The four methods read the same clips, so the paired test in the text, not the overlap of the lines, says whether they differ.")


def points():
    rows = [("Name read by the model", 32, 0.28), ("True counts", 3, 0.90), ("True counts, direction", 2, 0.92), ("Counts read by the model", 2, 0.96), ("Middle of the table", 0, 1.57)]
    ticks = ",".join(f"{{{r[0]}}}" for r in rows)
    common = AXIS + "height=4.1cm, ymin=-0.6, ymax=4.6, y dir=reverse, ytick={0,...,4}, xmajorgrids, "
    left = intervals([(y, r[1], 40) for y, r in enumerate(rows)], "pkblue", "*")
    left += "\n" + "\n".join(f"\\node[anchor=west, font=\\footnotesize, text=pkink] at (axis cs:{wilson(r[1], 40)[1] + 2:.1f},{y}) {{{r[1]}}};" for y, r in enumerate(rows))
    bars = " ".join(f"({r[2]},{y})" for y, r in enumerate(rows))
    body = (
        "\\begin{tikzpicture}\n\\begin{axis}[" + common + f"name=left, width=0.49\\columnwidth, xmin=-7, xmax=112, xtick={{0,50,100}}, yticklabels={{{ticks}}}, xlabel={{Same points, \\% of 40}}]\n{left}\n\\end{{axis}}\n"
        + "\\begin{axis}[" + common + f"at={{(left.right of south east)}}, anchor=left of south west, xshift=1mm, width=0.36\\columnwidth, xmin=0, xmax=2.3, xtick={{0,1,2}}, yticklabels={{}}, xlabel={{Mean error}}, xbar, bar width=5pt, nodes near coords, every node near coord/.append style={{font=\\footnotesize, text=pkink, /pgf/number format/fixed, /pgf/number format/precision=2, /pgf/number format/fixed zerofill}}]\n\\addplot[fill=pkblue, draw=none] coordinates {{{bars}}};\n\\end{{axis}}\n\\end{{tikzpicture}}"
    )
    write("fig_points", body, "Starting points from the name or from the counts, on the 40 test clips with counts and a FIG row. Left: share with the same points as the true name, with 95\\% Wilson intervals and the number of clips. Right: mean error in points. Exploratory: counts and links to rows were made by Claude agents.")


def runs():
    scores = json.loads(SCORES.read_text())
    line = lambda v: min(15, max(0, -12.84 + 1.894 * v))
    raw = " ".join(f"({r['panel']},{r['model']})" for r in scores)
    fixed = " ".join(f"({r['panel']},{line(r['model']):.2f})" for r in scores)
    body = (
        "\\begin{tikzpicture}\n\\begin{axis}[" + AXIS
        + "width=0.92\\columnwidth, height=0.80\\columnwidth, xmin=0, xmax=15, ymin=0, ymax=15.6, xmajorgrids, ymajorgrids, xtick={0,5,10,15}, ytick={0,5,10,15}, xlabel={Difficulty given by the panel}, ylabel={Difficulty given by the model}, "
        + "legend style={draw=none, fill=white, font=\\footnotesize, text=pkink, at={(0.98,0.03)}, anchor=south east}, legend cell align=left]\n"
        + f"\\addplot[only marks, mark=*, mark size=2.4pt, mark options={{fill=pkblue, draw=white, line width=0.5pt}}] coordinates {{{raw}}};\n\\addlegendentry{{Raw score}}\n"
        + f"\\addplot[only marks, mark=triangle*, mark size=2.9pt, mark options={{fill=pkorange, draw=white, line width=0.5pt}}] coordinates {{{fixed}}};\n\\addlegendentry{{After the line fitted on dev runs}}\n"
        + "\\draw[pkmuted, line width=0.7pt] (axis cs:0,0) -- (axis cs:15,15);\n\\node[font=\\scriptsize, text=pkmuted, anchor=south, rotate=41] at (axis cs:2.2,2.3) {same score};\n"
        + "\\end{axis}\n\\end{tikzpicture}"
    )
    write("fig_runs", body, "Difficulty of the 22 test runs, model against panel. The raw score keeps the order (Spearman 0.86) but is 3.30 points too high on average. The line was fitted on ten other runs of the same event, which a new competition would not have.")


def fullrun():
    first = [("Flips", 30), ("Twists", 28), ("Names", 21)]
    second = [("Flips", 24), ("Twists", 23), ("Names", 18)]
    marks = intervals([(y - 0.17, k, 30) for y, (_, k) in enumerate(first)], "pkblue", "*") + "\n"
    marks += intervals([(y + 0.17, k, 24) for y, (_, k) in enumerate(second)], "pkorange", "triangle*")
    side = "\n".join(f"\\node[anchor=west, font=\\scriptsize, text=pkink] at (axis cs:101.5,{y + d}) {{{k} of {n}}};" for rows, d, n in ((first, -0.17, 30), (second, 0.17, 24)) for y, (_, k) in enumerate(rows))
    legend = "\\addlegendimage{only marks, mark=*, mark options={fill=pkblue, draw=white}}\\addlegendentry{First method, 4 fresh runs}\n\\addlegendimage{only marks, mark=triangle*, mark options={fill=pkorange, draw=white}}\\addlegendentry{Second method, 4 other unseen runs}\n"
    body = "\\begin{tikzpicture}\n\\begin{axis}[" + AXIS + f"clip=false, width=0.82\\columnwidth, height=4.3cm, xmin=40, xmax=100, ymin=-0.6, ymax=2.6, y dir=reverse, ytick={{0,1,2}}, yticklabels={{Flips,Twists,Names}}, xmajorgrids, xlabel={{Right, \\% of the tricks listed}}, legend columns=1, legend style={{draw=none, font=\\footnotesize, text=pkink, at={{(0.5,1.04)}}, anchor=south}}, legend cell align=left]\n{legend}{marks}\n{side}\n\\end{{axis}}\n\\end{{tikzpicture}}"
    write("fig_fullrun", body, "Tricks listed from whole competition videos and checked by one judge, with 95\\% Wilson intervals. The two methods read different runs, so the figure does not show that the second is better. The axis starts at 40\\%. Missed tricks are not measured.")


def pipeline():
    body = r"""\begin{tikzpicture}[
  box/.style={draw=pkmuted!55, fill=white, rounded corners=2.5pt, align=center, font=\footnotesize, text=pkink, minimum height=11mm, inner xsep=3.5pt, line width=0.6pt},
  key/.style={box, draw=pkblue, fill=pkblue!7, line width=0.8pt},
  human/.style={box, dashed, draw=pkorange, line width=0.8pt},
  flow/.style={-{Stealth[length=4.5pt]}, draw=pkmuted, line width=0.7pt},
  note/.style={font=\scriptsize, text=pkmuted, align=center}]
\node[box] (video) {Whole video\\of one run};
\node[box, right=4mm of video] (sheets) {Numbered pictures,\\5 a second};
\node[key, right=6mm of sheets] (b) {Reader 2};
\node[key, above=2.5mm of b] (a) {Reader 1};
\node[key, below=2.5mm of b] (c) {Reader 3};
\node[box, right=6mm of b] (vote) {Seen by\\two of three?};
\node[key, below=7mm of vote] (fourth) {Fourth reader\\settles};
\node[box, right=5mm of vote] (trick) {Trick: start, end,\\name, flips, twists,\\confidence};
\node[box, right=4mm of trick] (row) {Row in the\\FIG or the\\French table};
\node[human, right=4mm of row] (judge) {Judge: raises,\\landing,\\execution};
\draw[flow] (video) -- (sheets);
\draw[flow] (sheets.east) -- ++(3mm,0) |- (a.west);
\draw[flow] (sheets) -- (b);
\draw[flow] (sheets.east) -- ++(3mm,0) |- (c.west);
\draw[flow] (a.east) -- ++(3mm,0) |- ([yshift=2.5mm]vote.west);
\draw[flow] (b) -- (vote);
\draw[flow] (c.east) -- ++(3mm,0) |- ([yshift=-2.5mm]vote.west);
\draw[flow] (vote) -- (trick);
\draw[flow] (vote) -- node[note, right] {counts, rows or\\sightings differ} (fourth);
\draw[flow] (fourth.east) -| (trick.south);
\draw[flow] (trick) -- (row);
\draw[flow, dashed] (row) -- (judge);
\node[note, below=1mm of c, xshift=-9mm] {each alone, with\\close-ups at full frame rate};
\node[note, below=1mm of row] {starting points};
\node[note, below=1mm of judge] {not automated};
\end{tikzpicture}"""
    write("fig_pipeline", body, "From a whole video to a list of tricks with starting points (second method). Blue boxes are separate Claude agents. They get the pictures, the video, a word list and the names in the tables without the points, and no skeleton. The dashed box stays with the human judge.", wide=True)


if __name__ == "__main__":
    for make in (pipeline, counts_values, names, points, runs, fullrun):
        make()
    print("wrote", sorted(p.name for p in OUT.glob("fig_*.tex")))
