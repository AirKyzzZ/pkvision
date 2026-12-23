import json
from pathlib import Path

RAW = Path.home() / "pkvision-work/invented"
OUT = Path(__file__).resolve().parents[1] / "figures/fig_faults.tex"
DEGREES = (0, 10, 18, 25, 35, 45, 60)
RATES = (10, 15, 30, 60)
FAULTS = (
    ("18$^\\circ$ of error only", "one stretch facing backwards, share of flight", "0"),
    ("backwards for a tenth of the flight", "one stretch facing backwards, share of flight", "0.1"),
    ("left and right swapped for a tenth", "left and right swapped, one stretch", "0.1"),
    ("5\\% of single frames backwards", "scattered frames facing backwards", "0.05"),
    ("flight cut, up to 4 frames a side", "flight cut short, up to n frames each side", "4"),
    ("flight cut, up to 8 frames a side", "flight cut short, up to n frames each side", "8"),
)
ROWS = (0, 1.25, 2.25, 3.25, 4.5, 5.5)

CAPTION = (
    "\\textbf{What breaks the count (simulated).} One fault at a time on top of a random error of 18$^\\circ$, on 24 synthetic flights with exact take-off and landing, first counter. "
    "Each bar is 600 counts, 25 random draws per flight, so we give no interval."
)
NOISE_CAPTION = (
    "\\textbf{Random error and frame rate (simulated).} First counter, 24 synthetic flights with exact take-off and landing. "
    "Each point with added error is 600 counts, 25 random draws per flight; each point without error is 24 counts. "
    "(a)~Error of the body's orientation at 30 frames per second. Dotted: median angle between our video bodies and the scenes "
    "(exploratory, 32 clips of equal length; agreement, not error). "
    "(b)~At 10 frames per second fast twists turn too far between two frames, even on the exact body."
)
STYLE = r"""\definecolor{pkbod}{HTML}{D9822B}
\definecolor{pkgry}{HTML}{8A8A8A}
\definecolor{pkink}{HTML}{222222}
\pgfplotsset{pkfaults/.style={
  scale only axis, height=2.75cm, axis lines*=left, axis line style={draw=pkgry}, tick style={draw=none},
  grid style={draw=pkgry!30, line width=0.4pt}, text=pkink, clip=false,
  label style={font=\scriptsize, text=pkink}, tick label style={font=\scriptsize, text=pkink},
  title style={font=\scriptsize\bfseries, text=pkink, at={(0,1)}, anchor=south west, inner sep=0pt, yshift=6pt}}}"""


def pct(value):
    return f"{100 * value:.1f}".rstrip("0").rstrip(".")


def coords(points):
    return " ".join(f"({x},{pct(y)})" for x, y in points)


def label(value):
    return f"{int(100 * value + 0.5)}"


def bars():
    faults = json.loads((RAW / "faults.json").read_text())
    out = []
    for row, (_, group, level) in zip(ROWS, FAULTS):
        flips, twists, _ = faults[group][level]
        for value, shift, style in ((flips, -0.22, "fill=pkbod"), (twists, 0.22, "fill=pkbod!18")):
            low, high = row + shift - 0.18, row + shift + 0.18
            out.append(f"\\draw[draw=pkbod!80!black, line width=0.5pt, {style}] (axis cs:0,{low:.2f}) rectangle (axis cs:{pct(value)},{high:.2f});")
            out.append(f"\\node[anchor=west, inner sep=1.5pt, font=\\fontsize{{7}}{{8}}\\selectfont] at (axis cs:{pct(value)},{row + shift:.2f}) {{{label(value)}}};")
    return "\n".join(out)


def main():
    noise = json.loads((RAW / "noise.json").read_text())
    both = lambda fps, deg: noise[f"0.1|{fps}|{deg}"]["both"]
    angle = coords((d, both(30, d)) for d in DEGREES)
    angle_labels = "\n".join(
        f"\\node[anchor={side}, inner sep=3.5pt, font=\\fontsize{{7}}{{8}}\\selectfont] at (axis cs:{d},{pct(both(30, d))}) {{{label(both(30, d))}}};"
        for d, side in ((35, "south west"), (45, "south west"), (60, "north east"))
    )
    rate = coords((f, both(f, 18)) for f in RATES)
    exact = coords((f, both(f, 0)) for f in RATES)
    names = ",".join("{" + name + "}" for name, _, _ in FAULTS)
    ticks = ",".join(str(r) for r in ROWS)
    noise_text = rf"""\begin{{figure}}[t]
\centering
{STYLE}
\begin{{tikzpicture}}
\begin{{axis}}[pkfaults, name=angle, width=3.2cm, xmin=0, xmax=62, ymin=0, ymax=108,
  xtick={{0,20,40,60}}, xticklabels={{0,20,40,60}}, ytick={{0,25,50,75,100}}, yticklabels={{0,25,50,75,100}}, ymajorgrids,
  title={{(a) Error size}}, xlabel={{median error (degrees)}}, ylabel={{both counts right (\%)}}]
\draw[pkink, densely dotted, line width=0.7pt] (axis cs:18,0) -- (axis cs:18,100);
\node[anchor=south west, inner sep=2.5pt, align=left, font=\fontsize{{7}}{{8}}\selectfont] at (axis cs:18,3) {{18$^\circ$: video body\\against scene}};
\addplot[pkbod, line width=1.1pt, mark=*, mark size=1.9pt] coordinates {{{angle}}};
{angle_labels}
\end{{axis}}
\begin{{axis}}[pkfaults, name=rate, at={{(angle.south east)}}, xshift=0.75cm, anchor=south west, width=2.95cm,
  xmode=log, xmin=8.8, xmax=68, ymin=0, ymax=108, xtick={{10,15,30,60}}, xticklabels={{10,15,30,60}}, minor tick style={{draw=none}},
  ytick={{0,25,50,75,100}}, yticklabels={{0,25,50,75,100}}, ymajorgrids,
  title={{(b) Frame rate}}, xlabel={{frames per second}}]
\addplot[pkgry, densely dashed, line width=0.9pt, mark=square, mark size=2.9pt, mark options={{solid, line width=0.8pt}}] coordinates {{{exact}}};
\addplot[pkbod, line width=1.1pt, mark=*, mark size=1.9pt] coordinates {{{rate}}};
\node[anchor=north west, inner sep=3pt, font=\fontsize{{7}}{{8}}\selectfont] at (axis cs:15,{pct(both(15, 18))}) {{{label(both(15, 18))}}};
\node[anchor=north west, inner sep=4pt, font=\fontsize{{7}}{{8}}\selectfont] at (axis cs:10,{pct(both(10, 18))}) {{{label(both(10, 18))}}};
\draw[pkbod, line width=1.1pt] (axis cs:17,19) -- (axis cs:22,19);
\addplot[only marks, mark=*, mark size=1.9pt, pkbod] coordinates {{(19.3,19)}};
\node[anchor=west, inner sep=2pt, font=\fontsize{{7}}{{8}}\selectfont] at (axis cs:22.5,19) {{18$^\circ$ of error}};
\draw[pkgry, densely dashed, line width=0.9pt] (axis cs:17,6.5) -- (axis cs:22,6.5);
\addplot[only marks, mark=square, mark size=2.4pt, pkgry, mark options={{line width=0.8pt}}] coordinates {{(19.3,6.5)}};
\node[anchor=west, inner sep=2pt, font=\fontsize{{7}}{{8}}\selectfont] at (axis cs:22.5,6.5) {{exact body}};
\end{{axis}}
\end{{tikzpicture}}
\caption{{{NOISE_CAPTION}}}
\label{{fig:noise}}
\end{{figure}}
"""
    text = rf"""\begin{{figure}}[t]
\centering
{STYLE}
\begin{{tikzpicture}}
\begin{{axis}}[pkfaults, width=3.4cm,
  xmin=0, xmax=108, ymin=-0.55, ymax=6.05, y dir=reverse, xtick={{0,25,50,75,100}}, xticklabels={{0,25,50,75,100}}, xmajorgrids,
  ytick={{{ticks}}}, yticklabels={{{names}}}, xlabel={{count right (\%)}}, xlabel style={{yshift=2pt}}]
{bars()}
\draw[draw=pkbod!80!black, line width=0.5pt, fill=pkbod] ([yshift=5pt]axis description cs:0,1) rectangle +(6pt,5pt);
\node[anchor=base west, inner sep=2pt, font=\scriptsize] at ([xshift=0.21cm, yshift=5pt]axis description cs:0,1) {{flips}};
\draw[draw=pkbod!80!black, line width=0.5pt, fill=pkbod!18] ([xshift=1.1cm, yshift=5pt]axis description cs:0,1) rectangle +(6pt,5pt);
\node[anchor=base west, inner sep=2pt, font=\scriptsize] at ([xshift=1.31cm, yshift=5pt]axis description cs:0,1) {{twists}};
\end{{axis}}
\end{{tikzpicture}}
\caption{{{CAPTION}}}
\label{{fig:faults}}
\end{{figure}}
"""
    OUT.write_text(text)
    OUT.with_name("fig_noise.tex").write_text(noise_text)


if __name__ == "__main__":
    main()
