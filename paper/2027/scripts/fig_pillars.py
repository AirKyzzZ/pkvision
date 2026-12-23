import re
from math import sqrt
from pathlib import Path

SOURCE = Path.home() / "pkvision-work/bodyfresh/result_test.txt"
TARGET = Path(__file__).resolve().parent.parent / "figures/fig_pillars.tex"

ARMS = [
    ("constant", r"Constant:\\1 flip, 0 twists", "pkvGrey", "cross"),
    ("body alone", "Body alone", "pkvOrange", "open circle"),
    ("body marked", "Marked body", "pkvOrange", "circle"),
    ("pictures", "Pictures", "pkvBlue", "square"),
    ("pictures+body", "Pictures and body", "pkvBlue", "diamond"),
    ("pictures+other body", r"Another clip's\\body (control)", "pkvGrey", "open diamond"),
]
LINE = re.compile(
    r"^(.+?)\s+n (\d+) flips (\d+) \((\d+)-(\d+)%\) twists (\d+) \((\d+)-(\d+)%\) both (\d+) twisting (\d+)/28", re.M
)

ROW = 16.5
PANEL = 55.0
LEFTS = {"flips": 68.0, "twists": 128.0}
COLUMNS = (("of 28", "twisting", 194.0), ("of 29", "still", 212.5), ("both", "both", 229.5))
LOW, HIGH = 15, 57
TOP = 9.5
BOTTOM = -(len(ARMS) - 1) * ROW - 9.5


def wilson(k, n, z=1.959964):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def read():
    rows = {}
    for name, *numbers in LINE.findall(SOURCE.read_text()):
        n, f, f_low, f_high, t, t_low, t_high, both, twisting = map(int, numbers)
        rows[name] = {"n": n, "flips": f, "twists": t, "both": both, "twisting": twisting, "still": t - twisting}
        for k, printed in ((f, (f_low, f_high)), (t, (t_low, t_high))):
            computed = tuple(round(100 * v) for v in wilson(k, n))
            if computed != printed:
                raise ValueError(f"{name}: interval {computed} differs from printed {printed}")
    missing = [key for key, *_ in ARMS if key not in rows]
    if missing:
        raise ValueError(f"arms missing in {SOURCE}: {missing}")
    if {row["n"] for row in rows.values()} != {HIGH}:
        raise ValueError("sample size is not 57 in every arm")
    return rows


def x(panel, value):
    return LEFTS[panel] + PANEL * (value - LOW) / (HIGH - LOW)


def marker(shape, colour, cx, cy):
    style = f"draw={colour}, line width=0.9pt, fill=" + ("white" if "open" in shape else colour)
    if shape == "cross":
        return (
            f"\\draw[{colour}, line width=1.3pt] ({cx - 2.3:.2f},{cy - 2.3:.2f}) -- ++(4.6,4.6)"
            f" ({cx - 2.3:.2f},{cy + 2.3:.2f}) -- ++(4.6,-4.6);"
        )
    if "circle" in shape:
        return f"\\path[{style}] ({cx:.2f},{cy:.2f}) circle[radius=2.3];"
    if shape == "square":
        return f"\\path[{style}] ({cx - 2.1:.2f},{cy - 2.1:.2f}) rectangle ++(4.2,4.2);"
    return f"\\path[{style}] ({cx:.2f},{cy + 3:.2f}) -- ++(3,-3) -- ++(-3,-3) -- ++(-3,3) -- cycle;"


def draw(rows):
    out = []
    for i, (_, label, _, _) in enumerate(ARMS):
        out.append(
            f"\\node[anchor=west, align=left, inner sep=0pt, font=\\fontsize{{7.5}}{{8.5}}\\selectfont]"
            f" at (0,{-i * ROW - 2.5:.1f}) {{{label}}};"
        )
    for panel, title in (("flips", "Flips right"), ("twists", "Twists right")):
        left, right = LEFTS[panel], LEFTS[panel] + PANEL
        out.append(
            f"\\node[anchor=south, inner sep=0pt, font=\\footnotesize\\bfseries]"
            f" at ({(left + right) / 2:.1f},{TOP + 5}) {{{title}}};"
        )
        for tick in (20, 30, 40, 50):
            cx = x(panel, tick)
            out.append(f"\\draw[black!10, line width=0.4pt] ({cx:.2f},{BOTTOM}) -- ({cx:.2f},{TOP});")
        for tick in (20, 30, 40, 50):
            cx = x(panel, tick)
            out.append(f"\\draw[pkvInk, line width=0.4pt] ({cx:.2f},{BOTTOM}) -- ++(0,-2.5);")
            out.append(
                f"\\node[anchor=north, inner sep=0pt, font=\\scriptsize] at ({cx:.2f},{BOTTOM - 4}) {{{tick}}};"
            )
        out.append(f"\\draw[pkvInk, line width=0.4pt] ({left},{BOTTOM}) -- ({right},{BOTTOM});")
        cx = x(panel, rows["constant"][panel])
        out.append(
            f"\\draw[pkvGrey, line width=0.8pt, dash pattern=on 2.5pt off 1.8pt] ({cx:.2f},{BOTTOM}) -- ({cx:.2f},-5);"
        )
        for i, (key, _, colour, shape) in enumerate(ARMS):
            k, n, cy = rows[key][panel], rows[key]["n"], -i * ROW - 2.5
            low, high = (x(panel, n * v) for v in wilson(k, n))
            out.append(
                f"\\draw[{colour}, line width=1pt] ({low:.2f},{cy}) -- ({high:.2f},{cy})"
                f" ({low:.2f},{cy - 1.8}) -- ++(0,3.6) ({high:.2f},{cy - 1.8}) -- ++(0,3.6);"
            )
            out.append(marker(shape, colour, x(panel, k), cy))
            out.append(
                f"\\node[anchor=south, inner sep=0.6pt, fill=white, font=\\scriptsize]"
                f" at ({x(panel, k):.2f},{cy + 3.6}) {{{k}}};"
            )
    out.append(f"\\node[anchor=south, inner sep=0pt, font=\\scriptsize] at (203,{TOP + 5}) {{Twists}};")
    for title, key, cx in COLUMNS:
        weight = "\\bfseries" if key == "both" else ""
        out.append(f"\\node[anchor=south, inner sep=0pt, font=\\scriptsize{weight}] at ({cx},{TOP - 3}) {{{title}}};")
        for i, (arm, *_) in enumerate(ARMS):
            out.append(f"\\node[inner sep=0pt, font=\\footnotesize] at ({cx},{-i * ROW - 2.5}) {{{rows[arm][key]}}};")
    middle = (LEFTS["flips"] + LEFTS["twists"] + PANEL) / 2
    out.append(
        f"\\node[anchor=north, inner sep=0pt, font=\\scriptsize] at ({middle:.1f},{BOTTOM - 14})"
        f" {{Clips with the right count, of 57}};"
    )
    return "\n".join("  " + line for line in out)


CAPTION = r"""\textbf{Body, pictures and both on the same 57 clips (fixed in advance).}
  Clips with the right count, bars: 95\% intervals, dashed: the constant. Right: twists on the 28 clips with a twist and the 29 without, and both counts. No name or catalogue was given. The truth is read from names by AI agents, unchecked. \Cref{tab:testA} adds the predictions."""


def main():
    TARGET.write_text(
        "\\begin{figure}[t]\n  \\centering\n"
        "  \\definecolor{pkvBlue}{HTML}{2F6DB5}\n"
        "  \\definecolor{pkvOrange}{HTML}{D9822B}\n"
        "  \\definecolor{pkvGrey}{HTML}{8A8A8A}\n"
        "  \\definecolor{pkvInk}{HTML}{222222}\n"
        "  \\begin{tikzpicture}[x=1pt, y=1pt, text=pkvInk]\n"
        + draw(read())
        + "\n  \\end{tikzpicture}\n  \\caption{" + CAPTION + "}\n  \\label{fig:pillars}\n\\end{figure}\n"
    )


if __name__ == "__main__":
    main()
