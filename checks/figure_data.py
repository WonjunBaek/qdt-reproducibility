"""Recompute the plotting coordinates for Figure 1 (standard library only).

This is a consistency check for the drawing. The proofs of the thresholds
are in Theorems 2 and 5 and Corollary 6 of the article.
"""
import argparse
from pathlib import Path


def coordinates():
    rows = ["% Figure 1(a): index, support dimension, first separating action count."]
    for i in range(3):
        n = 8 * i + 4
        rows.append(r"\FixedList{%d}{%d}{%d}" % (i, n * 2**(n//2), n+1))
    rows.append("% Figure 1(b): dimension, s(r), t(r) = m(r).")
    for r in range(4, 19):
        s = 5 if r < 6 else 4 if r < 8 else 3
        t = 5 if r < 8 else 4 if r < 16 else 3
        assert (s < t) == (6 <= r <= 15)
        rows.append(r"\Minimum{%d}{%d}{%d}" % (r,s,t))
    return ("\n".join(rows)+"\n").encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="Write a fresh copy instead of comparing.")
    args=parser.parse_args()
    data=coordinates()
    if args.output:
        with args.output.open("xb") as handle:
            handle.write(data)
    else:
        if not __debug__:
            raise RuntimeError("Run without -O.")
        stored=Path(__file__).resolve().parents[1]/"data"/"coordinates.tex"
        if stored.read_bytes()!=data:
            raise ValueError("Plot coordinates differ from the formulas.")
        print("Figure 1: plotted coordinates match the formulas.")
