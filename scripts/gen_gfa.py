#!/usr/bin/env python3
"""Generate a synthetic pangenome-style GFA (v1): a chain of variation bubbles.

Each bubble is  prev -> {a, b} -> merge , chained end to end. With B bubbles
the graph has 3*B+1 nodes and 4*B edges, is connected, and has a large
diameter (~2*B) -- a realistic shape for stressing APSP.

Usage:
    python3 scripts/gen_gfa.py <num_bubbles> [-o out.gfa]
    python3 scripts/gen_gfa.py 5000 -o big.gfa      # 15001 nodes
"""
import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bubbles", type=int, help="number of variation bubbles")
    ap.add_argument("-o", "--output", help="output file (default: stdout)")
    args = ap.parse_args()
    if args.bubbles < 1:
        sys.stderr.write("num_bubbles must be >= 1\n")
        return 2

    nid = 1
    def new_seg():
        nonlocal nid
        s = nid
        nid += 1
        return s

    links = []
    prev = new_seg()          # chain start
    for _ in range(args.bubbles):
        a, b, m = new_seg(), new_seg(), new_seg()
        links += [(prev, a), (prev, b), (a, m), (b, m)]
        prev = m

    out = open(args.output, "w") if args.output else sys.stdout
    out.write("H\tVN:Z:1.0\n")
    for i in range(1, nid):
        out.write(f"S\t{i}\tACGT\n")
    for u, v in links:
        out.write(f"L\t{u}\t+\t{v}\t+\t0M\n")
    if args.output:
        out.close()
        sys.stderr.write(f"wrote {nid - 1} nodes, {len(links)} edges to {args.output}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
