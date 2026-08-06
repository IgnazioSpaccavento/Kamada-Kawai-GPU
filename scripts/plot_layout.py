#!/usr/bin/env python3
"""Plot the JSON layout produced by layout_proxy.

Reads the JSON (node coordinates + edges) and draws the graph with matplotlib.

Examples:
    # pipe straight from the proxy
    ./build/layout_proxy data/example.gml | python3 scripts/plot_layout.py

    # from a saved file, write a PNG without opening a window
    ./build/layout_proxy data/example.gml out.json
    python3 scripts/plot_layout.py out.json -o layout.png

Requires: matplotlib  (pip install matplotlib)
"""
import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="Plot a layout_proxy JSON graph.")
    ap.add_argument("input", nargs="?", default="-",
                    help="JSON file from layout_proxy (default: stdin)")
    ap.add_argument("-o", "--output",
                    help="save the figure to this image file (e.g. layout.png)")
    ap.add_argument("--no-show", action="store_true",
                    help="do not open an interactive window")
    ap.add_argument("--no-labels", action="store_true",
                    help="do not draw node labels")
    ap.add_argument("--node-size", type=float, default=300.0,
                    help="marker size for nodes (default: 300)")
    ap.add_argument("--dpi", type=int, default=150, help="output image DPI")
    args = ap.parse_args()

    try:
        import matplotlib
        if args.no_show or args.output:
            matplotlib.use("Agg")  # headless backend
        import matplotlib.pyplot as plt
    except ImportError:
        sys.stderr.write("error: matplotlib is required. Install it with:\n"
                         "    pip install matplotlib\n")
        return 1

    # --- load ---
    if args.input == "-":
        data = json.load(sys.stdin)
    else:
        with open(args.input) as f:
            data = json.load(f)

    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    if not nodes:
        sys.stderr.write("error: no nodes in input JSON\n")
        return 1

    pos = {n["id"]: (n["x"], n["y"]) for n in nodes}

    fig, ax = plt.subplots(figsize=(8, 8))

    # --- edges (drawn first, under the nodes) ---
    for e in edges:
        s, t = e["source"], e["target"]
        if s in pos and t in pos:
            (x0, y0), (x1, y1) = pos[s], pos[t]
            ax.plot([x0, x1], [y0, y1], color="#888888", linewidth=1.0, zorder=1)

    # --- nodes ---
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.scatter(xs, ys, s=args.node_size, c="#1f77b4",
               edgecolors="white", linewidths=1.2, zorder=2)

    # --- labels ---
    if not args.no_labels:
        for n in nodes:
            label = n.get("label") or str(n["id"])
            ax.annotate(label, (n["x"], n["y"]),
                        color="white", ha="center", va="center",
                        fontsize=8, zorder=3)

    algo = data.get("algorithm", "layout")
    title = f"{algo}  —  {len(nodes)} nodes, {len(edges)} edges"
    if data.get("connectedForLayout"):
        title += "  (bridged to connect)"
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.margins(0.1)
    ax.grid(True, linestyle=":", alpha=0.4)

    if args.output:
        fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
        sys.stderr.write(f"saved {args.output}\n")
    if not args.no_show and not args.output:
        plt.show()

    return 0


if __name__ == "__main__":
    sys.exit(main())
