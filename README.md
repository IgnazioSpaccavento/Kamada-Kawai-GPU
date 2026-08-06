# Layout Proxy — Kamada-Kawai for GFA graphs

A single self-contained app that reads a **GFA** (v1) graph — the Graphical
Fragment Assembly format used for (pan)genome graphs — computes a 2D
**Kamada-Kawai** layout, and prints the node coordinates as JSON.

Kamada-Kawai is reimplemented from OGDF (`SpringEmbedderKK`, BFS variant), so
the app has **no external dependencies**: plain C++17, no OGDF, no COIN.

## Pipeline

```
GFA --> CSR graph (+bridges if disconnected) --> Kamada-Kawai --> JSON

Kamada-Kawai = phase 1: APSP (all-pairs distances)
             + phase 2: energy minimisation
```

- **GFA parser** ([src/gfa.cpp](src/gfa.cpp)): `S` lines -> nodes, `L` lines -> undirected edges.
- **Kamada-Kawai** ([src/kk.cpp](src/kk.cpp)), in two phases:
  - **Phase 1 — APSP** ([src/apsp_cpu.cpp](src/apsp_cpu.cpp) / [src/apsp_gpu.cpp](src/apsp_gpu.cpp)):
    the pairwise distance matrix the layout is built on. Has a GPU seam, selected with `--backend`.
  - **Phase 2 — energy minimisation**: serial (faithful OGDF, one node per step).
    Usually the dominant cost.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Requirements: CMake ≥ 3.16 and a C++17 compiler. 

## Run

```bash
./build/layout_proxy <input.gfa|-> [output.json] [--backend cpu|gpu] [--check] [--stress] [--time]
```

- `--backend cpu|gpu` — APSP implementation (default `cpu`).
- `--check` — verify the chosen-backend APSP matches the CPU oracle bit-for-bit.
- `--stress` — print the KK energy of the layout (for quality comparison).
- `--time` — print per-phase timings (phase 1 APSP vs phase 2 minimisation).
- Output goes to stdout unless a path is given.

```bash
./build/layout_proxy data/example.gfa                    # JSON to stdout
./build/layout_proxy data/example.gfa out.json --time
./build/layout_proxy data/example.gfa --backend gpu --check
```

## GPU acceleration

The task is described in **[STUDENT.md](STUDENT.md)**. In short: the app is the
working serial Kamada-Kawai; the student accelerates it on the GPU.
`src/apsp_gpu.cpp` is a ready seam (phase 1); phase 2 (the energy minimisation
in `src/kk.cpp`) is the dominant cost.

## Output

```json
{
  "algorithm": "kamada-kawai",
  "numNodes": 9,
  "numEdges": 10,
  "connectedForLayout": false,
  "boundingBox": {"minX": ..., "minY": ..., "maxX": ..., "maxY": ...},
  "nodes": [ {"id": 0, "label": "1", "x": 50.7, "y": 58.8}, ... ],
  "edges": [ {"source": 0, "target": 1}, ... ]
}
```

`label` is the GFA segment name; `edges` are the original edges (bridges added
to connect the graph are not included).

## Plotting

```bash
./build/layout_proxy data/example.gfa | python3 scripts/plot_layout.py           # window
./build/layout_proxy data/example.gfa out.json && \
    python3 scripts/plot_layout.py out.json -o layout.png                        # PNG
```

Requires matplotlib (`pip install matplotlib`).

## Test graphs

```bash
python3 scripts/gen_gfa.py 5000 -o big.gfa    # synthetic chain-of-bubbles, 15001 nodes
```

## Notes

- **Connectivity:** Kamada-Kawai needs a connected graph (finite pairwise
  distances). If the input is disconnected the app adds temporary bridge edges
  and reports `"connectedForLayout": true`; `numEdges` still counts only the
  original edges.
- Initial positions are seeded with a fixed RNG, so runs are reproducible.
