# Student task: GPU-accelerate the layout

The app computes a **serial** Kamada-Kawai layout of a GFA graph
([src/kk.cpp](src/kk.cpp), a faithful reimplementation of OGDF's
`SpringEmbedderKK`). Your job is to accelerate it on the **GPU**.

## Profile first

Kamada-Kawai has two internal phases (APSP is a phase *of* KK). Measure the
split on your graphs:

```bash
python3 scripts/gen_gfa.py 600 -o g.gfa
./build/layout_proxy g.gfa out.json --time
# [KK phase1] apsp(cpu)=...ms   [KK phase2] minimize=...ms   total=...ms
```

- **Phase 1 — APSP** (all-pairs shortest paths): the distance matrix.
- **Phase 2 — energy minimisation** ([src/kk.cpp](src/kk.cpp)): moving the
  nodes. Usually the dominant cost.

## APSP — a ready seam

Phase 1 already has a CPU reference and a GPU stub. Edit
**[src/apsp_gpu.cpp](src/apsp_gpu.cpp)** (`apsp::apsp_gpu`); the contract is in
[src/apsp.h](src/apsp.h). APSP is deterministic, so it is validated
**bit-for-bit**:

```bash
./build/layout_proxy g.gfa --backend gpu --check
```

## Phase 2 — the energy minimisation

This is usually where the time is. The serial reference is
[src/kk.cpp](src/kk.cpp) (`kamadaKawai`); the insertion point for your GPU code
is **[src/kk_gpu.cpp](src/kk_gpu.cpp)** (`kamadaKawaiGpu`), selected with
`--backend gpu`. It currently just calls the serial version — replace it with
your implementation (the algorithm and its parallelisation are up to you).

Validate the quality of the accelerated layout against the serial reference
with the KK **stress** metric (lower is better):

```bash
./build/layout_proxy g.gfa out.json --stress                    # serial reference stress
./build/layout_proxy g.gfa out.json --backend gpu --stress      # your GPU layout stress
```

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

