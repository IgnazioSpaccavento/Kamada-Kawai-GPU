#pragma once
#include "graph.h"
#include <vector>

// Kamada-Kawai layout — faithful reimplementation of OGDF's SpringEmbedderKK
// (BFS/unweighted variant). Serial: moves the highest-gradient node one
// Newton step at a time. `dist` is the APSP hop matrix (n*n), finite for every
// pair (the graph is made connected first). Fills x,y (resized to n).
void kamadaKawai(const Graph& g, const std::vector<int>& dist, std::vector<double>& x,
		std::vector<double>& y);

// GPU-accelerated Kamada-Kawai — STUDENT TASK (see src/kk_gpu.cpp). Same output
// contract as kamadaKawai; selected with --backend gpu.
// Pass timing=true to print a per-phase breakdown to stderr.
void kamadaKawaiGpu(const Graph& g, const std::vector<int>& dist, std::vector<double>& x,
		std::vector<double>& y, bool timing = false);

// KK energy/stress of a layout: sum_{i<j} k_ij (|p_i-p_j| - l_ij)^2, with
// l_ij = L*d_ij and k_ij = K/d_ij^2. Lower is better. Use it to compare the
// quality of an accelerated layout against this reference.
double kkStress(const Graph& g, const std::vector<int>& dist, const std::vector<double>& x,
	const std::vector<double>& y);
// Note: GPU-local helpers are implemented in `kk_gpu.cu` and are internal to that translation unit.
