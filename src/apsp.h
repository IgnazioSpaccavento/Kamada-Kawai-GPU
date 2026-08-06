#pragma once
//
// All-Pairs Shortest Paths — the GPU acceleration seam of this app.
//
// Kamada-Kawai needs the graph-theoretic distance between every pair of nodes.
// That is computed here from the CSR adjacency. This is THE hotspot the student
// accelerates on the GPU; the layout code (kk.cpp) consumes the result, so a
// faster apsp_gpu() speeds up the whole app end to end.
//
#include <vector>

namespace apsp {

// Contract (both backends):
//   dist is resized to n*n;  dist[s*n + t] = #hops on a shortest path s->t,
//   0 on the diagonal, -1 if unreachable. Unweighted (1 hop per edge).
// Input graph is CSR: node i's neighbours are colIdx[rowStart[i]..rowStart[i+1]).

// Reference CPU implementation (multi-source BFS). Correctness ORACLE.
void apsp_cpu(int n, const std::vector<int>& rowStart, const std::vector<int>& colIdx,
		std::vector<int>& dist);

// GPU implementation — STUDENT TASK (see apsp_gpu.cpp). Same contract.
void apsp_gpu(int n, const std::vector<int>& rowStart, const std::vector<int>& colIdx,
		std::vector<int>& dist);

} // namespace apsp
