#include "apsp.h"

// ===========================================================================
//                        STUDENT TASK — accelerate this
// ===========================================================================
//
// Implement all-pairs shortest paths on the GPU. Keep EXACTLY the same
// contract as apsp_cpu (see apsp.h):
//
//   dist sized n*n;  dist[s*n + t] = hop distance s->t,  0 on diagonal,
//   -1 if unreachable.  Result must match apsp_cpu bit-for-bit.
//
// This function is called by the layout pipeline whenever the app is run with
// `--backend gpu`.
//
// Check correctness / speed at any time:
//     ./build/layout_proxy graph.gfa --backend gpu --check
//     ./build/layout_proxy graph.gfa --backend gpu --time
// Generate large test graphs:
//     python3 scripts/gen_gfa.py 5000 -o big.gfa
//
// ===========================================================================

namespace apsp {

void apsp_gpu(int n, const std::vector<int>& rowStart, const std::vector<int>& colIdx,
		std::vector<int>& dist) {
	// TODO(student): replace this CPU fallback with a real GPU implementation.
	apsp_cpu(n, rowStart, colIdx, dist);
}

} // namespace apsp
