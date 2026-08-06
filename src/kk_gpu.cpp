#include "kk.h"

// ===========================================================================
//              STUDENT TASK — GPU Kamada-Kawai (phase 2)
// ===========================================================================
//
// Implement the energy-minimisation layout on the GPU here. Same output
// contract as the serial kamadaKawai() in kk.cpp: given the APSP distance
// matrix `dist` (n*n), fill x,y (length n) with the node coordinates.
//
// Selected at runtime with `--backend gpu`. Validate quality against the serial
// reference with the KK stress metric:
//     ./build/layout_proxy g.gfa out.json --stress
//
// Plain .cpp forwarding to the serial version for now. Framework: rename to
// .cu for CUDA (+USE_CUDA in CMakeLists.txt), or keep .cpp for SYCL/HIP.
// ===========================================================================

void kamadaKawaiGpu(const Graph& g, const std::vector<int>& dist, std::vector<double>& x,
		std::vector<double>& y) {
	// TODO(student): replace this serial fallback with a GPU implementation.
	kamadaKawai(g, dist, x, y);
}
