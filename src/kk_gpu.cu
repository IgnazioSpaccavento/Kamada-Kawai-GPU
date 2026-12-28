#include "kk.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

#define BLOCKSIZE 256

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

// Faithful port of ogdf::SpringEmbedderKK (BFS/unweighted variant). Symbols
// mirror the OGDF source: K (strength constant), L (desired unit length),
// l_ij = L*d_ij (desired distance), k_ij = K/d_ij^2 (spring strength).
namespace {

constexpr double K = 5.0;
constexpr double TOL = 0.001;
constexpr double DIST_FACTOR = 2.0;
constexpr int G_IT_BASE = 50;
constexpr int G_IT_FACTOR = 16;
constexpr double NODE_W = 10.0;
constexpr double NODE_H = 10.0;
constexpr double EPS = 1e-12;

struct Dpair {
	double x = 0.0, y = 0.0;
};

struct Cand{
	double val;
	int idx;
};

__host__ __device__ Dpair parDer(int m, int u, int n, const double *x,
		const double *y, const int *dist, double L) {
	if (m == u) {
		return {};
	}
	const double d_mu = (double)dist[(size_t)m * n + u];
	const double dx = x[m] - x[u];
	const double dy = y[m] - y[u];
	double dd = std::sqrt(dx * dx + dy * dy);
	if (dd < EPS) {
		dd = EPS;
	}
	const double l_mu = L * d_mu;
	const double k_mu = K / (d_mu * d_mu);
	Dpair r;
	r.x = k_mu * (dx - l_mu * dx / dd);
	r.y = k_mu * (dy - l_mu * dy / dd);
	return r;
}

__host__ __device__ Dpair parDers(int v, int n, const double *x, const double *y,
		const int *dist, double L) {
	Dpair res;
	for (int u = 0; u < n; ++u) {
		const Dpair p = parDer(v, u, n, x, y, dist, L);
		res.x += p.x;
		res.y += p.y;
	}
	return res;
}

inline double norm(const Dpair& p) { return std::sqrt(p.x * p.x + p.y * p.y); }

//This function assigns random but deterministic (because the seed is fixed) to all the nodes, but insize the square [0, n] x [0, n]
void seedPositions(int n, std::vector<double>& x, std::vector<double>& y) {
	x.assign(n, 0.0);
	y.assign(n, 0.0);
	std::mt19937 rng(42); // fixed seed -> reproducible
	std::uniform_real_distribution<double> unif(0.0, (double)n);
	for (int i = 0; i < n; ++i) {
		x[i] = unif(rng);
		y[i] = unif(rng);
	}
}

double computeL(const Graph& g, const std::vector<int>& dist) {
	const int n = g.n;
	int maxDist = 0;
	for (size_t i = 0; i < dist.size(); ++i) {
		maxDist = std::max(maxDist, dist[i]);
	}
	if (maxDist <= 0) {
		return 1.0;
	}
	double swidth = n * NODE_W, sheight = n * NODE_H;
	const double sroot = (double)maxDist;
	swidth /= sroot;
	sheight /= sroot;
	double Lzero = std::max(2.0 * sroot, 2.0 * (swidth + sheight));
	Lzero = std::max((double)n, 2.0 * Lzero); // bounding box of seeded positions is [0,n]
	return Lzero / maxDist;
}

void scaleLayout(const Graph& g, std::vector<double>& x, std::vector<double>& y) {
	const double halfDiag = std::sqrt(NODE_W * NODE_W + NODE_H * NODE_H);
	double maxFac = 0.0;
	for (int u = 0; u < g.n; ++u) {
		for (int e = g.rowStart[u]; e < g.rowStart[u + 1]; ++e) {
			const int v = g.colIdx[e];
			if (v <= u) {
				continue;
			}
			const double dx = x[u] - x[v];
			const double dy = y[u] - y[v];
			const double elen = std::sqrt(dx * dx + dy * dy);
			if (elen > 0.0001) {
				maxFac = std::max(maxFac, DIST_FACTOR * halfDiag / elen);
			}
		}
	}
	if (maxFac > 1.0) {
		for (int i = 0; i < g.n; ++i) {
			x[i] *= maxFac;
			y[i] *= maxFac;
		}
	}
}

} // namespace

__global__ void computeAllGradients_gpu(Dpair *d_partial, int n, int *d_dist, double *d_x, double *d_y, const double L){

	int i = threadIdx.x + blockIdx.x * blockDim.x;

	if(i >= n)
		return;

	d_partial[i] = parDers(i, n, d_x, d_y, d_dist, L);

}

__global__ void hessian_gpu(double *d_H, const int *d_dist, const double *d_x, const double *d_y, Dpair *d_pPartial, const int best_m, const int n, const double L){

	int tid = threadIdx.x;
	int v = tid + blockIdx.x * blockDim.x;
	__shared__ double3 s[BLOCKSIZE];

	double3 h = make_double3(0.0, 0.0, 0.0);
	if (v < n) {
		Dpair p;
		if (v != best_m) {
			const double xd = d_x[best_m] - d_x[v];
			const double yd = d_y[best_m] - d_y[v];
			double dd = std::sqrt(xd * xd + yd * yd);
			if (dd < EPS) {
				dd = EPS;
			}
			const double dd3 = dd * dd * dd;
			const double d_mv = (double)d_dist[(size_t)best_m * n + v];
			const double k = K / (d_mv * d_mv);
			const double l = L * d_mv;

			h.x = k * (1 - l * yd * yd / dd3);
			h.y = k * l * xd * yd / dd3;
			h.z = k * (1 - l * xd * xd / dd3);

			p = parDer(v, best_m, n, d_x, d_y, d_dist, L);
		}
		d_pPartial[v] = p;
	}

	s[tid] = h;

	for (int half = BLOCKSIZE / 2; half > 0; half /= 2) {
		__syncthreads();
		if (tid < half) {
			s[tid].x += s[tid + half].x;
			s[tid].y += s[tid + half].y;
			s[tid].z += s[tid + half].z;
		}
	}

	if (tid == 0) {
		atomicAdd(&d_H[0], s[0].x);
		atomicAdd(&d_H[1], s[0].y);
		atomicAdd(&d_H[2], s[0].z);
	}

}

__global__ void newMax_gpu(Dpair *d_partial, Cand *d_newBest_m, const int old_p, const Dpair *d_pPartial,
						const double *d_x, const double *d_y, const int *d_dist, const double L, const int n){

	int tid = threadIdx.x;
	int v = tid + blockIdx.x * blockDim.x;

	__shared__ Cand s[BLOCKSIZE];

	// -1 can never win: norms are always >= 0
	s[tid].val = -1.0;
	s[tid].idx = -1;

	if (v < n) {
		const Dpair after = parDer(v, old_p, n, d_x, d_y, d_dist, L);

		d_partial[v].x += after.x - d_pPartial[v].x;
		d_partial[v].y += after.y - d_pPartial[v].y;

		s[tid].val = std::sqrt(d_partial[v].x * d_partial[v].x + d_partial[v].y * d_partial[v].y);
		s[tid].idx = v;
	}

	for(int half = BLOCKSIZE/2; half > 0; half /=2){
		__syncthreads();
		if(tid < half && s[tid + half].val > s[tid].val){
			s[tid].val = s[tid + half].val;
			s[tid].idx = s[tid + half].idx;
		}
	}

	if (tid == 0)
		d_newBest_m[blockIdx.x] = s[0];

}

void kamadaKawaiGpu(const Graph& g, const std::vector<int>& dist, std::vector<double>& x, std::vector<double>& y, bool timing) {

	const int n = g.n;
	seedPositions(n, x, y);
	if (n <= 1) {
		return;
	}
	const double L = computeL(g, dist);

	std::vector<Dpair> partial(n);

	double delta_m = 0.0;
	int best_m = 0;

	Dpair *d_partial;
	cudaMalloc(&d_partial, n * sizeof(Dpair));

	int *d_dist;
	cudaMalloc(&d_dist, (size_t)n * n * sizeof(int));

	double *d_x, *d_y;
	cudaMalloc(&d_x, n * sizeof(double));
	cudaMalloc(&d_y, n * sizeof(double));

	int gridSize = (n + BLOCKSIZE - 1) / BLOCKSIZE;

	Dpair *d_pPartial;
	cudaMalloc(&d_pPartial, n * sizeof(Dpair));

	double *d_H;
	cudaMalloc(&d_H, 3 * sizeof(double));

	Cand *d_newBest_m;
	cudaMalloc(&d_newBest_m, gridSize * sizeof(Cand));
	std::vector<Cand> candidate(gridSize);

	// cudaEvent_t for GPU kernel/transfer timings; chrono for CPU-side work
	cudaEvent_t ev0, ev1;
	if (timing) {
		cudaEventCreate(&ev0);
		cudaEventCreate(&ev1);
	}

	// synchronize ev1 and return elapsed ms since ev0
	auto evMs = [&](cudaEvent_t s, cudaEvent_t t) -> float {
		float ms = 0.f;
		cudaEventSynchronize(t);
		cudaEventElapsedTime(&ms, s, t);
		return ms;
	};

	float h2d_init_ms    = 0.f;   // initial H2D: dist, x, y
	float init_grad_ms   = 0.f;   // computeAllGradients_gpu
	float d2h_init_ms    = 0.f;   // initial D2H: full partial array
	float hessian_ms     = 0.f;   // hessian_gpu accumulated
	float newmax_ms      = 0.f;   // newMax_gpu accumulated
	float loop_xfer_ms   = 0.f;   // all H2D + D2H inside the main loop
	float cpu_parders_ms = 0.f;   // CPU parDers (O(n) per iteration)
	int   n_iters        = 0;

	if (timing) cudaEventRecord(ev0);
	cudaMemcpy(d_dist, dist.data(), (size_t)n * n * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(d_x, x.data(), n * sizeof(double), cudaMemcpyHostToDevice);
	cudaMemcpy(d_y, y.data(), n * sizeof(double), cudaMemcpyHostToDevice);
	if (timing) { cudaEventRecord(ev1); h2d_init_ms = evMs(ev0, ev1); }

	if (timing) cudaEventRecord(ev0);
	computeAllGradients_gpu<<<gridSize, BLOCKSIZE>>>(d_partial, n, d_dist, d_x, d_y, L);
	if (timing) { cudaEventRecord(ev1); init_grad_ms = evMs(ev0, ev1); }

	// D2H: full partial array needed to find initial best_m on CPU
	if (timing) cudaEventRecord(ev0);
	cudaMemcpy(partial.data(), d_partial, n * sizeof(Dpair), cudaMemcpyDeviceToHost);
	if (timing) { cudaEventRecord(ev1); d2h_init_ms = evMs(ev0, ev1); }

	for (int v = 0; v < n; ++v) {
		const double dv = norm(partial[v]);
		if (dv > delta_m) {
			delta_m = dv;
			best_m = v;
		}
	}

	int globalIt = G_IT_BASE + G_IT_FACTOR * n;

	while (globalIt-- > 0 && delta_m >= TOL) {
		++n_iters;

		// hessian_gpu: Hessian reduction + per-node pPartial
		cudaMemset(d_H, 0, 3 * sizeof(double));
		if (timing) cudaEventRecord(ev0);
		hessian_gpu<<<gridSize, BLOCKSIZE>>>(d_H, d_dist, d_x, d_y, d_pPartial, best_m, n, L);
		if (timing) { cudaEventRecord(ev1); hessian_ms += evMs(ev0, ev1); }

		double H[3];
		if (timing) cudaEventRecord(ev0);
		cudaMemcpy(H, d_H, 3 * sizeof(double), cudaMemcpyDeviceToHost);
		if (timing) { cudaEventRecord(ev1); loop_xfer_ms += evMs(ev0, ev1); }

		//Resolve the Newton's system (with Cramer rule)
		const double dxx = H[0], dxy = H[1], dyx = H[1], dyy = H[2];
		const double dE_dx = partial[best_m].x;
		const double dE_dy = partial[best_m].y;
		const double denom1 = dxx * dyy - dxy * dyx;
		const double denom2 = dyx * dxy - dxx * dyy;
		const double delta_x = (denom1 != 0.0) ? (dxy * dE_dy - dyy * dE_dx) / denom1 : 0.0;
		const double delta_y = (denom2 != 0.0) ? (dxx * dE_dy - dyx * dE_dx) / denom2 : 0.0;

		//Move best_m
		x[best_m] += delta_x;
		y[best_m] += delta_y;

		if (timing) cudaEventRecord(ev0);
		cudaMemcpy(d_x + best_m, &x[best_m], sizeof(double), cudaMemcpyHostToDevice);
		cudaMemcpy(d_y + best_m, &y[best_m], sizeof(double), cudaMemcpyHostToDevice);
		if (timing) { cudaEventRecord(ev1); loop_xfer_ms += evMs(ev0, ev1); }

		// CPU parDers for best_m (O(n) work — potential bottleneck)
		auto t_cpu = std::chrono::steady_clock::now();
		partial[best_m] = parDers(best_m, n, x.data(), y.data(), dist.data(), L);
		delta_m = norm(partial[best_m]);
		if (timing) cpu_parders_ms += std::chrono::duration<float, std::milli>(
			std::chrono::steady_clock::now() - t_cpu).count();

		if (timing) cudaEventRecord(ev0);
		cudaMemcpy(d_partial + best_m, &partial[best_m], sizeof(Dpair), cudaMemcpyHostToDevice);
		if (timing) { cudaEventRecord(ev1); loop_xfer_ms += evMs(ev0, ev1); }

		const int old_p = best_m;

		// newMax_gpu: update gradients + find new maximum
		if (timing) cudaEventRecord(ev0);
		newMax_gpu<<<gridSize, BLOCKSIZE>>>(d_partial, d_newBest_m, old_p, d_pPartial, d_x, d_y, d_dist, L, n);
		if (timing) { cudaEventRecord(ev1); newmax_ms += evMs(ev0, ev1); }

		// D2H: per-block candidate maximums
		if (timing) cudaEventRecord(ev0);
		cudaMemcpy(candidate.data(), d_newBest_m, gridSize * sizeof(Cand), cudaMemcpyDeviceToHost);
		if (timing) { cudaEventRecord(ev1); loop_xfer_ms += evMs(ev0, ev1); }

		for(Cand c : candidate){
			if(c.val > delta_m){
				best_m = c.idx;
				delta_m = c.val;
			}
		}

		cudaMemcpy(&partial[best_m], d_partial + best_m, sizeof(Dpair), cudaMemcpyDeviceToHost);
	}

	if (timing) {
		const float total_kernel   = init_grad_ms + hessian_ms + newmax_ms;
		const float total_transfer = h2d_init_ms + d2h_init_ms + loop_xfer_ms;
		const float avg = (n_iters > 0) ? (float)n_iters : 1.f;

		fprintf(stderr, "\n=== KK GPU Timing Breakdown (n=%d, iters=%d) ===\n", n, n_iters);
		fprintf(stderr, "  [Init] H2D dist+x+y:              %8.2f ms\n",   h2d_init_ms);
		fprintf(stderr, "  [Init] computeAllGradients_gpu:   %8.2f ms\n",   init_grad_ms);
		fprintf(stderr, "  [Init] D2H partial array:         %8.2f ms\n",   d2h_init_ms);
		fprintf(stderr, "  [Loop] hessian_gpu:               %8.2f ms total  (%6.3f ms/iter)\n",
			hessian_ms, hessian_ms / avg);
		fprintf(stderr, "  [Loop] newMax_gpu:                %8.2f ms total  (%6.3f ms/iter)\n",
			newmax_ms, newmax_ms / avg);
		fprintf(stderr, "  [Loop] H2D + D2H transfers:       %8.2f ms total  (%6.3f ms/iter)\n",
			loop_xfer_ms, loop_xfer_ms / avg);
		fprintf(stderr, "  [Loop] CPU parDers (Newton):      %8.2f ms total  (%6.3f ms/iter)\n",
			cpu_parders_ms, cpu_parders_ms / avg);
		fprintf(stderr, "  ---\n");
		fprintf(stderr, "  Total GPU kernel time:            %8.2f ms\n", total_kernel);
		fprintf(stderr, "  Total H2D+D2H time:               %8.2f ms\n", total_transfer);
		fprintf(stderr, "  Total CPU compute (loop only):    %8.2f ms\n", cpu_parders_ms);
		fprintf(stderr, "================================================\n\n");

		cudaEventDestroy(ev0);
		cudaEventDestroy(ev1);
	}

	cudaFree(d_x);
	cudaFree(d_y);
	cudaFree(d_partial);
	cudaFree(d_dist);
	cudaFree(d_H);
	cudaFree(d_pPartial);
	cudaFree(d_newBest_m);

	scaleLayout(g, x, y);
}
