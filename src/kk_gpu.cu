#include "kk.h"

#include <algorithm>
#include <cmath>
#include <random>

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

// Contribution of vertex u to the first partial derivatives (dE/dx_m, dE/dy_m)
// of vertex m.
inline Dpair parDer(int m, int u, int n, const std::vector<double>& x,
		const std::vector<double>& y, const std::vector<int>& dist, double L) {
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

inline Dpair parDers(int v, int n, const std::vector<double>& x, const std::vector<double>& y,
		const std::vector<int>& dist, double L) {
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


void kamadaKawaiGpu(const Graph& g, const std::vector<int>& dist, std::vector<double>& x, std::vector<double>& y) {
	
	const int n = g.n;
	seedPositions(n, x, y);
	if (n <= 1) {
		return;
	}
	const double L = computeL(g, dist);

	std::vector<Dpair> partial(n);
	double delta_m = 0.0;
	int best_m = 0;

	//TODO: Eliminerei questo for con un kernel 
	for (int v = 0; v < n; ++v) {
		partial[v] = parDers(v, n, x, y, dist, L);
		const double dv = norm(partial[v]);
		if (dv > delta_m) {
			delta_m = dv;
			best_m = v;
		}
	}

	int globalIt = G_IT_BASE + G_IT_FACTOR * n;
	std::vector<Dpair> pPartials(n);
	while (globalIt-- > 0 && delta_m >= TOL) {
		for (int v = 0; v < n; ++v) {
			pPartials[v] = parDer(v, best_m, n, x, y, dist, L);
		}

		//TODO: Eliminei questo con un kernel
		//Hessiana
		double dxx = 0, dxy = 0, dyx = 0, dyy = 0;
		for (int v = 0; v < n; ++v) {
			if (v == best_m) {
				continue;
			}
			const double xd = x[best_m] - x[v];
			const double yd = y[best_m] - y[v];
			double dd = std::sqrt(xd * xd + yd * yd);
			if (dd < EPS) {
				dd = EPS;
			}
			const double dd3 = dd * dd * dd;
			const double d_mv = (double)dist[(size_t)best_m * n + v];
			const double k = K / (d_mv * d_mv);
			const double l = L * d_mv;
			dxx += k * (1 - l * yd * yd / dd3);
			dxy += k * l * xd * yd / dd3;
			dyx += k * l * xd * yd / dd3;
			dyy += k * (1 - l * xd * xd / dd3);
		}

		//Resolve the Newton's system (with Cramer rule)
		const double dE_dx = partial[best_m].x;
		const double dE_dy = partial[best_m].y;
		const double denom1 = dxx * dyy - dxy * dyx;
		const double denom2 = dyx * dxy - dxx * dyy;
		const double delta_x = (denom1 != 0.0) ? (dxy * dE_dy - dyy * dE_dx) / denom1 : 0.0;
		const double delta_y = (denom2 != 0.0) ? (dxx * dE_dy - dyx * dE_dx) / denom2 : 0.0;

		//Move best_m
		x[best_m] += delta_x;
		y[best_m] += delta_y;

		//Calculate the gradient
		partial[best_m] = parDers(best_m, n, x, y, dist, L);
		delta_m = norm(partial[best_m]);

		//TODO: Parallelizzerei questo con uno stripe, quindi facedno eseguire a ogni thread più cicli in modo tale che ogni thread abbia un massimo e poi trovo il massimo dei massimi
		const int old_p = best_m;
		for (int v = 0; v < n; ++v) {
			const Dpair after = parDer(v, old_p, n, x, y, dist, L);
			partial[v].x += after.x - pPartials[v].x;
			partial[v].y += after.y - pPartials[v].y;
			const double d = norm(partial[v]);
			if (d > delta_m) {
				delta_m = d;
				best_m = v;
			}
		}
	}
	scaleLayout(g, x, y);
}

static double kkStressGpu(const Graph& g, const std::vector<int>& dist, const std::vector<double>& x,
	const std::vector<double>& y) {
	const int n = g.n;
	const double L = computeL(g, dist);
	double stress = 0.0;
	for (int i = 0; i < n; ++i) {
		for (int j = i + 1; j < n; ++j) {
			const double d = (double)dist[(size_t)i * n + j];
			if (d <= 0) {
				continue;
			}
			const double dx = x[i] - x[j];
			const double dy = y[i] - y[j];
			const double dij = std::sqrt(dx * dx + dy * dy);
			const double lij = L * d;
			const double kij = K / (d * d);
			const double diff = dij - lij;
			stress += kij * diff * diff;
		}
	}
	return stress;
}

