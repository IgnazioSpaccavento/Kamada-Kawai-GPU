/**
 * Layout Proxy App
 * ----------------
 * Full Kamada-Kawai graph layout for GFA (pan)genome graphs, self-contained
 * (Kamada-Kawai reimplemented from OGDF; no external libraries).
 *
 * Pipeline:  read GFA -> build CSR (connect if needed) -> APSP -> Kamada-Kawai
 *            -> JSON with node coordinates.
 *
 * The APSP step is the GPU acceleration seam (src/apsp_gpu.cpp): choose the
 * backend with --backend cpu|gpu.
 *
 * Usage:
 *   layout_proxy <input.gfa|-> [output.json] [--backend cpu|gpu] [--check] [--time]
 *     --backend cpu|gpu   APSP implementation to use (default: cpu)
 *     --check             run APSP on both backends and verify they match
 *     --time              print per-stage timings to stderr
 *   Output goes to stdout unless a path is given.
 */

#include "apsp.h"
#include "gfa.h"
#include "graph.h"
#include "kk.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <ostream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
	return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string jsonEscape(const std::string& s) {
	std::string out;
	out.reserve(s.size() + 2);
	for (char c : s) {
		switch (c) {
		case '"': out += "\\\""; break;
		case '\\': out += "\\\\"; break;
		case '\n': out += "\\n"; break;
		case '\r': out += "\\r"; break;
		case '\t': out += "\\t"; break;
		default: out += c; break;
		}
	}
	return out;
}

void writeJSON(std::ostream& os, const Graph& g, const std::vector<double>& x,
		const std::vector<double>& y) {
	double minX = 0, maxX = 0, minY = 0, maxY = 0;
	if (g.n > 0) {
		minX = maxX = x[0];
		minY = maxY = y[0];
		for (int i = 0; i < g.n; ++i) {
			minX = std::min(minX, x[i]);
			maxX = std::max(maxX, x[i]);
			minY = std::min(minY, y[i]);
			maxY = std::max(maxY, y[i]);
		}
	}
	os << "{\n";
	os << "  \"algorithm\": \"kamada-kawai\",\n";
	os << "  \"numNodes\": " << g.n << ",\n";
	os << "  \"numEdges\": " << g.numOriginalEdges() << ",\n";
	os << "  \"connectedForLayout\": " << (g.madeConnected ? "true" : "false") << ",\n";
	os << "  \"boundingBox\": {\"minX\": " << minX << ", \"minY\": " << minY
	   << ", \"maxX\": " << maxX << ", \"maxY\": " << maxY << "},\n";

	os << "  \"nodes\": [\n";
	for (int i = 0; i < g.n; ++i) {
		os << "    {\"id\": " << i;
		if (i < (int)g.label.size() && !g.label[i].empty()) {
			os << ", \"label\": \"" << jsonEscape(g.label[i]) << "\"";
		}
		os << ", \"x\": " << x[i] << ", \"y\": " << y[i] << "}";
		os << (i + 1 < g.n ? ",\n" : "\n");
	}
	os << "  ],\n";

	os << "  \"edges\": [\n";
	for (size_t i = 0; i < g.edges.size(); ++i) {
		os << "    {\"source\": " << g.edges[i].first << ", \"target\": " << g.edges[i].second
		   << "}" << (i + 1 < g.edges.size() ? ",\n" : "\n");
	}
	os << "  ]\n";
	os << "}\n";
}

} // namespace

int main(int argc, char** argv) {
	std::string input, output = "-", backend = "cpu";
	bool check = false, timing = false, stress = false;
	for (int i = 1; i < argc; ++i) {
		const std::string a = argv[i];
		if (a == "--backend" && i + 1 < argc) {
			backend = argv[++i];
		} else if (a == "--check") {
			check = true;
		} else if (a == "--time") {
			timing = true;
		} else if (a == "--stress") {
			stress = true;
		} else if (!a.empty() && a[0] == '-' && a != "-") {
			std::cerr << "Unknown option: " << a << "\n";
			return 2;
		} else if (input.empty()) {
			input = a;
		} else {
			output = a;
		}
	}
	if (input.empty()) {
		std::cerr << "Usage: " << argv[0]
				  << " <input.gfa|-> [output.json] [--backend cpu|gpu]"
				  << " [--check] [--stress] [--time]\n";
		return 2;
	}
	if (backend != "cpu" && backend != "gpu") {
		std::cerr << "Unknown backend '" << backend << "' (use cpu|gpu).\n";
		return 2;
	}

	Graph g;
	if (!readGfa(input, g)) {
		std::cerr << "Error: could not read a GFA graph from '" << input << "'.\n";
		return 1;
	}

	// Build working adjacency (original edges + bridges to make it connected).
	std::vector<std::pair<int, int>> workingEdges = g.edges;
	makeConnected(g, workingEdges);
	buildCsr(g, workingEdges);

	// --- APSP (the GPU seam) ---
	std::vector<int> dist;
	auto t0 = Clock::now();
	if (backend == "gpu") {
		apsp::apsp_gpu(g.n, g.rowStart, g.colIdx, dist);
	} else {
		apsp::apsp_cpu(g.n, g.rowStart, g.colIdx, dist);
	}
	const double apspMs = ms_since(t0);

	if (check) {
		std::vector<int> ref;
		apsp::apsp_cpu(g.n, g.rowStart, g.colIdx, ref);
		if (ref != dist) {
			std::cerr << "CHECK FAILED: '" << backend << "' APSP differs from CPU oracle.\n";
			return 1;
		}
		std::cerr << "CHECK OK: '" << backend << "' APSP matches CPU oracle.\n";
	}

	// --- layout: phase 2 (energy minimisation) ---
	std::vector<double> x, y;
	t0 = Clock::now();
	if (backend == "gpu") {
		kamadaKawaiGpu(g, dist, x, y, timing);
	} else {
		kamadaKawai(g, dist, x, y);
	}
	const double minimizeMs = ms_since(t0);

	if (timing) {
		// Both phases together ARE Kamada-Kawai: phase 1 = APSP (distances),
		// phase 2 = energy minimisation.
		std::cerr << "nodes=" << g.n << " edges=" << g.numOriginalEdges()
				  << "  [KK phase1] apsp(" << backend << ")=" << apspMs
				  << "ms  [KK phase2] minimize=" << minimizeMs
				  << "ms  total=" << (apspMs + minimizeMs) << "ms\n";
	}
	if (stress) {
		std::cerr << "stress=" << kkStress(g, dist, x, y) << "\n";
	}

	if (output == "-") {
		writeJSON(std::cout, g, x, y);
	} else {
		std::ofstream os(output);
		if (!os) {
			std::cerr << "Error: could not open output file '" << output << "'.\n";
			return 1;
		}
		writeJSON(os, g, x, y);
		std::cerr << "Wrote layout for " << g.n << " nodes to '" << output << "'.\n";
	}
	return 0;
}
