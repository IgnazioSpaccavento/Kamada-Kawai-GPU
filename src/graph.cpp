#include "graph.h"

namespace {

// Union-find for connected components.
int findRoot(std::vector<int>& parent, int x) {
	while (parent[x] != x) {
		parent[x] = parent[parent[x]]; // path halving
		x = parent[x];
	}
	return x;
}

} // namespace

void makeConnected(Graph& g, std::vector<std::pair<int, int>>& workingEdges) {
	const int n = g.n;
	std::vector<int> parent(n);
	for (int i = 0; i < n; ++i) {
		parent[i] = i;
	}
	for (const auto& e : workingEdges) {
		const int a = findRoot(parent, e.first);
		const int b = findRoot(parent, e.second);
		if (a != b) {
			parent[a] = b;
		}
	}
	// One representative per component; chain them with bridge edges.
	int firstRep = -1;
	for (int i = 0; i < n; ++i) {
		if (findRoot(parent, i) == i) { // i is a component root
			if (firstRep < 0) {
				firstRep = i;
			} else {
				workingEdges.emplace_back(firstRep, i);
				g.madeConnected = true;
			}
		}
	}
}

void buildCsr(Graph& g, const std::vector<std::pair<int, int>>& workingEdges) {
	const int n = g.n;
	std::vector<int> deg(n, 0);
	for (const auto& e : workingEdges) {
		deg[e.first]++;
		deg[e.second]++;
	}
	g.rowStart.assign(n + 1, 0);
	for (int i = 0; i < n; ++i) {
		g.rowStart[i + 1] = g.rowStart[i] + deg[i];
	}
	g.colIdx.assign((size_t)g.rowStart[n], 0);
	std::vector<int> cursor(g.rowStart.begin(), g.rowStart.end() - 1);
	for (const auto& e : workingEdges) {
		g.colIdx[cursor[e.first]++] = e.second;
		g.colIdx[cursor[e.second]++] = e.first;
	}
}
