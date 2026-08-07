#pragma once
//
// Minimal undirected graph used by the layout app.
//
#include <string>
#include <utility>
#include <vector>

struct Graph {
	int n = 0;                                    // number of nodes
	std::vector<std::string> label;               // node labels (GFA segment names)
	std::vector<std::pair<int, int>> edges;       // ORIGINAL edges (as read), undirected

	// Working CSR adjacency (original edges + any bridges from makeConnected()).
	// Node i's neighbours are colIdx[rowStart[i] .. rowStart[i+1]).
	std::vector<int> rowStart;
	std::vector<int> colIdx;
	bool madeConnected = false;                   // true if bridge edges were added from the original graph to build the APSP

	long long numOriginalEdges() const { return (long long)edges.size(); }
};

// If the graph is disconnected, add bridge edges (chaining the components) so
// that Kamada-Kawai's precondition — a connected graph with finite pairwise
// distances — holds. Sets g.madeConnected. Bridges are NOT added to g.edges,
// so the reported/plotted edge set stays the original one.
void makeConnected(Graph& g, std::vector<std::pair<int, int>>& workingEdges);

// Build g.rowStart/g.colIdx (undirected CSR) from the given edge list.
void buildCsr(Graph& g, const std::vector<std::pair<int, int>>& workingEdges);
