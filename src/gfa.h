#pragma once
#include "graph.h"
#include <string>

// Read a GFA (v1) file (or stdin if path == "-") into g: 'S' lines become
// nodes, 'L' lines become undirected edges. Sequences, orientations, overlaps
// and other record types (H, P, C, comments) are ignored. Returns false on
// failure or if no segments were found.
bool readGfa(const std::string& path, Graph& g);
