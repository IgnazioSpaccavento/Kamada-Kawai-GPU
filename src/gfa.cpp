#include "gfa.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_map>

bool readGfa(const std::string& path, Graph& g) {
	std::ifstream fileStream;
	std::istream* is = &std::cin;
	if (path != "-") {
		fileStream.open(path);
		if (!fileStream.good()) {
			return false;
		}
		is = &fileStream;
	}

	std::unordered_map<std::string, int> id;
	auto nodeFor = [&](const std::string& name) -> int {
		auto it = id.find(name);
		if (it != id.end()) {
			return it->second;
		}
		const int v = (int)g.label.size();
		id.emplace(name, v);
		g.label.push_back(name);
		return v;
	};

	std::string line;
	bool sawRecord = false;
	while (std::getline(*is, line)) {
		if (!line.empty() && line.back() == '\r') {
			line.pop_back(); // tolerate CRLF
		}
		if (line.empty()) {
			continue;
		}
		const char type = line[0];
		if (type == 'S') {
			// S <name> <sequence> [tags...]
			std::istringstream ss(line);
			std::string tok, name;
			std::getline(ss, tok, '\t');
			if (std::getline(ss, name, '\t') && !name.empty()) {
				nodeFor(name);
				sawRecord = true;
			}
		} else if (type == 'L') {
			// L <from> <fromOrient> <to> <toOrient> <overlap> [tags...]
			std::istringstream ss(line);
			std::string tok, from, orient, to;
			std::getline(ss, tok, '\t');
			std::getline(ss, from, '\t');
			std::getline(ss, orient, '\t');
			std::getline(ss, to, '\t');
			if (!from.empty() && !to.empty()) {
				g.edges.emplace_back(nodeFor(from), nodeFor(to));
				sawRecord = true;
			}
		}
		// H / P / C / '#' and unknown record types are ignored.
	}

	g.n = (int)g.label.size();
	return sawRecord && g.n > 0;
}
