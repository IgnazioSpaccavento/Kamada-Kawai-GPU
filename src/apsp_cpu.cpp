#include "apsp.h"

// Reference CPU all-pairs shortest paths: one breadth-first search per source.
// This is the correctness oracle for the GPU implementation — keep it simple.
namespace apsp {

void apsp_cpu(int n, const std::vector<int>& rowStart, const std::vector<int>& colIdx,
		std::vector<int>& dist) {
	dist.assign((size_t)n * n, -1);
	std::vector<int> queue;
	queue.reserve(n);

	for (int s = 0; s < n; ++s) {
		int* d = dist.data() + (size_t)s * n; // row for source s
		d[s] = 0;
		queue.clear();
		queue.push_back(s);
		size_t head = 0;
		while (head < queue.size()) {
			const int u = queue[head++];
			const int du = d[u];
			for (int e = rowStart[u]; e < rowStart[u + 1]; ++e) {
				const int v = colIdx[e];
				if (d[v] < 0) {
					d[v] = du + 1;
					queue.push_back(v);
				}
			}
		}
	}
}

} // namespace apsp
