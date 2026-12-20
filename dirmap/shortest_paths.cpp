#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace {

struct HeapItem {
  double dist;
  int32_t node;
};

// Cache-friendly 4-ary min-heap: shallower than a binary heap, same exact order.
class QuadMinHeap {
 public:
  void clear() { data_.clear(); }
  bool empty() const { return data_.empty(); }
  void reserve(size_t n) { data_.reserve(n); }

  void push(double dist, int32_t node) {
    size_t i = data_.size();
    data_.push_back({dist, node});
    while (i > 0) {
      size_t parent = (i - 1) >> 2;
      if (data_[parent].dist <= dist) break;
      data_[i] = data_[parent];
      i = parent;
    }
    data_[i] = {dist, node};
  }

  HeapItem pop() {
    HeapItem top = data_[0];
    HeapItem last = data_.back();
    data_.pop_back();
    const size_t n = data_.size();
    if (n > 0) {
      size_t i = 0;
      while (true) {
        size_t first = (i << 2) + 1;
        if (first >= n) break;
        size_t best = first;
        double best_d = data_[first].dist;
        size_t end = std::min(n, first + 4);
        for (size_t c = first + 1; c < end; ++c) {
          if (data_[c].dist < best_d) {
            best_d = data_[c].dist;
            best = c;
          }
        }
        if (last.dist <= best_d) break;
        data_[i] = data_[best];
        i = best;
      }
      data_[i] = last;
    }
    return top;
  }

 private:
  std::vector<HeapItem> data_;
};

}  // namespace

// All inputs are validated contiguous NumPy buffers. No Python API is used,
// so multiple queries run concurrently without the interpreter's GIL.
extern "C" int dirmap_dijkstra(
    int n, const int64_t* offsets, const int32_t* neighbours,
    const double* weights, int query_count, const int32_t* sources,
    int target_count, const int32_t* targets,
    double* distances, int32_t* parents, int worker_count) noexcept {
  try {
    std::vector<uint8_t> is_target(n, 0);
    int unique_targets = 0;
    for (int i = 0; i < target_count; ++i) {
      if (!is_target[targets[i]]) ++unique_targets;
      is_target[targets[i]] = 1;
    }
    const int capped_workers = std::max(1, std::min({worker_count, query_count, 16}));
    std::atomic<int> next{0}, error{0};
    auto work = [&]() noexcept {
      try {
        QuadMinHeap queue;
        queue.reserve(std::min<size_t>(static_cast<size_t>(n) / 4 + 64, 65536));
        for (int query; (query = next.fetch_add(1)) < query_count;) {
          double* distance = distances + static_cast<int64_t>(query) * n;
          int32_t* parent = parents + static_cast<int64_t>(query) * n;
          std::fill(distance, distance + n, std::numeric_limits<double>::infinity());
          std::fill(parent, parent + n, -9999);
          queue.clear();
          const int32_t source = sources[query];
          distance[source] = 0;
          queue.push(0, source);
          int remaining = unique_targets;
          while (!queue.empty()) {
            const HeapItem top = queue.pop();
            const double value = top.dist;
            const int32_t node = top.node;
            if (value != distance[node]) continue;
            // A settled target has its final distance and predecessor chain.
            // Queries without an explicit target set compute the whole row.
            if (target_count && is_target[node] && --remaining == 0) break;
            const int64_t edge_end = offsets[node + 1];
            for (int64_t edge = offsets[node]; edge < edge_end; ++edge) {
              const auto to = neighbours[edge];
              const double candidate = value + weights[edge];
              if (candidate < distance[to]) {
                distance[to] = candidate;
                parent[to] = node;
                queue.push(candidate, to);
              }
            }
          }
        }
      } catch (...) { error.store(1); }
    };
    std::vector<std::thread> workers;
    // Failure to create a helper thread still permits a serial computation.
    try {
      for (int i = 1; i < capped_workers; ++i)
        workers.emplace_back(work);
    } catch (...) {}
    work();
    for (auto& worker : workers) worker.join();
    return error.load() ? -1 : 0;
  } catch (...) { return -1; }
}
