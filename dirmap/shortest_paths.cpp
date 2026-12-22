#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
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

template <typename Fn>
int run_parallel(int worker_count, Fn&& fn) noexcept {
  const int capped = std::max(1, std::min(worker_count, 16));
  if (capped <= 1) {
    try {
      fn(0, 1);
      return 0;
    } catch (...) {
      return -1;
    }
  }
  std::atomic<int> error{0};
  std::vector<std::thread> threads;
  try {
    threads.reserve(static_cast<size_t>(capped - 1));
  } catch (...) {
    try {
      fn(0, 1);
      return 0;
    } catch (...) {
      return -1;
    }
  }
  int spawned = 1;
  try {
    for (int t = 1; t < capped; ++t) {
      threads.emplace_back([&, t, capped]() noexcept {
        try {
          fn(t, capped);
        } catch (...) {
          error.store(1);
        }
      });
      ++spawned;
    }
  } catch (...) {
    // Some worker threads failed to spawn; execute slice 0 AND every unspawned
    // slice [spawned, capped) on the main thread with the SAME denominator.
  }
  try {
    fn(0, capped);
    for (int t = spawned; t < capped; ++t) {
      fn(t, capped);
    }
  } catch (...) {
    error.store(1);
  }
  for (auto& th : threads) th.join();
  return error.load() ? -1 : 0;
}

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

// Parallel piecewise-affine triangle mesh point lookup (exact match to geometry.Registration._locate).
extern "C" int dirmap_locate_triangles(
    int64_t n_points, const double* points,
    double lo_x, double lo_y, double span_x, double span_y,
    int shape_x, int shape_y,
    const int32_t* bucket_offsets, const int32_t* bucket_tris,
    const double* transforms, const double* anchors, const double* source_tris,
    double* out_result, int32_t* out_piece, int worker_count) noexcept {
  try {
    const double hi_x = lo_x + span_x;
    const double hi_y = lo_y + span_y;
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    const int n_threads = (n_points < 4096) ? 1 : std::max(1, std::min(worker_count, 16));
    return run_parallel(n_threads, [&](int tid, int total_t) {
      const int64_t begin = (n_points * tid) / total_t;
      const int64_t end = (n_points * (tid + 1)) / total_t;
      for (int64_t i = begin; i < end; ++i) {
        const double px = points[2 * i];
        const double py = points[2 * i + 1];
        double rx = nan_val, ry = nan_val;
        int32_t pc = -1;
        if (std::isfinite(px) && std::isfinite(py) &&
            px >= lo_x && px <= hi_x && py >= lo_y && py <= hi_y) {
          int cx = static_cast<int>(std::floor((px - lo_x) / span_x * shape_x));
          int cy = static_cast<int>(std::floor((py - lo_y) / span_y * shape_y));
          if (cx < 0) cx = 0; else if (cx >= shape_x) cx = shape_x - 1;
          if (cy < 0) cy = 0; else if (cy >= shape_y) cy = shape_y - 1;
          const int key = cy * shape_x + cx;
          const int32_t b0 = bucket_offsets[key];
          const int32_t b1 = bucket_offsets[key + 1];
          for (int32_t b = b0; b < b1; ++b) {
            const int32_t t = bucket_tris[b];
            const double dx = px - anchors[2 * t];
            const double dy = py - anchors[2 * t + 1];
            const double* T = transforms + 4 * t;
            const double w0 = dx * T[0] + dy * T[1];
            const double w1 = dx * T[2] + dy * T[3];
            const double w2 = 1.0 - (w0 + w1);
            if (w0 >= -1e-7 && w1 >= -1e-7 && w2 >= -1e-7) {
              const double* S = source_tris + 6 * t;
              rx = w0 * S[0] + w1 * S[2] + w2 * S[4];
              ry = w0 * S[1] + w1 * S[3] + w2 * S[5];
              pc = t;
            }
          }
        }
        out_result[2 * i] = rx;
        out_result[2 * i + 1] = ry;
        out_piece[i] = pc;
      }
    });
    return 0;
  } catch (...) { return -1; }
}

// Active-frontier Zhang-Suen thinning (bit-for-bit identical to network_registration.thin).
extern "C" int dirmap_thin_zhang_suen(
    int height, int width, const uint8_t* mask_in, uint8_t* mask_out,
    const uint8_t* table0, const uint8_t* table1) noexcept {
  try {
    if (height <= 0 || width <= 0) return 0;
    const int64_t S = static_cast<int64_t>(width) + 2;
    const int64_t total = static_cast<int64_t>(height + 2) * S;
    std::vector<uint8_t> buf(static_cast<size_t>(total), 0);
    std::vector<int32_t> fg;
    fg.reserve(static_cast<size_t>(height) * width / 16 + 64);
    for (int r = 0; r < height; ++r) {
      const uint8_t* src = mask_in + static_cast<int64_t>(r) * width;
      uint8_t* dst = buf.data() + static_cast<int64_t>(r + 1) * S + 1;
      for (int c = 0; c < width; ++c) {
        if (src[c] > 0) {
          dst[c] = 1;
          fg.push_back(static_cast<int32_t>(static_cast<int64_t>(r + 1) * S + (c + 1)));
        }
      }
    }
    if (fg.empty()) {
      std::memset(mask_out, 0, static_cast<size_t>(height) * width);
      return 0;
    }

    auto code_at = [&](int32_t p) noexcept -> uint8_t {
      return static_cast<uint8_t>(
          (buf[p - S]) |
          (buf[p - S + 1] << 1) |
          (buf[p + 1] << 2) |
          (buf[p + S + 1] << 3) |
          (buf[p + S] << 4) |
          (buf[p + S - 1] << 5) |
          (buf[p - 1] << 6) |
          (buf[p - S - 1] << 7));
    };

    const int32_t offs[8] = {
        static_cast<int32_t>(-S - 1), static_cast<int32_t>(-S), static_cast<int32_t>(-S + 1),
        -1, 1,
        static_cast<int32_t>(S - 1), static_cast<int32_t>(S), static_cast<int32_t>(S + 1)};

    std::vector<int32_t> del0, del1, prev_del0, prev_del1, cand;
    del0.reserve(fg.size() / 4 + 32);
    del1.reserve(fg.size() / 4 + 32);

    // Iteration 0: inspect all initial foreground pixels for both sub-iterations.
    for (int32_t p : fg) {
      if (table0[code_at(p)]) del0.push_back(p);
    }
    for (int32_t p : del0) buf[p] = 0;
    for (int32_t p : fg) {
      if (buf[p] && table1[code_at(p)]) del1.push_back(p);
    }
    for (int32_t p : del1) buf[p] = 0;

    if (!del0.empty() || !del1.empty()) {
      prev_del0.swap(del0);
      prev_del1.swap(del1);
      std::vector<int32_t> stamp(static_cast<size_t>(total), 0);
      int32_t cur_stamp = 0;
      cand.reserve((prev_del0.size() + prev_del1.size()) * 4 + 64);

      auto collect = [&](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        cand.clear();
        ++cur_stamp;
        for (int32_t p : a) {
          for (int k = 0; k < 8; ++k) {
            const int32_t q = p + offs[k];
            if (buf[q] && stamp[q] != cur_stamp) {
              stamp[q] = cur_stamp;
              cand.push_back(q);
            }
          }
        }
        for (int32_t p : b) {
          for (int k = 0; k < 8; ++k) {
            const int32_t q = p + offs[k];
            if (buf[q] && stamp[q] != cur_stamp) {
              stamp[q] = cur_stamp;
              cand.push_back(q);
            }
          }
        }
      };

      for (int iter = 1; iter < 120; ++iter) {
        del0.clear();
        collect(prev_del0, prev_del1);
        for (int32_t p : cand) {
          if (table0[code_at(p)]) del0.push_back(p);
        }
        for (int32_t p : del0) buf[p] = 0;

        del1.clear();
        collect(prev_del1, del0);
        for (int32_t p : cand) {
          if (table1[code_at(p)]) del1.push_back(p);
        }
        for (int32_t p : del1) buf[p] = 0;

        if (del0.empty() && del1.empty()) break;
        prev_del0.swap(del0);
        prev_del1.swap(del1);
      }
    }

    for (int r = 0; r < height; ++r) {
      std::memcpy(mask_out + static_cast<int64_t>(r) * width,
                  buf.data() + static_cast<int64_t>(r + 1) * S + 1,
                  static_cast<size_t>(width));
    }
    return 0;
  } catch (...) { return -1; }
}

// Parallel Hough circle refinement and scoring (exact match to vision.ring_candidates).
extern "C" int dirmap_refine_rings(
    int h_mask, int w_mask,
    const uint8_t* mask, const float* distance,
    const uint8_t* support, const uint8_t* occluded,
    int n_circles, const float* circles,
    int n_seen, const double* seen,
    double scale, int min_radius, int has_gap, double gap_radius,
    uint8_t* out_valid, double* out_data, int worker_count) noexcept {
  try {
    if (n_circles <= 0) return 0;
    constexpr int N_THETA = 120;
    double cos_t[N_THETA], sin_t[N_THETA];
    const double two_pi = 6.283185307179586476925286766559;
    for (int k = 0; k < N_THETA; ++k) {
      const double a = two_pi * k / N_THETA;
      cos_t[k] = std::cos(a);
      sin_t[k] = std::sin(a);
    }

    std::atomic<int> next{0};
    const int n_threads = (n_circles < 16) ? 1 : std::max(1, std::min({worker_count, n_circles, 16}));
    return run_parallel(n_threads, [&](int /*tid*/, int /*total_t*/) {
      const double rough_offs[3] = {-3.0, 0.0, 3.0};
      const double d3[3] = {-1.0, 0.0, 1.0};
      while (true) {
        const int i0 = next.fetch_add(8);
        if (i0 >= n_circles) break;
        const int i1 = std::min(n_circles, i0 + 8);
        for (int idx = i0; idx < i1; ++idx) {
          out_valid[idx] = 0;
          double x = static_cast<double>(circles[3 * idx]);
          double y = static_cast<double>(circles[3 * idx + 1]);
          double radius = static_cast<double>(circles[3 * idx + 2]);
          if (x - radius < 0.0 || y - radius < 0.0 || x + radius >= w_mask || y + radius >= h_mask) {
            continue;
          }
          if (n_seen > 0) {
            double min_d = std::numeric_limits<double>::infinity();
            for (int s = 0; s < n_seen; ++s) {
              const double d = std::hypot(seen[2 * s] - x, seen[2 * s + 1] - y);
              if (d < min_d) min_d = d;
            }
            if (min_d < radius * 0.8) continue;
          }
          // Rough support check.
          int rough_hits = 0;
          for (int k = 0; k < N_THETA; ++k) {
            float best_dist = std::numeric_limits<float>::infinity();
            const double ct = cos_t[k], st = sin_t[k];
            for (int o = 0; o < 3; ++o) {
              const double rr = radius + rough_offs[o];
              int xx = static_cast<int>(std::rint(x + rr * ct));
              int yy = static_cast<int>(std::rint(y + rr * st));
              if (xx < 0) xx = 0; else if (xx >= w_mask) xx = w_mask - 1;
              if (yy < 0) yy = 0; else if (yy >= h_mask) yy = h_mask - 1;
              const float dv = distance[static_cast<int64_t>(yy) * w_mask + xx];
              if (dv < best_dist) best_dist = dv;
            }
            if (best_dist < 3.0f) ++rough_hits;
          }
          if (static_cast<double>(rough_hits) / N_THETA < 0.65) continue;

          // Refine centre and radius over 5 x 5 x 7 grid in (dx, dy, dr) order.
          const double s_lim = std::min(4.0, radius * 0.15);
          const double r_lim = std::min(3.0, radius * 0.15);
          double shifts[5], rshifts[7];
          for (int j = 0; j < 5; ++j) shifts[j] = -s_lim + (2.0 * s_lim * j) / 4.0;
          for (int j = 0; j < 7; ++j) rshifts[j] = -r_lim + (2.0 * r_lim * j) / 6.0;

          int best_sum = -1;
          double best_dx = 0.0, best_dy = 0.0, best_dr = 0.0;
          bool any_inside = false;
          for (int ix = 0; ix < 5; ++ix) {
            const double cx = x + shifts[ix];
            for (int iy = 0; iy < 5; ++iy) {
              const double cy = y + shifts[iy];
              for (int ir = 0; ir < 7; ++ir) {
                const double cr = radius + rshifts[ir];
                // Quick bounding rejection before full 120-point check.
                if (cx - cr < -0.5 || cy - cr < -0.5 || cx + cr >= w_mask + 0.5 || cy + cr >= h_mask + 0.5) {
                  // Still check exact rounded bounds in case of exact boundary.
                }
                int sum = 0;
                bool ok = true;
                for (int k = 0; k < N_THETA; ++k) {
                  const int rx = static_cast<int>(std::rint(cx + cr * cos_t[k]));
                  const int ry = static_cast<int>(std::rint(cy + cr * sin_t[k]));
                  if (rx < 0 || rx >= w_mask || ry < 0 || ry >= h_mask) {
                    ok = false;
                    break;
                  }
                  sum += (support[static_cast<int64_t>(ry) * w_mask + rx] != 0);
                }
                if (!ok) continue;
                any_inside = true;
                if (sum > best_sum) {
                  best_sum = sum;
                  best_dx = shifts[ix];
                  best_dy = shifts[iy];
                  best_dr = rshifts[ir];
                }
              }
            }
          }
          if (!any_inside) continue;
          x += best_dx;
          y += best_dy;
          radius += best_dr;
          if (radius < min_radius || x - radius < 2.0 || y - radius < 2.0 ||
              x + radius >= w_mask - 2.0 || y + radius >= h_mask - 2.0) {
            continue;
          }

          const double o_lim = std::min(2.0, radius * 0.08);
          double offsets[5];
          for (int j = 0; j < 5; ++j) offsets[j] = -o_lim + (2.0 * o_lim * j) / 4.0;
          const double cov_thresh = std::max(0.8, std::min(1.2, radius * 0.045));

          uint8_t covered[N_THETA], hidden[N_THETA];
          int cov_sum = 0, hid_sum = 0;
          for (int k = 0; k < N_THETA; ++k) {
            const double ct = cos_t[k], st = sin_t[k];
            float best_dist = std::numeric_limits<float>::infinity();
            for (int o = 0; o < 5; ++o) {
              const double rr = radius + offsets[o];
              int xx = static_cast<int>(std::rint(x + rr * ct));
              int yy = static_cast<int>(std::rint(y + rr * st));
              if (xx < 0) xx = 0; else if (xx >= w_mask) xx = w_mask - 1;
              if (yy < 0) yy = 0; else if (yy >= h_mask) yy = h_mask - 1;
              const float dv = distance[static_cast<int64_t>(yy) * w_mask + xx];
              if (dv < best_dist) best_dist = dv;
            }
            covered[k] = (static_cast<double>(best_dist) < cov_thresh) ? 1 : 0;
            cov_sum += covered[k];
            if (occluded != nullptr) {
              int rx = static_cast<int>(std::rint(x + radius * ct));
              int ry = static_cast<int>(std::rint(y + radius * st));
              if (rx < 0) rx = 0; else if (rx >= w_mask) rx = w_mask - 1;
              if (ry < 0) ry = 0; else if (ry >= h_mask) ry = h_mask - 1;
              hidden[k] = (occluded[static_cast<int64_t>(ry) * w_mask + rx] && !covered[k]) ? 1 : 0;
              hid_sum += hidden[k];
            } else {
              hidden[k] = 0;
            }
          }
          if (occluded != nullptr && static_cast<double>(hid_sum) / N_THETA > 0.15) continue;

          const double coverage = static_cast<double>(cov_sum) / std::max(1, N_THETA - hid_sum);
          double min_quad = 1.0;
          for (int q = 0; q < 4; ++q) {
            int qc = 0, qh = 0;
            for (int k = q * 30; k < (q + 1) * 30; ++k) {
              qc += covered[k];
              qh += hidden[k];
            }
            const double qv = static_cast<double>(qc) / std::max(1, 30 - qh);
            if (qv < min_quad) min_quad = qv;
          }

          const int inner_r = std::max(2, static_cast<int>(std::nearbyint(radius * 0.55)));
          const int ry_i = static_cast<int>(std::nearbyint(y));
          const int rx_i = static_cast<int>(std::nearbyint(x));
          const int iy0 = std::max(0, ry_i - inner_r);
          const int iy1 = std::min(h_mask, ry_i + inner_r);
          const int ix0 = std::max(0, rx_i - inner_r);
          const int ix1 = std::min(w_mask, rx_i + inner_r);
          double density = 1.0;
          if (iy1 > iy0 && ix1 > ix0) {
            int64_t in_cnt = 0;
            const int64_t area = static_cast<int64_t>(iy1 - iy0) * (ix1 - ix0);
            for (int r = iy0; r < iy1; ++r) {
              const uint8_t* row = mask + static_cast<int64_t>(r) * w_mask;
              for (int c = ix0; c < ix1; ++c) {
                in_cnt += (row[c] > 0);
              }
            }
            density = static_cast<double>(in_cnt) / static_cast<double>(area);
          }

          int ring_cnt = 0;
          for (int o = 0; o < 3; ++o) {
            const double rr = radius + d3[o];
            for (int k = 0; k < N_THETA; ++k) {
              int xx = static_cast<int>(std::rint(x + rr * cos_t[k]));
              int yy = static_cast<int>(std::rint(y + rr * sin_t[k]));
              if (xx < 0) xx = 0; else if (xx >= w_mask) xx = w_mask - 1;
              if (yy < 0) yy = 0; else if (yy >= h_mask) yy = h_mask - 1;
              ring_cnt += (mask[static_cast<int64_t>(yy) * w_mask + xx] > 0);
            }
          }
          const double ring_density = static_cast<double>(ring_cnt) / (3 * N_THETA);

          const bool complete = (coverage >= 0.94 && min_quad >= 0.80);
          bool partial = false;
          if (!complete && has_gap && 0.88 * gap_radius <= radius / scale && radius / scale <= 1.12 * gap_radius) {
            int max_run = 0, cur_run = 0;
            for (int k = 0; k < 2 * N_THETA; ++k) {
              const int kk = k % N_THETA;
              if (!covered[kk] && !hidden[kk]) {
                if (++cur_run > max_run) max_run = cur_run;
              } else {
                cur_run = 0;
              }
            }
            partial = (static_cast<double>(cov_sum) / N_THETA >= 0.75 && coverage >= 0.82 &&
                       min_quad >= 0.3 && max_run <= N_THETA / 6 && ring_density - density >= 0.35);
          }
          if (!(complete || partial) || density > 0.32 || ring_density - density < 0.25) continue;

          out_valid[idx] = 1;
          out_data[5 * idx + 0] = x / scale;
          out_data[5 * idx + 1] = y / scale;
          out_data[5 * idx + 2] = radius / scale;
          out_data[5 * idx + 3] = coverage;
          out_data[5 * idx + 4] = ring_density;
        }
      }
    });
    return 0;
  } catch (...) { return -1; }
}

namespace {

constexpr int kShortcutDirs[4][2] = {{2, 1}, {-2, 1}, {1, 2}, {-1, 2}};

struct EdgeRec {
  int32_t v;
  uint8_t is_shortcut;
};

inline void collect_node_neighbours(
    int32_t u, int height, int width,
    const int32_t* owners, const float* costs,
    const double* pixels, const float* cell_sizes, const float* terrain,
    const int32_t* pieces,
    int n_sizes, const int32_t* size_vals,
    const int32_t* sc_offsets_ptr, const int32_t* sc_offsets_xy,
    std::vector<EdgeRec>& out) {
  out.clear();
  const int s = static_cast<int>(cell_sizes[u]);
  const double px = pixels[2 * u];
  const double py = pixels[2 * u + 1];
  const int x0 = static_cast<int>(std::rint(px - (s - 1) * 0.5));
  const int y0 = static_cast<int>(std::rint(py - (s - 1) * 0.5));
  const int x1 = std::min(width, x0 + s);
  const int y1 = std::min(height, y0 + s);
  const int64_t W = width;

  auto check_pixel = [&](int x, int y) {
    if (owners[y * W + x] != u) return;
    static constexpr int dxs[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static constexpr int dys[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    for (int k = 0; k < 8; ++k) {
      const int dx = dxs[k], dy = dys[k];
      const int nx = x + dx, ny = y + dy;
      if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
      const int32_t v = owners[ny * W + nx];
      if (v < 0 || v == u) continue;
      if (dx != 0 && dy != 0) {
        if (owners[y * W + nx] < 0 || owners[ny * W + x] < 0) continue;
      }
      out.push_back({v, 0});
    }
  };

  if (s == 1) {
    if (x0 >= 0 && x0 < width && y0 >= 0 && y0 < height) check_pixel(x0, y0);
  } else {
    const int xs = std::max(0, x0), ys = std::max(0, y0);
    for (int x = xs; x < x1; ++x) {
      check_pixel(x, ys);
      if (y1 - 1 > ys) check_pixel(x, y1 - 1);
    }
    for (int y = ys + 1; y < y1 - 1; ++y) {
      check_pixel(xs, y);
      if (x1 - 1 > xs) check_pixel(x1 - 1, y);
    }
  }

  // Uniform 2:1 shortcuts (both positive and negative directions).
  int size_idx = -1;
  for (int i = 0; i < n_sizes; ++i) {
    if (size_vals[i] == s) {
      size_idx = i;
      break;
    }
  }
  if (size_idx >= 0) {
    const float tu = terrain[u];
    const int32_t pu = (pieces != nullptr) ? pieces[u] : 0;
    for (int dir = 0; dir < 4; ++dir) {
      const int dx = kShortcutDirs[dir][0];
      const int dy = kShortcutDirs[dir][1];
      const int32_t o0 = sc_offsets_ptr[size_idx * 4 + dir];
      const int32_t o1 = sc_offsets_ptr[size_idx * 4 + dir + 1];
      for (int sign = -1; sign <= 1; sign += 2) {
        const double ex = px + sign * dx * s;
        const double ey = py + sign * dy * s;
        const int atx = static_cast<int>(std::floor(ex + 0.5));
        const int aty = static_cast<int>(std::floor(ey + 0.5));
        if (atx < 0 || atx >= width || aty < 0 || aty >= height) continue;
        const int32_t v = owners[aty * W + atx];
        if (v < 0 || v == u) continue;
        if (static_cast<int>(cell_sizes[v]) != s) continue;
        if (pixels[2 * v] != ex || pixels[2 * v + 1] != ey) continue;
        if (pieces != nullptr && pieces[v] != pu) continue;
        const int bx = (sign > 0) ? x0 : (x0 - dx * s);
        const int by = (sign > 0) ? y0 : (y0 - dy * s);
        bool clear = true;
        for (int32_t o = o0; o < o1; ++o) {
          const int ox = bx + sc_offsets_xy[2 * o];
          const int oy = by + sc_offsets_xy[2 * o + 1];
          if (ox < 0 || ox >= width || oy < 0 || oy >= height) {
            clear = false;
            break;
          }
          const int64_t idx = oy * W + ox;
          if (owners[idx] < 0 || costs[idx] != tu) {
            clear = false;
            break;
          }
        }
        if (clear) out.push_back({v, 1});
      }
    }
  }

  std::sort(out.begin(), out.end(), [](const EdgeRec& a, const EdgeRec& b) noexcept {
    if (a.v != b.v) return a.v < b.v;
    return a.is_shortcut < b.is_shortcut;
  });
  // Deduplicate identical neighbour ids (preserving non-shortcut first if ever overlapping).
  size_t w = 0;
  for (size_t r = 0; r < out.size(); ++r) {
    if (w == 0 || out[r].v != out[w - 1].v) {
      out[w++] = out[r];
    }
  }
  out.resize(w);
}

}  // namespace

// Pass 1: count CSR row degrees in parallel.
extern "C" int dirmap_quadtree_csr_count(
    int height, int width, int n_nodes,
    const int32_t* owners, const float* costs,
    const double* pixels, const float* cell_sizes, const float* terrain,
    const int32_t* pieces,
    int n_sizes, const int32_t* size_vals,
    const int32_t* sc_offsets_ptr, const int32_t* sc_offsets_xy,
    int64_t* out_degrees, int worker_count) noexcept {
  try {
    const int n_threads = (n_nodes < 4096) ? 1 : std::max(1, std::min(worker_count, 16));
    return run_parallel(n_threads, [&](int tid, int total_t) {
      const int32_t begin = static_cast<int32_t>((static_cast<int64_t>(n_nodes) * tid) / total_t);
      const int32_t end = static_cast<int32_t>((static_cast<int64_t>(n_nodes) * (tid + 1)) / total_t);
      std::vector<EdgeRec> nbrs;
      nbrs.reserve(32);
      for (int32_t u = begin; u < end; ++u) {
        collect_node_neighbours(u, height, width, owners, costs, pixels, cell_sizes, terrain,
                                pieces, n_sizes, size_vals, sc_offsets_ptr, sc_offsets_xy, nbrs);
        out_degrees[u] = static_cast<int64_t>(nbrs.size());
      }
    });
  } catch (...) { return -1; }
}

// Pass 2: fill CSR indices, weights, and lengths in parallel.
extern "C" int dirmap_quadtree_csr_fill(
    int height, int width, int n_nodes,
    const int32_t* owners, const float* costs,
    const double* pixels, const double* positions,
    const float* cell_sizes, const float* terrain,
    const int32_t* pieces,
    int n_sizes, const int32_t* size_vals,
    const int32_t* sc_offsets_ptr, const int32_t* sc_offsets_xy,
    const int64_t* indptr,
    int32_t* out_indices, double* out_weights, double* out_lengths,
    int worker_count) noexcept {
  try {
    const int n_threads = (n_nodes < 4096) ? 1 : std::max(1, std::min(worker_count, 16));
    return run_parallel(n_threads, [&](int tid, int total_t) {
      const int32_t begin = static_cast<int32_t>((static_cast<int64_t>(n_nodes) * tid) / total_t);
      const int32_t end = static_cast<int32_t>((static_cast<int64_t>(n_nodes) * (tid + 1)) / total_t);
      std::vector<EdgeRec> nbrs;
      nbrs.reserve(32);
      for (int32_t u = begin; u < end; ++u) {
        collect_node_neighbours(u, height, width, owners, costs, pixels, cell_sizes, terrain,
                                pieces, n_sizes, size_vals, sc_offsets_ptr, sc_offsets_xy, nbrs);
        int64_t pos = indptr[u];
        const double ux = positions[2 * u], uy = positions[2 * u + 1];
        const float tu = terrain[u];
        const float su = cell_sizes[u];
        for (const EdgeRec& rec : nbrs) {
          const int32_t v = rec.v;
          const double len = std::hypot(ux - positions[2 * v], uy - positions[2 * v + 1]);
          const double w = rec.is_shortcut
                               ? (len * static_cast<double>(tu))
                               : (len * static_cast<double>(tu * su + terrain[v] * cell_sizes[v]) /
                                  static_cast<double>(su + cell_sizes[v]));
          out_indices[pos] = v;
          out_weights[pos] = w;
          out_lengths[pos] = len;
          ++pos;
        }
      }
    });
  } catch (...) { return -1; }
}

// Single-pass multithreaded BGR+HSV colour mask extraction (exact match to vision.colour_masks).
extern "C" int dirmap_colour_masks(
    int64_t n_pixels, const uint8_t* bgr, const uint8_t* hsv, int printed_course,
    uint8_t* out_purple, uint8_t* out_water, uint8_t* out_building,
    uint8_t* out_green, uint8_t* out_dark_green, uint8_t* out_black,
    uint8_t* out_olive, uint8_t* out_shades, uint8_t* out_text,
    int64_t* out_purple_s_hist, int worker_count) noexcept {
  try {
    std::memset(out_purple_s_hist, 0, 256 * sizeof(int64_t));
    if (n_pixels <= 0) return 0;
    const int n_threads = (n_pixels < 65536) ? 1 : std::max(1, std::min(worker_count, 16));
    std::vector<int64_t> local_hists(static_cast<size_t>(n_threads) * 256, 0);
    const int rc = run_parallel(n_threads, [&](int tid, int total_t) {
      const int64_t begin = (n_pixels * tid) / total_t;
      const int64_t end = (n_pixels * (tid + 1)) / total_t;
      int64_t* hist = local_hists.data() + static_cast<size_t>(tid) * 256;
      const double inv70 = 255.0 / 70.0;
      const double inv58 = 255.0 / 58.0;
      for (int64_t i = begin; i < end; ++i) {
        const int b = bgr[3 * i + 0];
        const int g = bgr[3 * i + 1];
        const int r = bgr[3 * i + 2];
        const int h = hsv[3 * i + 0];
        const int s = hsv[3 * i + 1];
        const int v = hsv[3 * i + 2];

        const int rg = r - g;
        const int bg = b - g;
        bool is_purple = (rg > 22) && (bg > 18) && (r > 85) && (b > 75);
        if (printed_course && !is_purple) {
          is_purple = ((h >= 145 || h <= 7) && (r > 40) && (rg > 14) &&
                       (rg * 5 >= r) && (b >= g - 16) && (s > 40));
        }
        const uint8_t p_val = is_purple ? 255 : 0;
        out_purple[i] = p_val;
        if (is_purple && !printed_course) {
          ++hist[s];
        }

        const bool is_water = (!is_purple) && (b - r > 24) && (g - r > 15) && (g > 95) && (h > 78) && (h < 111);
        out_water[i] = is_water ? 255 : 0;

        out_building[i] = ((s < 48) && (v > 58) && (v < 196)) ? 255 : 0;

        const bool sat_green = (h >= 31) && (h <= 90) && (s > 200) && (g - r > 4);
        const bool is_green = (((g - r > 9) && (g - b > 8) && (h >= 32) && (h <= 90)) || sat_green);
        out_green[i] = is_green ? 255 : 0;
        out_dark_green[i] = (is_green && (v < 159) && (s > 80)) ? 255 : 0;

        out_black[i] = ((v < 108) && (s < 115)) ? 255 : 0;
        out_olive[i] = ((h >= 22) && (h <= 39) && (s > 62) && (v < 216) && (v > 90)) ? 255 : 0;

        if (printed_course) {
          const double classic = static_cast<double>(std::min(rg, bg) - 12) * inv70;
          const double maroon = (b >= g - 18) ? static_cast<double>(rg - 12) * inv58 : 0.0;
          double strength = std::max(classic, maroon);
          if (strength < 0.0) strength = 0.0;
          else if (strength > 255.0) strength = 255.0;
          out_shades[i] = static_cast<uint8_t>(strength);
          out_text[i] = p_val;
        } else {
          double strength = static_cast<double>(std::min(rg, bg) - 12) * inv70;
          if (strength < 0.0) strength = 0.0;
          else if (strength > 255.0) strength = 255.0;
          out_shades[i] = static_cast<uint8_t>(strength);
          out_text[i] = (is_purple && s >= 100) ? 255 : 0;
        }
      }
    });
    if (rc != 0) return rc;
    if (!printed_course) {
      for (int t = 0; t < n_threads; ++t) {
        const int64_t* h = local_hists.data() + static_cast<size_t>(t) * 256;
        for (int b = 0; b < 256; ++b) out_purple_s_hist[b] += h[b];
      }
    }
    return 0;
  } catch (...) { return -1; }
}
