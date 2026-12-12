// Benchmark of the second derivative of the selected inverse in laplace::sparse::sparse_ldlt on both routes
// (simplicial and supernodal). Optional first argument: "quick" keeps only the first matrix of each kind, "root"
// runs only the matrices with a dense root block.
#include <laplace/sparse/sparse_ldlt.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ls = laplace::sparse;
using clock_type = std::chrono::steady_clock;

double elapsed_ms(clock_type::time_point t0) {
  return std::chrono::duration<double, std::milli>(clock_type::now() - t0).count();
}

struct csc_matrix {
  int n = 0;
  std::vector<int> col_ptr, row_idx;
  std::vector<double> values;
};

// Lower-triangular builder that merges duplicates, adds diagonal dominance, and emits CSC with the diagonal first.
struct lower_builder {
  int n = 0;
  std::vector<std::vector<std::pair<int, double>>> cols;

  explicit lower_builder(int dim) : n(dim), cols(dim) {}

  void add(int r, int c, double v) {
    if (r < c) std::swap(r, c);
    cols[c].push_back({r, v});
  }

  csc_matrix finalize_dominant(double extra) {
    // Merge duplicate (r, c) entries per column and accumulate off-diagonal row sums.
    std::vector<double> row_sum(n, 0.0);
    std::vector<double> diag(n, 0.0);
    for (int c = 0; c < n; ++c) {
      auto& col = cols[c];
      std::sort(col.begin(), col.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
      std::size_t out = 0;
      for (std::size_t i = 0; i < col.size(); ++i) {
        if (out > 0 && col[out - 1].first == col[i].first) {
          col[out - 1].second += col[i].second;
        } else {
          col[out++] = col[i];
        }
      }
      col.resize(out);
      for (const auto& [r, v] : col) {
        if (r == c) diag[c] += v;
        else row_sum[r] += std::abs(v), row_sum[c] += std::abs(v);
      }
    }
    csc_matrix m;
    m.n = n;
    m.col_ptr.assign(n + 1, 0);
    for (int c = 0; c < n; ++c) {
      m.row_idx.push_back(c);
      m.values.push_back(diag[c] + row_sum[c] + extra);
      for (const auto& [r, v] : cols[c]) {
        if (r != c) m.row_idx.push_back(r), m.values.push_back(v);
      }
      m.col_ptr[c + 1] = static_cast<int>(m.row_idx.size());
    }
    return m;
  }
};

csc_matrix make_crossed(int G1, int G2, int cells, std::mt19937& rng) {
  std::uniform_real_distribution<double> unif(-1.0, 1.0);
  std::uniform_int_distribution<int> lev1(0, G1 - 1), lev2(0, G2 - 1);
  lower_builder b(2 + G1 + G2);
  for (int i = 0; i < cells; ++i) {
    const int u = 2 + lev1(rng), v = 2 + G1 + lev2(rng);
    b.add(v, u, 0.2 * unif(rng));
    b.add(u, 0, unif(rng)), b.add(v, 0, unif(rng)), b.add(u, 1, unif(rng)), b.add(v, 1, unif(rng));
  }
  b.add(1, 0, unif(rng));
  return b.finalize_dominant(0.1);
}

csc_matrix make_dense_root(int w, int g, std::mt19937& rng) {
  std::uniform_real_distribution<double> unif(-1.0, 1.0);
  lower_builder b(w + 2 * g);
  for (int k = 0; k < g; ++k) {
    const int u = w + 2 * k;
    b.add(u + 1, u, unif(rng));
    for (int j = 0; j < w; ++j) b.add(u, j, unif(rng)), b.add(u + 1, j, unif(rng));
  }
  for (int r = 1; r < w; ++r)
    for (int c = 0; c < r; ++c) b.add(r, c, unif(rng));
  return b.finalize_dominant(1.0);
}

template <class F>
double best_of_5_ms(F&& fn) {
  double best = std::numeric_limits<double>::infinity();
  for (int r = 0; r < 5; ++r) {
    const auto t0 = clock_type::now();
    fn();
    best = std::min(best, elapsed_ms(t0));
  }
  return best;
}

void bench_matrix(const std::string& label, const csc_matrix& m, std::mt19937& rng) {
  std::uniform_real_distribution<double> unif(-1.0, 1.0);
  const std::size_t nnz = m.values.size();
  std::vector<double> da(nnz), db(nnz), v(nnz);
  for (std::size_t k = 0; k < nnz; ++k) da[k] = unif(rng), db[k] = unif(rng), v[k] = unif(rng);

  const ls::sparse_ldlt_route routes[2] = {ls::sparse_ldlt_route::simplicial, ls::sparse_ldlt_route::supernodal};
  const char* route_names[2] = {"simplicial", "supernodal"};

  for (int ri = 0; ri < 2; ++ri) {
    ls::sparse_ldlt f;
    f.set_route(routes[ri]);
    const double t_fact = best_of_5_ms([&]() {
      if (f.factorize(m.n, m.col_ptr.data(), m.row_idx.data(), m.values.data()) !=
          ls::sparse_ldlt_outcome::positive_definite)
        throw std::runtime_error("factorize failed");
    });
    const double t_sel = best_of_5_ms([&]() {
      if (!f.compute_selected_inverse()) throw std::runtime_error("compute_selected_inverse failed");
    });
    const double t_d1 = best_of_5_ms([&]() {
      if (!f.compute_selected_inverse_derivative(da.data()))
        throw std::runtime_error("compute_selected_inverse_derivative failed");
    });
    const double t_d2 = best_of_5_ms([&]() {
      if (!f.compute_selected_inverse_second_derivative(da.data(), db.data()))
        throw std::runtime_error("compute_selected_inverse_second_derivative failed");
    });
    volatile double dot_sink = 0.0;
    const double t_dot = best_of_5_ms([&]() { dot_sink = f.selected_inverse_second_derivative_dot(v.data()); });
    (void)dot_sink;

    const long nnz_l = f.factor_nonzeros();
    const double ratio = t_fact > 0.0 ? t_d2 / t_fact : 0.0;
    if (routes[ri] == ls::sparse_ldlt_route::simplicial) {
      const double bytes_simplicial = 8.0 * 8.0 * static_cast<double>(nnz_l);
      std::printf("%s  %-10s  n=%d  nnzL=%ld  fact=%.3f ms  sel=%.3f ms  d1=%.3f ms  d2=%.3f ms  dot=%.3f ms  "
                  "d2/fact=%.2f  bytes_simplicial=%.0f\n",
                  label.c_str(), route_names[ri], m.n, nnz_l, t_fact, t_sel, t_d1, t_d2, t_dot, ratio,
                  bytes_simplicial);
    } else {
      std::printf("%s  %-10s  n=%d  nnzL=%ld  fact=%.3f ms  sel=%.3f ms  d1=%.3f ms  d2=%.3f ms  dot=%.3f ms  "
                  "d2/fact=%.2f\n",
                  label.c_str(), route_names[ri], m.n, nnz_l, t_fact, t_sel, t_d1, t_d2, t_dot, ratio);
    }
  }
}

int run(int argc, char** argv) {
  const bool quick = argc > 1 && std::string(argv[1]) == "quick";
  const bool root_only = argc > 1 && std::string(argv[1]) == "root";
  std::mt19937 rng(20261212);

  struct crossed_case {
    int G1, G2, cells;
  };
  const std::vector<crossed_case> crossed_cases = quick ? std::vector<crossed_case>{{400, 300, 6000}}
                                                        : std::vector<crossed_case>{{400, 300, 6000},
                                                                                    {2000, 1500, 30000}};
  for (const auto& c : root_only ? std::vector<crossed_case>{} : crossed_cases) {
    const std::string label =
        "crossed " + std::to_string(c.G1) + " " + std::to_string(c.G2) + " " + std::to_string(c.cells);
    bench_matrix(label, make_crossed(c.G1, c.G2, c.cells, rng), rng);
  }

  struct dense_root_case {
    int w, g;
  };
  const std::vector<dense_root_case> root_cases =
      quick ? std::vector<dense_root_case>{{256, 2000}} : std::vector<dense_root_case>{{256, 2000}, {512, 4000}};
  for (const auto& c : root_cases) {
    const std::string label = "dense_root " + std::to_string(c.w) + " " + std::to_string(c.g);
    bench_matrix(label, make_dense_root(c.w, c.g, rng), rng);
  }

  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
