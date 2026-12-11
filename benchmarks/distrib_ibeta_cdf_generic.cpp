// Accuracy and cost of the present route for the parameter derivatives of log F and log(1 - F) of
// negbin2, negbin1 and binomial: the generic sum of the mass (log_cdf_dk_by_sum<K>,
// log_ccdf_dk_by_sum<K> of generic_cdf.hpp, called directly, since the laws' own members take the
// quadrature over the mixing law where the walk is long), orders 1 to 6, on the points of
// tests/data/reference/distrib_ibeta_cdf.csv.
//
//   distrib_ibeta_cdf_generic acc  <csv> <out> [skip]   every component, computed on the default
//                                                execution space (one kernel per point, one thread per
//                                                order), printed as hexadecimal doubles; resumable, and
//                                                the points listed in <skip> are not run
//   distrib_ibeta_cdf_generic cost <csv> <out>   ns per call on one host thread, per point and order
//
// Output line per point: law upper k mu q | then per order K = 1..6 its components (s = 0..K for the
// negative binomials, one for the binomial). The comparison is done by a script.
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>

#include <Kokkos_Core.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace ld = laplace::distrib;

namespace {

struct cdf_point {
  int law, upper, k;
  double mu, q;
  bool operator<(const cdf_point& o) const {
    return std::tie(law, upper, k, mu, q) < std::tie(o.law, o.upper, o.k, o.mu, o.q);
  }
};

// offset of order K in a row of 27 (negative binomials: K + 1 components per order; binomial: 1)
KOKKOS_INLINE_FUNCTION int order_offset(int law, int K) { return law == 2 ? K - 1 : (K * (K + 1)) / 2 - 1; }

template <int K, class D>
KOKKOS_INLINE_FUNCTION void side_order(const D& d, double y, int upper, double* o) {
  const auto t = upper ? ld::log_ccdf_dk_by_sum<K>(d, y) : ld::log_cdf_dk_by_sum<K>(d, y);
  for (int i = 0; i < ld::sym_tensor<D::n_params, K>::size; ++i) o[i] = t[i];
}

template <class D>
KOKKOS_INLINE_FUNCTION void one_order(const D& d, double y, int upper, int K, double* o) {
  switch (K) {
    case 1: side_order<1>(d, y, upper, o); break;
    case 2: side_order<2>(d, y, upper, o); break;
    case 3: side_order<3>(d, y, upper, o); break;
    case 4: side_order<4>(d, y, upper, o); break;
    case 5: side_order<5>(d, y, upper, o); break;
    default: side_order<6>(d, y, upper, o); break;
  }
}

KOKKOS_INLINE_FUNCTION void law_order(const cdf_point& p, int K, double* o) {
  const double y = p.k;
  if (p.law == 0) one_order(ld::negbin2_distrib{p.mu, p.q}, y, p.upper, K, o);
  else if (p.law == 1) one_order(ld::negbin1_distrib{p.mu, p.q}, y, p.upper, K, o);
  else one_order(ld::binomial_distrib{p.mu, p.q}, y, p.upper, K, o);
}

std::vector<cdf_point> read_points(const char* path) {
  std::set<cdf_point> s;
  FILE* f = std::fopen(path, "r");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(1);
  }
  char line[512];
  std::fgets(line, sizeof line, f);  // header
  while (std::fgets(line, sizeof line, f)) {
    char* c[9];
    int n = 0;
    for (char* t = std::strtok(line, ",\n"); t && n < 9; t = std::strtok(nullptr, ",\n")) c[n++] = t;
    if (n < 9) continue;
    s.insert({std::atoi(c[0]), std::atoi(c[1]), std::atoi(c[2]), std::strtod(c[7], nullptr), std::strtod(c[8], nullptr)});
  }
  std::fclose(f);
  return {s.begin(), s.end()};
}

int n_values(int law) { return law == 2 ? 6 : 27; }

void print_head(FILE* o, const cdf_point& p) { std::fprintf(o, "%d %d %d %a %a |", p.law, p.upper, p.k, p.mu, p.q); }

std::string head_of(const cdf_point& p) {
  char b[160];
  std::snprintf(b, sizeof b, "%d %d %d %a %a", p.law, p.upper, p.k, p.mu, p.q);
  return b;
}

// heads already in a file (lines "law upper k mu q | ..."): the points done, or the points to skip
std::set<std::string> heads_in(const char* path) {
  std::set<std::string> s;
  FILE* f = path ? std::fopen(path, "r") : nullptr;
  if (!f) return s;
  char line[4096];
  while (std::fgets(line, sizeof line, f)) {
    char* bar = std::strchr(line, '|');
    if (!bar) bar = std::strchr(line, '\n');
    if (!bar) continue;
    while (bar > line && bar[-1] == ' ') --bar;
    s.insert(std::string(line, bar));
  }
  std::fclose(f);
  return s;
}

// Resumable: points already in <out> are not run again, points listed in <skip> are not run at all.
// Each point is written as soon as its kernel ends, and its wall time goes to stderr, with the point
// announced before its kernel starts, so that a point that holds the device is known.
int run_acc(const std::vector<cdf_point>& pts, const char* out_path, const char* skip_path) {
  const auto done = heads_in(out_path), skip = heads_in(skip_path);
  FILE* o = std::fopen(out_path, "a");
  Kokkos::View<double[27]> out("out");
  auto h = Kokkos::create_mirror_view(out);
  using clk = std::chrono::steady_clock;
  for (const auto& p : pts) {
    const std::string hd = head_of(p);
    if (done.count(hd) || skip.count(hd)) continue;
    std::fprintf(stderr, "start %s\n", hd.c_str());
    std::fflush(stderr);
    const auto t0 = clk::now();
    // one kernel per point, one thread per order: no thread carries all six sums
    Kokkos::parallel_for(
        "cdf_point", Kokkos::RangePolicy<>(0, 6), KOKKOS_LAMBDA(int j) {
          double v[7];
          law_order(p, j + 1, v);
          const int off = order_offset(p.law, j + 1), m = p.law == 2 ? 1 : j + 2;
          for (int c = 0; c < m; ++c) out(off + c) = v[c];
        });
    Kokkos::fence();
    Kokkos::deep_copy(h, out);
    const double el = std::chrono::duration<double>(clk::now() - t0).count();
    std::fprintf(o, "%s |", hd.c_str());
    for (int c = 0; c < n_values(p.law); ++c) std::fprintf(o, " %a", h(c));
    std::fprintf(o, "\n");
    std::fflush(o);
    std::fprintf(stderr, "done %s %.3f s\n", hd.c_str(), el);
    std::fflush(stderr);
  }
  std::fclose(o);
  return 0;
}

volatile double sink;

int run_cost(const std::vector<cdf_point>& pts, FILE* o) {
  using clk = std::chrono::steady_clock;
  for (const auto& p : pts) {
    print_head(o, p);
    for (int K = 1; K <= 6; ++K) {
      double v[7], best = 1e300;
      for (int batch = 0; batch < 3; ++batch) {
        long reps = 0;
        const auto t0 = clk::now();
        double el = 0.0;
        do {
          law_order(p, K, v);
          sink = v[0];
          ++reps;
          el = std::chrono::duration<double>(clk::now() - t0).count();
        } while (el < 0.02);
        best = el / reps < best ? el / reps : best;
        if (el / reps > 0.1) break;  // a slow call: one batch is enough
      }
      std::fprintf(o, " %.4g", best * 1e9);
      if (best > 1.0) {  // over budget: the higher orders sum the same terms, not timed
        for (int J = K + 1; J <= 6; ++J) std::fprintf(o, " nan");
        break;
      }
    }
    std::fprintf(o, "\n");
    std::fflush(o);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 1;
  {
    if (argc < 4) {
      std::fprintf(stderr, "usage: %s acc <csv> <out> [skip] | cost <csv> <out>\n", argv[0]);
    } else {
      const auto pts = read_points(argv[2]);
      std::fprintf(stderr, "%zu points\n", pts.size());
      if (std::strcmp(argv[1], "acc") == 0) {
        rc = run_acc(pts, argv[3], argc > 4 ? argv[4] : nullptr);
      } else {
        FILE* o = std::fopen(argv[3], "w");
        if (o) {
          rc = run_cost(pts, o);
          std::fclose(o);
        } else {
          std::fprintf(stderr, "cannot open %s\n", argv[3]);
        }
      }
    }
  }
  Kokkos::finalize();
  return rc;
}
