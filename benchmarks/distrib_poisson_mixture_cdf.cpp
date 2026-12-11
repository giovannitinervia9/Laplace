// Accuracy and cost of the parameter derivatives of log F and log(1 - F) of the Poisson mixtures negbin2,
// negbin1 and pig, orders 1 to 6, by three routes, on the points of a reference file
// (tests/data/reference/distrib_poisson_mixture_cdf.csv, or distrib_ibeta_cdf.csv, whose binomial points
// are skipped):
//
//   M  the quadrature over the mixing law, log_cdf_dk_by_poisson_mixture<K>, log_ccdf_dk_by_poisson_mixture<K>
//   G  the generic sum of the mass, log_cdf_dk_by_sum<K>, log_ccdf_dk_by_sum<K>
//   H  what the library returns, distrib_log_cdf_dk<K>, distrib_log_ccdf_dk<K> (the laws' members: M where
//      k >= mu and the generic sum's predicted walk is longer than the cut, G otherwise)
//
//   distrib_poisson_mixture_cdf acc  <csv> <out> <route>   every component, computed on the default
//                                       execution space (one kernel per point, one thread per order),
//                                       printed as hexadecimal doubles; resumable
//   distrib_poisson_mixture_cdf cost <csv> <out> <route>   ns per call on one host thread, per point and
//                                       order (best of five batches of at least 20 ms)
//   distrib_poisson_mixture_cdf rate <csv> <out> <route> [copies]   ns per call on the default execution
//                                       space: one kernel per order over every point repeated copies times
//                                       (default 64), timed after a warm-up launch, per law and side
//   distrib_poisson_mixture_cdf err  <csv> <route>         the error of every order against the references,
//                                       per law and side (and, on route H, per route taken), printed to
//                                       stdout
//
// Output line per point (acc, cost): law upper k mu q | the values. law: 0 negbin2, 1 negbin1, 3 pig;
// q = theta for the negative binomials, alpha for pig. The comparison with the references is done by a
// script that reads the hexadecimal values.
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/pig.hpp>
#include <laplace/distrib/poisson_mixture_cdf.hpp>

#include <Kokkos_Core.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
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

KOKKOS_INLINE_FUNCTION int order_offset(int K) { return (K * (K + 1)) / 2 - 1; }

template <int K, class D>
KOKKOS_INLINE_FUNCTION void route_order(const D& d, double y, char route, int upper, double* o) {
  ld::sym_tensor<2, K> t;
  if (route == 'M') t = upper ? ld::log_ccdf_dk_by_poisson_mixture<K>(d, y) : ld::log_cdf_dk_by_poisson_mixture<K>(d, y);
  else if (route == 'G') t = upper ? ld::log_ccdf_dk_by_sum<K>(d, y) : ld::log_cdf_dk_by_sum<K>(d, y);
  else t = upper ? ld::distrib_log_ccdf_dk<K>(d, y) : ld::distrib_log_cdf_dk<K>(d, y);
  for (int i = 0; i <= K; ++i) o[i] = t[i];
}

template <int K>
KOKKOS_INLINE_FUNCTION void order_of(const cdf_point& p, char route, double* o) {
  const double y = p.k;
  if (p.law == 0) route_order<K>(ld::negbin2_distrib{p.mu, p.q}, y, route, p.upper, o);
  else if (p.law == 1) route_order<K>(ld::negbin1_distrib{p.mu, p.q}, y, route, p.upper, o);
  else route_order<K>(ld::pig_distrib{p.mu, p.q}, y, route, p.upper, o);
}

KOKKOS_INLINE_FUNCTION void one_order(const cdf_point& p, char route, int K, double* o) {
  switch (K) {
    case 1: order_of<1>(p, route, o); break;
    case 2: order_of<2>(p, route, o); break;
    case 3: order_of<3>(p, route, o); break;
    case 4: order_of<4>(p, route, o); break;
    case 5: order_of<5>(p, route, o); break;
    default: order_of<6>(p, route, o); break;
  }
}

std::vector<cdf_point> read_points(const char* path) {
  std::set<cdf_point> s;
  FILE* f = std::fopen(path, "r");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(1);
  }
  char line[512];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    char* c[9];
    int n = 0;
    for (char* t = std::strtok(line, ",\n"); t && n < 9; t = std::strtok(nullptr, ",\n")) c[n++] = t;
    if (n < 9) continue;
    const int law = std::atoi(c[0]);
    if (law != 0 && law != 1 && law != 3) continue;  // the binomial is not a Poisson mixture
    s.insert({law, std::atoi(c[1]), std::atoi(c[2]), std::strtod(c[7], nullptr), std::strtod(c[8], nullptr)});
  }
  std::fclose(f);
  return {s.begin(), s.end()};
}

std::string head_of(const cdf_point& p) {
  char b[160];
  std::snprintf(b, sizeof b, "%d %d %d %a %a", p.law, p.upper, p.k, p.mu, p.q);
  return b;
}

std::set<std::string> heads_in(const char* path) {
  std::set<std::string> s;
  FILE* f = std::fopen(path, "r");
  if (!f) return s;
  char line[8192];
  while (std::fgets(line, sizeof line, f)) {
    int law, up, k;
    char a[64], b[64];
    if (std::sscanf(line, "%d %d %d %63s %63s", &law, &up, &k, a, b) == 5)
      s.insert(head_of({law, up, k, std::strtod(a, nullptr), std::strtod(b, nullptr)}));
  }
  std::fclose(f);
  return s;
}

int run_acc(const std::vector<cdf_point>& pts, char route, const char* out_path) {
  const auto done = heads_in(out_path);
  FILE* o = std::fopen(out_path, "a");
  Kokkos::View<double[27]> out("out");
  auto h = Kokkos::create_mirror_view(out);
  for (const auto& p : pts) {
    const std::string hd = head_of(p);
    if (done.count(hd)) continue;
    Kokkos::parallel_for(
        "poisson_mixture_point", Kokkos::RangePolicy<>(0, 6), KOKKOS_LAMBDA(int j) {
          double v[7];
          one_order(p, route, j + 1, v);
          for (int q = 0; q < j + 2; ++q) out(order_offset(j + 1) + q) = v[q];
        });
    Kokkos::fence();
    Kokkos::deep_copy(h, out);
    std::fprintf(o, "%s |", hd.c_str());
    for (int q = 0; q < 27; ++q) std::fprintf(o, " %a", h(q));
    std::fprintf(o, "\n");
    std::fflush(o);
  }
  std::fclose(o);
  return 0;
}

volatile double sink;

int run_cost(const std::vector<cdf_point>& pts, char route, FILE* o) {
  using clk = std::chrono::steady_clock;
  for (const auto& p : pts) {
    std::fprintf(o, "%s |", head_of(p).c_str());
    for (int K = 1; K <= 6; ++K) {
      double v[7], best = 1e300;
      for (int batch = 0; batch < 5; ++batch) {
        long reps = 0;
        const auto t0 = clk::now();
        double el = 0.0;
        do {
          one_order(p, route, K, v);
          sink = v[0];
          ++reps;
          el = std::chrono::duration<double>(clk::now() - t0).count();
        } while (el < 0.02);
        best = el / reps < best ? el / reps : best;
        if (el / reps > 0.1) break;
      }
      std::fprintf(o, " %.4g", best * 1e9);
      if (best > 1.0) {  // the rest of the orders would take too long
        for (int J = K + 1; J <= 6; ++J) std::fprintf(o, " nan");
        break;
      }
    }
    std::fprintf(o, "\n");
    std::fflush(o);
  }
  return 0;
}

// ns per call on the default execution space, per law and side, all points of that group repeated
int run_rate(const std::vector<cdf_point>& pts, char route, int copies, FILE* o) {
  using clk = std::chrono::steady_clock;
  for (int law : {0, 1, 3})
    for (int upper = 0; upper <= 1; ++upper) {
      std::vector<cdf_point> g;
      for (const auto& p : pts)
        if (p.law == law && p.upper == upper) g.push_back(p);
      if (g.empty()) continue;
      const int n = int(g.size()) * copies;
      Kokkos::View<cdf_point*> dp("points", n);
      auto hp = Kokkos::create_mirror_view(dp);
      for (int i = 0; i < n; ++i) hp(i) = g[i % g.size()];
      Kokkos::deep_copy(dp, hp);
      Kokkos::View<double*> sum("sum", n);
      std::fprintf(o, "law %d upper %d points %zu calls %d |", law, upper, g.size(), n);
      for (int K = 1; K <= 6; ++K) {
        auto launch = [&] {
          Kokkos::parallel_for(
              "poisson_mixture_rate", n, KOKKOS_LAMBDA(int i) {
                double v[7];
                one_order(dp(i), route, K, v);
                sum(i) = v[0];
              });
          Kokkos::fence();
        };
        launch();  // warm-up
        const auto t0 = clk::now();
        launch();
        std::fprintf(o, " %.4g", std::chrono::duration<double>(clk::now() - t0).count() * 1e9 / n);
      }
      std::fprintf(o, "\n");
      std::fflush(o);
    }
  return 0;
}

template <class D>
bool takes_mixture_distrib(const D& d, int k, double mu) {
  double w[1], r[1];
  d.template poisson_mixing_shape_dk<0>(w, r);
  const double walk =
      ld::detail_poisson_mixture::predicted_walk(ld::detail_poisson_mixture::mixing_rate<D::poisson_mixing_law>(r[0]));
  return k >= mu && walk > D::poisson_mixing_walk_cut;
}

bool takes_mixture(const cdf_point& p) {
  if (p.law == 0) return takes_mixture_distrib(ld::negbin2_distrib{p.mu, p.q}, p.k, p.mu);
  if (p.law == 1) return takes_mixture_distrib(ld::negbin1_distrib{p.mu, p.q}, p.k, p.mu);
  return takes_mixture_distrib(ld::pig_distrib{p.mu, p.q}, p.k, p.mu);
}

struct err_group {
  int cells = 0;
  int within = 0;
  double worst[6] = {};
};

int run_err(const std::vector<cdf_point>& pts, const char* csv, char route) {
  std::map<std::tuple<int, int, int, double, double>, std::array<double, 27>> refs;
  FILE* f = std::fopen(csv, "r");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", csv);
    std::exit(1);
  }
  char line[512];
  std::fgets(line, sizeof line, f);
  while (std::fgets(line, sizeof line, f)) {
    char* c[9];
    int n = 0;
    for (char* t = std::strtok(line, ",\n"); t && n < 9; t = std::strtok(nullptr, ",\n")) c[n++] = t;
    if (n < 9) continue;
    const int law = std::atoi(c[0]);
    if (law != 0 && law != 1 && law != 3) continue;
    const int upper = std::atoi(c[1]), k = std::atoi(c[2]), K = std::atoi(c[3]), s = std::atoi(c[4]);
    if (K < 1 || K > 6 || s < 0 || s > K) continue;
    const double hi = std::strtod(c[5], nullptr), lo = std::strtod(c[6], nullptr);
    const double mu = std::strtod(c[7], nullptr), q = std::strtod(c[8], nullptr);
    const auto key = std::make_tuple(law, upper, k, mu, q);
    auto it = refs.find(key);
    if (it == refs.end()) {
      std::array<double, 27> a;
      a.fill(NAN);
      it = refs.emplace(key, a).first;
    }
    it->second[order_offset(K) + s] = hi + lo;
  }
  std::fclose(f);

  std::map<std::tuple<int, int, int>, err_group> groups;
  Kokkos::View<double[27]> out("out");
  auto h = Kokkos::create_mirror_view(out);
  for (const auto& p : pts) {
    const auto ref_it = refs.find(std::make_tuple(p.law, p.upper, p.k, p.mu, p.q));
    if (ref_it == refs.end()) continue;
    // LAPLACE_ERR_TIMES set: one launch per order, each timed, one line per cell on stderr
    const bool timed = std::getenv("LAPLACE_ERR_TIMES") != nullptr;
    double secs[6] = {0, 0, 0, 0, 0, 0};
    for (int j0 = 0; j0 < 6; j0 += timed ? 1 : 6) {
      const auto t0 = std::chrono::steady_clock::now();
      Kokkos::parallel_for(
          "poisson_mixture_point", Kokkos::RangePolicy<>(j0, timed ? j0 + 1 : 6), KOKKOS_LAMBDA(int j) {
            double v[7];
            one_order(p, route, j + 1, v);
            for (int q = 0; q < j + 2; ++q) out(order_offset(j + 1) + q) = v[q];
          });
      Kokkos::fence();
      secs[j0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    if (timed)
      std::fprintf(stderr, "time law %d upper %d k %d mu %.17g q %.17g %s | %.3g %.3g %.3g %.3g %.3g %.3g s\n",
                   p.law, p.upper, p.k, p.mu, p.q, takes_mixture(p) ? "quadrature" : "generic", secs[0], secs[1],
                   secs[2], secs[3], secs[4], secs[5]);
    Kokkos::deep_copy(h, out);

    const int sub = route == 'H' ? (takes_mixture(p) ? 0 : 1) : 0;
    auto& grp = groups[std::make_tuple(p.law, p.upper, sub)];
    bool ok = true;
    for (int K = 1; K <= 6; ++K) {
      bool has_ref = false;
      double big = 0.0, num = 0.0;
      for (int s = 0; s <= K; ++s) {
        const double r = ref_it->second[order_offset(K) + s];
        if (!std::isfinite(r)) continue;
        has_ref = true;
        big = std::fmax(big, std::fabs(r));
        const double x = h(order_offset(K) + s);
        num = std::fmax(num, std::isfinite(x) ? std::fabs(x - r) : INFINITY);
      }
      if (!has_ref) continue;
      const double err = num / (big * 0x1p-52);
      grp.worst[K - 1] = std::fmax(grp.worst[K - 1], err);
      if (!(err <= 100.0 * K)) ok = false;
    }
    ++grp.cells;
    if (ok) ++grp.within;
  }

  for (int law : {0, 1, 3})
    for (int upper = 0; upper <= 1; ++upper) {
      const int n_sub = route == 'H' ? 2 : 1;
      for (int sub = 0; sub < n_sub; ++sub) {
        const auto it = groups.find(std::make_tuple(law, upper, sub));
        if (it == groups.end() || it->second.cells == 0) continue;
        const auto& g = it->second;
        const char* lab = route == 'H' ? (sub == 0 ? "quadrature" : "generic sum") : "all";
        std::printf("law %d upper %d %-11s cells %d within %d | %.3g %.3g %.3g %.3g %.3g %.3g\n",
                    law, upper, lab, g.cells, g.within,
                    g.worst[0], g.worst[1], g.worst[2], g.worst[3], g.worst[4], g.worst[5]);
      }
    }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 1;
  {
    const bool is_err = argc >= 2 && std::strcmp(argv[1], "err") == 0;
    if (argc < (is_err ? 4 : 5)) {
      std::fprintf(stderr, "usage: %s acc|cost|rate <csv> <out> <route M|G|H> [copies]\n", argv[0]);
      std::fprintf(stderr, "       %s err <csv> <route M|G|H>\n", argv[0]);
    } else {
      const auto pts = read_points(argv[2]);
      const char route = argv[is_err ? 3 : 4][0];
      std::fprintf(stderr, "%zu points, route %c\n", pts.size(), route);
      if (is_err) {
        rc = run_err(pts, argv[2], route);
      } else if (std::strcmp(argv[1], "acc") == 0) {
        rc = run_acc(pts, route, argv[3]);
      } else {
        FILE* o = std::fopen(argv[3], "w");
        rc = std::strcmp(argv[1], "rate") == 0 ? run_rate(pts, route, argc > 5 ? std::atoi(argv[5]) : 64, o)
                                               : run_cost(pts, route, o);
        std::fclose(o);
      }
    }
  }
  Kokkos::finalize();
  return rc;
}
