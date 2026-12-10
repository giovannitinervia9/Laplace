// Accuracy of the generic sum of the expected information (expected_info_by_integral, orders 0 to 4) on
// poisson and negbin2 as the mean grows from 30 to 1e5, in both forms (score, the library's default, and
// hessian), against tests/data/reference/distrib_generic_info_mean.csv (mpmath from the definition). For each
// law, form and order: the error in eps of the order's largest reference component, the number of terms
// summed, and the cancellation ratio max_m sum_y |p(y) h_m(y)| / (order's largest), the factor by which the
// sum's terms exceed its result. The body of detail_generic::expected_info_sum is repeated here only to read
// the term count and the sums of absolute values; its values are checked bit for bit against
// expected_info_by_integral. Runs on the host.
// Usage: distrib_generic_info_mean [csv]
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ld = laplace::distrib;
namespace dg = laplace::distrib::detail_generic;

struct order_result {
  std::vector<double> v;
  long evals = 0;
  std::vector<double> l1;
  bool same_as_library = true;
};

template <int K, ld::info_form F, class D>
order_result measure(const D& d0) {
  constexpr int N = F == ld::info_form::hessian ? K + 2 : K + 1;
  order_result o;
  auto run = [&](const auto& d) {
    using W = std::decay_t<decltype(d)>;
    constexpr int P = W::n_params, KC = K == 0 ? 1 : K;
    constexpr int n_pairs = ld::sym_tensor<P, 2>::size, n_c = K == 0 ? 1 : ld::sym_tensor<P, KC>::size,
                  M = n_pairs * n_c;
    bool valid[M];
    {
      int m = 0;
      for (int a = 0; a < P; ++a)
        for (int b = a; b < P; ++b) {
          int c[KC] = {};
          for (int pos = 0; pos < n_c; ++pos, ++m, dg::next_multi_index<P, K>(c))
            valid[m] = dg::info_component_valid<W, K>(a, b, c, F);
        }
    }
    double l1[M] = {};
    const auto r = dg::expectation_vec_by_integral<M>(d, [&](double y, double* v) {
      dg::log_density_partials<P, N> L_;
      L_.fill(d, y);
      int c[KC] = {};
      for (int pos = 0; pos < n_c; ++pos, dg::next_multi_index<P, K>(c))
        dg::info_integrands<K, P>(L_, c, F, valid + pos, v + pos, n_c);
      const double mass = std::exp(dg::log_density(d, y));
      for (int m = 0; m < M; ++m) l1[m] += std::fabs(v[m]) * mass;
    });
    o.evals = r.evals;
    for (int m = 0; m < M; ++m) {
      o.v.push_back(valid[m] && r.converged[m] ? r.value[m] : NAN);
      o.l1.push_back(l1[m]);
    }
  };
  if constexpr (dg::has_y_free_terms<D>) run(dg::y_free_terms_view<D, N>{d0, d0.template y_free_terms<N>()});
  else run(d0);
  const auto lib = ld::expected_info_by_integral<K, F>(d0);
  constexpr int P = D::n_params;
  for (std::size_t m = 0; m < o.v.size(); ++m) {
    double x;
    if constexpr (K == 0) x = lib[int(m)];
    else x = lib.pair[int(m) / ld::sym_tensor<P, K>::size][int(m) % ld::sym_tensor<P, K>::size];
    if (std::memcmp(&x, &o.v[m], sizeof x) != 0 && !(std::isnan(x) && std::isnan(o.v[m]))) o.same_as_library = false;
  }
  return o;
}

template <ld::info_form F, class D>
void report_form(const char* label, const D& d, const std::vector<int>& k, const std::vector<double>& ref) {
  const order_result r[5] = {measure<0, F>(d), measure<1, F>(d), measure<2, F>(d), measure<3, F>(d), measure<4, F>(d)};
  std::printf("%-26s %-7s", label, F == ld::info_form::hessian ? "hessian" : "score");
  for (int K = 0; K <= 4; ++K) {
    double big = 0, err = 0, l1 = 0;
    std::size_t j = 0;
    for (std::size_t i = 0; i < ref.size(); ++i)
      if (k[i] == K) big = std::fmax(big, std::fabs(ref[i]));
    for (std::size_t i = 0; i < ref.size(); ++i)
      if (k[i] == K) {
        const double x = r[K].v[j];
        err = std::fmax(err, std::isfinite(x) ? std::fabs(x - ref[i]) / (big * 0x1p-52) : INFINITY);
        l1 = std::fmax(l1, r[K].l1[j]);
        ++j;
      }
    std::printf(" | o%d %9.3g eps %7ld terms ratio %8.3g%s", K, err, r[K].evals, l1 / big,
                r[K].same_as_library ? "" : " (differs from library)");
  }
  std::printf("\n");
}

template <class D>
void report(const char* label, const D& d, const std::vector<int>& k, const std::vector<double>& ref) {
  static_assert(ld::generic_info_form<D>() == ld::info_form::score);
  report_form<ld::info_form::score>(label, d, k, ref);
  report_form<ld::info_form::hessian>(label, d, k, ref);
}

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard(argc, argv);
  const char* path = argc > 1 ? argv[1] : LAPLACE_REFERENCE_DIR "/distrib_generic_info_mean.csv";
  std::FILE* f = std::fopen(path, "r");
  if (!f) { std::printf("cannot open %s\n", path); return 1; }
  char line[512];
  std::fgets(line, sizeof line, f);
  struct cell { char law[8]; double mu, th; std::vector<int> k; std::vector<double> ref; };
  std::vector<cell> cells;
  int last = -1;
  while (std::fgets(line, sizeof line, f)) {
    int ci, k, pr, comp;
    char law[8], a[64], b[64], v[64];
    if (std::sscanf(line, "%d,%7[^,],%63[^,],%63[^,],%d,%d,%d,%63s", &ci, law, a, b, &k, &pr, &comp, v) != 8) continue;
    if (ci != last) {
      last = ci;
      cells.push_back({});
      std::strcpy(cells.back().law, law);
      cells.back().mu = std::strtod(a, nullptr);
      cells.back().th = std::strtod(b, nullptr);
    }
    cells.back().k.push_back(k);
    cells.back().ref.push_back(std::strtod(v, nullptr));
  }
  std::fclose(f);
  for (const auto& c : cells) {
    char lab[64];
    if (std::strcmp(c.law, "po") == 0) {
      std::snprintf(lab, sizeof lab, "poisson(%g)", c.mu);
      report(lab, ld::poisson_distrib{c.mu}, c.k, c.ref);
    } else {
      std::snprintf(lab, sizeof lab, "negbin2(%g, %g)", c.mu, c.th);
      report(lab, ld::negbin2_distrib{c.mu, c.th}, c.k, c.ref);
    }
  }
  return 0;
}
