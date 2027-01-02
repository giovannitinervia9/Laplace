// Finite mixtures and latent classes of binomial distributions: tail values against a direct long double sum,
// generic tail derivatives of orders 1 to 3 against five-point differences, and a grouped latent-class model.

#include "latent_class_common.hpp"

#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/generic_cdf.hpp>

#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace latent_class_test;

template <int K> using binomials = ld::finite_mixture_distrib<ld::binomial_distrib, K>;
template <class D> concept has_cdf_derivative = requires(const D d) { d.log_cdf_d1(0.0); };
static_assert(!has_cdf_derivative<binomials<2>>);
static_assert(has_cdf_derivative<ld::finite_mixture_distrib<ld::poisson_distrib, 2>>);

constexpr double fd_step = 1e-4;
// with MSVC long double is double, and the differences of the references have its rounding over the step
constexpr bool long_double_is_double = std::numeric_limits<long double>::digits == std::numeric_limits<double>::digits;

long double binom_pmf(int n, int i, long double mu) {
  long double c = 1.0L;
  for (int j = 1; j <= i; ++j) c = c * (n - i + j) / j;
  return c * std::pow(mu, static_cast<long double>(i)) * std::pow(1.0L - mu, static_cast<long double>(n - i));
}

template <int K>
binomials<K> law(const std::vector<double>& p) {
  binomials<K> d{};
  for (int k = 0; k < K; ++k) d.component[k] = {p[k], 9.0};
  for (int k = 0; k < K - 1; ++k) d.mix_alr[k] = p[K + k];
  return d;
}

template <int K>
long double tail(const std::vector<double>& p, int y, bool upper) {
  long double w[K], s = 1.0L;
  w[K - 1] = 1.0L;
  for (int k = 0; k < K - 1; ++k) w[k] = std::exp(static_cast<long double>(p[K + k])), s += w[k];
  for (int k = 0; k < K; ++k) w[k] /= s;
  long double sum = 0.0L;
  for (int i = upper ? y + 1 : 0; i <= (upper ? 9 : y); ++i)
    for (int k = 0; k < K; ++k) sum += w[k] * binom_pmf(9, i, static_cast<long double>(p[k]));
  return std::log(sum);
}

template <int N, int K>
ld::sym_tensor<binomials<K>::n_params, N> tail_dk(const std::vector<double>& p, int y, bool upper) {
  return upper ? ld::distrib_log_ccdf_dk<N>(law<K>(p), y) : ld::distrib_log_cdf_dk<N>(law<K>(p), y);
}

template <class F>
auto diff5(F&& f, std::vector<double> p, int j) {
  const double p0 = p[j];
  auto at = [&](double s) { return p[j] = p0 + s, f(p); };
  return (at(-2.0 * fd_step) - 8.0 * at(-fd_step) + 8.0 * at(fd_step) - at(2.0 * fd_step)) / (12.0 * fd_step);
}

template <int P, int M, class F>
ld::sym_tensor<P, M> diff5_t(F&& f, std::vector<double> p, int j) {
  const double p0 = p[j];
  auto at = [&](double s) { return p[j] = p0 + s, f(p); };
  const auto a = at(-2.0 * fd_step), b = at(-fd_step), c = at(fd_step), d = at(2.0 * fd_step);
  ld::sym_tensor<P, M> r;
  for (int i = 0; i < ld::sym_tensor<P, M>::size; ++i) r[i] = (a[i] - 8.0 * b[i] + 8.0 * c[i] - d[i]) / (12.0 * fd_step);
  return r;
}

template <int K>
void check_cdf(const std::vector<double>& p) {
  constexpr int P = binomials<K>::n_params;
  double e0 = 0.0, e[4] = {};
  bool finite = true;
  auto upd = [&](double& err, double got, double ref) {
    finite = finite && std::isfinite(got);
    err = std::max(err, std::abs(got - ref) / std::max(1.0, std::abs(ref)));
  };
  for (int y = 0; y <= 8; ++y)
    for (bool upper : {false, true}) {
      const auto d = law<K>(p);
      upd(e0, upper ? d.log_ccdf(y) : d.log_cdf(y), static_cast<double>(tail<K>(p, y, upper)));
      auto f0 = [&](const std::vector<double>& q) { return tail<K>(q, y, upper); };
      auto dk1 = [&](const std::vector<double>& q) { return tail_dk<1, K>(q, y, upper); };
      auto dk2 = [&](const std::vector<double>& q) { return tail_dk<2, K>(q, y, upper); };
      const auto d1 = dk1(p); const auto d2 = dk2(p); const auto d3 = tail_dk<3, K>(p, y, upper);
      double df0[P]; ld::sym_tensor<P, 1> df1[P]; ld::sym_tensor<P, 2> df2[P];
      for (int j = 0; j < P; ++j)
        df0[j] = static_cast<double>(diff5(f0, p, j)), df1[j] = diff5_t<P, 1>(dk1, p, j), df2[j] = diff5_t<P, 2>(dk2, p, j);
      for (int i1 = 0; i1 < P; ++i1) upd(e[1], d1[i1], df0[i1]);
      for (int i1 = 0, p2 = 0, p3 = 0; i1 < P; ++i1)
        for (int i2 = i1; i2 < P; ++i2, ++p2) {
          upd(e[2], d2[p2], df1[i2][i1]);
          for (int i3 = i2; i3 < P; ++i3, ++p3) upd(e[3], d3[p3], df2[i3][p2]);
        }
    }
  CHECK(finite);
  MESSAGE("binomial mixture, K = " << K << ": value " << e0 << ", orders 1 to 3 " << e[1] << ", " << e[2] << ", " << e[3]);
  // gcc, K = 2 and 3: value 2.2e-16, orders 2.4e-13, 2.1e-11, 2.8e-10, the rounding of the differences
  CHECK(e0 <= 1e-15);
  CHECK(e[1] <= (long_double_is_double ? 2e-11 : 1e-12));  // 6.1e-12 with MSVC
  CHECK(e[2] <= 1e-10);
  CHECK(e[3] <= 1e-9);
}

}  // namespace

TEST_CASE("finite mixture: the tails of a mixture of two binomials") { check_cdf<2>({0.25, 0.7, 0.4}); }
TEST_CASE("finite mixture: the tails of a mixture of three binomials") { check_cdf<3>({0.15, 0.5, 0.85, 0.4, -0.3}); }

TEST_CASE("latent class: a latent class of binomials per group") {
  const std::vector<double> y = {1, 2, 2, 7, 8, 6, 3, 5, 4, 0, 9, 4}, sizes = {9, 10, 8, 9, 10, 8, 9, 10, 8, 9, 10, 8};
  const std::vector<double> x = {0.25, 0.7, 0.4}, one(12, 1.0);
  const std::vector<int> group = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3};
  le::row_model_spec m;
  m.y = y, m.group = group, m.n_groups = 4, m.group_width = 0;
  m.n_predictors = 3, m.n_global = 3, m.distrib = 0, m.latent_classes = 2;
  m.reduction.kind = le::row_reduction_kind::log_sum_exp;
  m.design = {le::design_column(0, one, 0), le::design_column(1, one, 1), le::design_column(2, one, 2)};
  m.param_value = {0, 1, 2}, m.data_column = {sizes}, m.distrib_data = {0};
  m.distrib_instance = le::make_row_distrib_instance(binomials<2>{});
  const auto model = le::build_row_model(m, binomials<2>::n_params);
  auto ref_F = [&](const std::vector<double>& p) {
    const long double e0 = std::exp(static_cast<long double>(p[2])), w[2] = {e0 / (1.0L + e0), 1.0L / (1.0L + e0)};
    long double F = 0.0L;
    for (int g = 0; g < 4; ++g) {
      long double gs = 0.0L;
      for (int k = 0; k < 2; ++k) {
        long double prod = w[k];
        for (int i = 3 * g; i < 3 * g + 3; ++i)
          prod *= binom_pmf(static_cast<int>(sizes[i]), static_cast<int>(y[i]), static_cast<long double>(p[k]));
        gs += prod;
      }
      F -= std::log(gs);
    }
    return F;
  };
  const double F_got = run<binomials<2>>(model, x, le::row_quantity::value).value, F_ref = static_cast<double>(ref_F(x));
  const double eF = std::abs(F_got - F_ref) / std::max(1.0, std::abs(F_ref));
  MESSAGE("latent class binomial: value " << eF);
  REQUIRE(std::isfinite(F_got));
  CHECK(eF <= 1e-15);
  const auto g_got = run<binomials<2>>(model, x, le::row_quantity::gradient).gradient;
  REQUIRE(g_got.size() == 3);
  double eg = 0.0;
  for (int j = 0; j < 3; ++j) {
    REQUIRE(std::isfinite(g_got[j]));
    const double g_ref = static_cast<double>(diff5(ref_F, x, j));
    eg = std::max(eg, std::abs(g_got[j] - g_ref) / std::max(1.0, std::abs(g_ref)));
  }
  MESSAGE("latent class binomial: gradient " << eg);
  CHECK(eg <= (long_double_is_double ? 1e-10 : 5e-12));  // gcc: 1.1e-12, MSVC: 3.7e-11, the rounding of the differences
}
