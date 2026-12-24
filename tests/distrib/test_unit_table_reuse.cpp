// The table of the matrix kept by a unit kernel between units (detail/lambda_table.hpp): when it is
// kept, when it is filled again, and that the derivatives do not depend on it.
#include <doctest/doctest.h>

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <limits>
#include <random>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using corr = lp::unstructured_corr_pdmat;

// `table` gives the first number of the table in a unit's state; the matrix parameters of par start at q0.
template <class Law, class Table>
void check_reuse(const char* label, const Law& law, std::vector<double> par, int q0, Table table) {
  INFO(label);
  using kernel_type = ld::mv_unit_kernel<Law>;
  static_assert(ld::detail_mv_unit::keeps_lambda_table<kernel_type>);
  const kernel_type kern(law);
  const int d = law.dim();
  const int P = kern.param_size();
  REQUIRE(static_cast<int>(par.size()) == P);
  std::mt19937_64 rng(11);
  std::normal_distribution<double> nd(0.0, 0.7);
  std::vector<double> y(static_cast<std::size_t>(d)), M(static_cast<std::size_t>(P) * P), xi(static_cast<std::size_t>(P));
  for (double& v : xi) v = nd(rng);
  for (int p = 0; p < P; ++p)
    for (int q = p; q < P; ++q) M[p * P + q] = M[q * P + p] = nd(rng);

  const auto all = [&](int order, std::vector<double>& w, bool reuse) {
    const int A = order == 4 ? 1 : 0;
    std::vector<double> out(static_cast<std::size_t>(2 + 2 * P + 2 * P * P), 0.0);
    auto u = kern.prepare(y.data(), par.data(), order, A, w.data(), reuse);
    out[0] = kern.value(u);
    kern.d1(u, out.data() + 2);
    kern.d2(u, out.data() + 2 + P);
    if (order >= 3) {
      kern.set_directions(u, A > 0 ? xi.data() : nullptr);
      kern.d3_contracted(u, M.data(), out.data() + 2 + P + P * P, A > 0 ? out.data() + 2 + 2 * P + P * P : nullptr);
    }
    if (order == 4) kern.d4_contracted(u, M.data(), out.data() + 1);
    return out;
  };

  std::vector<double> kept(static_cast<std::size_t>(kern.scratch_size(4, 1)), 3.0);
  kept[0] = 0.0;
  for (int unit = 0; unit < 12; ++unit) {
    for (double& v : y) v = nd(rng);
    par[0] += 0.05;                                    // a parameter of the mean or of a margin: the table stays
    if (unit % 4 == 3) par[static_cast<std::size_t>(q0)] += 0.1;  // a parameter of the matrix
    const int order = unit < 6 ? 2 : unit < 9 ? 3 : 4;
    std::vector<double> fresh(kept.size(), std::numeric_limits<double>::quiet_NaN());
    CHECK(all(order, kept, true) == all(order, fresh, false));
  }

  // a number of the table changed by hand stays while eta and the order do, and goes when one changes
  const auto first = [&](int order, bool reuse) -> double& {
    return *table(kern.prepare(y.data(), par.data(), order, 0, kept.data(), reuse));
  };
  first(2, false) = 77.0;
  CHECK(first(2, true) == 77.0);
  CHECK(first(2, false) != 77.0);
  first(2, true) = 77.0;
  CHECK(first(3, true) != 77.0);
  first(3, true) = 77.0;
  par[static_cast<std::size_t>(q0)] += 0.1;
  CHECK(first(3, true) != 77.0);
  first(3, true) = 77.0;
  kept[0] = 0.0;
  CHECK(first(3, true) != 77.0);
  first(3, true) = 77.0;
  par[static_cast<std::size_t>(q0)] = std::numeric_limits<double>::quiet_NaN();
  CHECK_FALSE(first(3, true) == 77.0);
  first(3, true) = 77.0;
  CHECK_FALSE(first(3, true) == 77.0);
}

}  // namespace

TEST_CASE("mv_unit table reuse: the matrix's derivatives are kept while its parameters do not change") {
  const auto map_table = [](const auto& u) { return u.map_table; };
  using scaled = lp::unit_diagonal_scaled_pdmat<corr>;
  check_reuse("Gaussian, D R D", ld::mvgaussian1_distrib<scaled>(scaled(corr(3))),
              {0.1, -0.2, 0.3, 0.1, -0.1, 0.2, 0.3, -0.2, 0.25}, 6, map_table);
  using factor = lp::factor_analytic_pdmat;
  check_reuse("Student t, one factor", ld::mvstudent_t2_distrib<factor>(factor(3, 1)),
              {0.1, -0.2, 0.3, 0.1, 0.4, -0.5, 0.2, -0.1, 0.1, 6.0}, 3, map_table);
  using copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib>;
  check_reuse("copula", copula(corr(3), {0, 0, 0}), {0.1, 0.8, -0.2, 1.1, 0.3, 0.9, 0.3, -0.2, 0.25}, 6,
              [](const auto& u) { return u.G_d; });
}
