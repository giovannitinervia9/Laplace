// Bit-for-bit equality between penalty_evaluator::prox_at() and coordinate j of
// penalty_evaluator::prox() for separable penalties (lasso, elastic net,
// diagonal maps, MCP, SCAD, heterogeneous product, smooth generic prox) and
// the default route for non-separable penalties (group lasso, first-difference
// lasso). Plain host code, no Kokkos kernel.
#include <doctest/doctest.h>

#include <laplace/distrib/enet.hpp>
#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/laplace2.hpp>
#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>
#include <laplace/penalty/linear_map_penalty.hpp>
#include <laplace/penalty/nonconvex_penalty.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace prox_of_coordinate_test {

namespace ld = laplace::distrib;
namespace lpen = laplace::penalty;
namespace le = laplace::engine;

template <class D>
using uam = ld::univariate_as_multivariate<D>;
template <class... M>
using product = ld::independent_product_distrib<M...>;
template <class M>
using component = ld::independent_product_component<M>;

using laplace2_prod = product<uam<ld::laplace2_distrib>>;
using enet_prod = product<uam<ld::enet_distrib>>;
using mixed_prod = product<uam<ld::enet_distrib>, uam<ld::laplace2_distrib>>;
using phuber_prod = product<uam<ld::pseudohuber_distrib>>;

using lasso_pen = lpen::distrib_penalty<laplace2_prod>;
using enet_pen = lpen::distrib_penalty<enet_prod>;
using mixed_pen = lpen::distrib_penalty<mixed_prod>;
using phuber_pen = lpen::distrib_penalty<phuber_prod>;
using diag_lasso_pen = lpen::linear_map_penalty<lasso_pen, lpen::diagonal_map>;
using diag_enet_pen = lpen::linear_map_penalty<enet_pen, lpen::diagonal_map>;
using diag_mcp_pen = lpen::linear_map_penalty<lpen::mcp_penalty, lpen::diagonal_map>;
using diag_scad_pen = lpen::linear_map_penalty<lpen::scad_penalty, lpen::diagonal_map>;

using group_law = ld::mvpowerexp1_distrib<laplace::pdmat::scaled_identity_pdmat>;
using group_pen = lpen::distrib_penalty<group_law>;
using diff_lasso_pen = lpen::linear_map_penalty<lasso_pen, lpen::difference_map<1>>;

namespace dpt = le::detail_penalty_term;
static_assert(dpt::has_prox_beta_at<lasso_pen>);
static_assert(dpt::has_prox_beta_at<enet_pen>);
static_assert(dpt::has_prox_beta_at<mixed_pen>);
static_assert(dpt::has_prox_beta_at<phuber_pen>);
static_assert(dpt::has_prox_beta_at<lpen::mcp_penalty>);
static_assert(dpt::has_prox_beta_at<lpen::scad_penalty>);
static_assert(dpt::has_prox_beta_at<diag_lasso_pen>);
static_assert(dpt::has_prox_beta_at<diag_enet_pen>);
static_assert(dpt::has_prox_beta_at<diag_mcp_pen>);
static_assert(dpt::has_prox_beta_at<diag_scad_pen>);
static_assert(!dpt::has_prox_beta_at<group_pen>);
static_assert(!dpt::has_prox_beta_at<diff_lasso_pen>);

constexpr int dim = 5;
constexpr double diag_weights[dim] = {0.001, 0.5, 1.0, 3.0, 1000.0};
constexpr double base_values[] = {0.0, -0.0, 1e-300, 0.3, -0.3, 2.0, -2.0, 50.0};
constexpr double steps[] = {0.0, 1e-8, 0.1, 0.9, 3.0};

bool same_bits(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

// Checks every coordinate j, step t, and value v (including the kink thresholds
// and their adjacent doubles when kink_slope_kind() is finite). When separable
// is true, the other coordinates of the full vector are 0.7 + 0.1 * i; when
// false (the default route), they are zero.
template <class P>
void check_prox_at(const P& p, const std::vector<double>& theta, bool separable) {
  le::penalty_evaluator_of<P> e(p);
  e.set_theta(theta.data());
  const int d = e.dim();
  REQUIRE(d == dim);
  std::vector<double> vec(d), out(d);
  const double inf = std::numeric_limits<double>::infinity();
  int count = 0;
  for (int j = 0; j < d; ++j) {
    for (double t : steps) {
      std::vector<double> vs(std::begin(base_values), std::end(base_values));
      if (e.kink_slope_kind() == lpen::penalty_kink_slope_kind::finite) {
        const auto k = e.kink_slope(j);
        if (k.rate != 0.0) {
          const double lo = k.location - t * k.rate;
          const double hi = k.location + t * k.rate;
          vs.push_back(std::nextafter(lo, -inf));
          vs.push_back(lo);
          vs.push_back(std::nextafter(lo, inf));
          vs.push_back(std::nextafter(hi, -inf));
          vs.push_back(hi);
          vs.push_back(std::nextafter(hi, inf));
        }
      }
      for (double v : vs) {
        for (int i = 0; i < d; ++i) vec[i] = separable ? (0.7 + 0.1 * i) : 0.0;
        vec[j] = v;
        e.prox(vec.data(), t, out.data());
        const double single = e.prox_at(j, v, t);
        CHECK(same_bits(single, out[j]));
        if (!std::isnan(single)) ++count;
      }
    }
  }
  CHECK(count > 0);
}

}  // namespace prox_of_coordinate_test

using namespace prox_of_coordinate_test;

TEST_CASE("prox_at: lasso (laplace2 product, shared rate)") {
  const lasso_pen p(laplace2_prod(component<uam<ld::laplace2_distrib>>{{}, dim, 1, nullptr}));
  check_prox_at(p, {1.5}, true);
}

TEST_CASE("prox_at: lasso (laplace2 product, rate per coordinate)") {
  const lasso_pen p(laplace2_prod(component<uam<ld::laplace2_distrib>>{{}, dim, dim, nullptr}));
  check_prox_at(p, {0.4, 1.0, 1.7, 2.5, 0.8}, true);
}

TEST_CASE("prox_at: lasso (laplace2 product, nonzero prior location mu0)") {
  const double mu0[dim] = {0.2, -0.5, 0.0, 1.1, -0.3};
  const lasso_pen p(laplace2_prod(component<uam<ld::laplace2_distrib>>{{}, dim, 1, nullptr}), mu0);
  check_prox_at(p, {1.5}, true);
}

TEST_CASE("prox_at: elastic net (enet product, shared)") {
  const enet_pen p(enet_prod(component<uam<ld::enet_distrib>>{{}, dim, 1, nullptr}));
  check_prox_at(p, {1.4, 0.6}, true);
}

TEST_CASE("prox_at: adaptive lasso (laplace2 through diagonal_map)") {
  const lasso_pen inner(laplace2_prod(component<uam<ld::laplace2_distrib>>{{}, dim, 1, nullptr}));
  const diag_lasso_pen p(inner, lpen::diagonal_map(diag_weights, dim));
  check_prox_at(p, {1.5}, true);
}

TEST_CASE("prox_at: elastic net through diagonal_map") {
  const enet_pen inner(enet_prod(component<uam<ld::enet_distrib>>{{}, dim, 1, nullptr}));
  const diag_enet_pen p(inner, lpen::diagonal_map(diag_weights, dim));
  check_prox_at(p, {1.4, 0.6}, true);
}

TEST_CASE("prox_at: mcp alone") {
  const lpen::mcp_penalty p{dim};
  check_prox_at(p, {1.2, 2.5}, true);
}

TEST_CASE("prox_at: mcp through diagonal_map") {
  const diag_mcp_pen p(lpen::mcp_penalty{dim}, lpen::diagonal_map(diag_weights, dim));
  check_prox_at(p, {1.2, 2.5}, true);
}

TEST_CASE("prox_at: scad alone") {
  const lpen::scad_penalty p{dim};
  check_prox_at(p, {1.2, 3.7}, true);
}

TEST_CASE("prox_at: scad through diagonal_map") {
  const diag_scad_pen p(lpen::scad_penalty{dim}, lpen::diagonal_map(diag_weights, dim));
  check_prox_at(p, {1.2, 3.7}, true);
}

TEST_CASE("prox_at: heterogeneous product (enet 2 copies, laplace2 3 copies)") {
  const mixed_pen p(mixed_prod(component<uam<ld::enet_distrib>>{{}, 2, 1, nullptr},
                               component<uam<ld::laplace2_distrib>>{{}, 3, 1, nullptr}));
  check_prox_at(p, {1.4, 0.6, 1.8}, true);
}

TEST_CASE("prox_at: smooth law by the generic prox (pseudohuber)") {
  const phuber_pen p(phuber_prod(component<uam<ld::pseudohuber_distrib>>{{}, dim, 1, nullptr}));
  check_prox_at(p, {1.5, 0.7}, true);
}

TEST_CASE("prox_at: default route, group lasso (mvpowerexp1 with radial kink)") {
  laplace::pdmat::scaled_identity_pdmat id;
  id.dim = dim;
  const group_pen p{group_law(id)};
  check_prox_at(p, {std::log(0.8), 0.5}, false);
}

TEST_CASE("prox_at: default route, lasso on first differences (difference_map<1>)") {
  const lasso_pen inner(laplace2_prod(component<uam<ld::laplace2_distrib>>{{}, dim - 1, 1, nullptr}));
  const diff_lasso_pen p(inner, lpen::difference_map<1>(dim));
  check_prox_at(p, {1.5}, false);
}
