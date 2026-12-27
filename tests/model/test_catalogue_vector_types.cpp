// The vector laws of the catalogue against the types of laplace/distrib/ and laplace/pdmat/: what each law declares,
// and, for each structure, that the parameters named are those of the type, in its order and on the scale given.
#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/dirichlet.hpp>
#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/multivariate_unit_missing.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/mvpowerexp2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/compound_symmetry.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/graph.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/pdmat/toeplitz.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace lm = laplace::model;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using laplace::bijector::scalar_bijector;
using laplace::bijector::scalar_bijector_map;

namespace {

template <class D>
concept has_mv_start = requires(const D d, const ld::distrib_mv_sample_summary& s, double* theta) {
  d.start_value(s, theta);
} || requires(const D d, const ld::distrib_mv_sample_summary& s, double* theta, double* x) {
  d.start_value(s, theta, x);
} || requires(const D d, const double* y, double* x) {  // a copula: each margin from its own column
  d.start_value(y, 1, x);
};
template <class D>
concept has_mv_expected_info = requires { &D::template expected_info_dk<0>; };

template <class D>
void check_law(const char* name) {
  CAPTURE(name);
  const lm::distrib_catalogue_entry& e = lm::distrib_catalogue().entry(name);
  CHECK(e.vector);
  CHECK((e.kind == lm::distrib_value_kind::continuous) == (D::kind == ld::distrib_kind::continuous));
  CHECK(e.has_start_value == has_mv_start<D>);
  CHECK(e.has_expected_info == has_mv_expected_info<D>);
  bool matrix = false;
  std::size_t j = 0;
  for (const ld::distrib_mv_param_info& q : D::params) {
    if (q.kind == ld::distrib_mv_param_kind::matrix) {
      matrix = true;
      continue;
    }
    if (e.takes_margins) continue;  // one vector of everything
    REQUIRE(j < e.parameters.size());
    const lm::distrib_parameter& p = e.parameters[j++];
    CAPTURE(p.name);
    const bool shares = q.kind == ld::distrib_mv_param_kind::simplex_vector;
    CHECK(p.name == q.name);
    CHECK(p.location == (j == 1));  // the first parameter
    CHECK(p.lower == q.lower);
    CHECK(p.upper == q.upper);
    CHECK((p.extent == lm::parameter_extent::per_label) == shares);
    CHECK((p.extent == lm::parameter_extent::per_coordinate) == (q.kind == ld::distrib_mv_param_kind::vector));
    CHECK(p.default_link.name == (shares ? "alr" : lm::default_link_map(q.lower, q.upper).name));
    CHECK(p.continuous_order.value_or(ld::infinitely_smooth) == q.regularity);
  }
  CHECK(j == e.parameters.size());
  CHECK(e.takes_structure == matrix);
}

const std::vector<std::string> coordinates = {"0", "1", "2", "3"};
constexpr int dim = 4;

// the parameters of the matrix only
std::vector<lm::described_parameter> matrix_parameters(const lm::structure_description& s) {
  auto table = lm::described_parameters(lm::mvgaussian_distrib(s), coordinates);
  table.erase(table.begin(), table.begin() + dim);
  return table;
}

double natural(const lm::described_parameter& p, double free) {
  const lm::map_description& map = p.default_link;
  if (map.name == "log") return std::exp(free);
  if (map.name == "atanh") return scalar_bijector{scalar_bijector_map::atanh}.inverse(free);
  if (map.name == "bounded") return scalar_bijector::bounded(map.numbers.at(0), map.numbers.at(1)).inverse(free);
  CHECK(map.name == "identity");
  return free;
}

template <class S>
std::vector<double> matrix_of(const S& s, const std::vector<double>& theta) {
  std::vector<double> m(static_cast<std::size_t>(lp::packed_size(dim))),
      w(static_cast<std::size_t>(s.scratch_size()) + 1);
  s.matrix(theta.data(), m.data(), w.data());
  return m;
}

double entry(const std::vector<double>& m, int i, int j) {
  return m[static_cast<std::size_t>(lp::packed_index(i, j))];
}

// one free coordinate away from zero moves, off the diagonal, the entry of the pair in its meaning and no other
template <class S>
void check_pairs(const S& s, const lm::structure_description& described, int skipped = 0) {
  const auto table = matrix_parameters(described);
  REQUIRE(static_cast<int>(table.size()) == s.n_params());
  for (std::size_t k = static_cast<std::size_t>(skipped); k < table.size(); ++k) {
    CAPTURE(table[k].name);
    std::vector<double> theta(table.size(), 0.0);
    theta[k] = 0.5;
    const auto m = matrix_of(s, theta);
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < i; ++j) {
        const std::string pair = "for " + std::to_string(i) + " and " + std::to_string(j);
        CHECK((entry(m, i, j) != 0.0) == (table[k].meaning.find(pair) != std::string::npos));
      }
      if (table[k].meaning.ends_with("for " + std::to_string(i))) CHECK(entry(m, i, i) > 1.5);
    }
  }
}

template <template <class> class D>
void check_missing_and_precision(const char* name, bool precision) {
  using S = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
  CAPTURE(name);
  const lm::distrib_catalogue_entry& e = lm::distrib_catalogue().entry(name);
  CHECK(e.takes_missing_components == ld::mv_unit_missing_rule<D<S>>::available);
  CHECK(e.matrix_is_precision == precision);
}

template <class S>
void check_two_coordinates(const S& s, const lm::structure_description& described) {
  auto table = lm::described_parameters(lm::mvgaussian_distrib(described), {"0", "1"});
  table.erase(table.begin(), table.begin() + 2);
  REQUIRE(table.size() == 1);
  REQUIRE(s.n_params() == 1);
  const double theta = 0.7;
  std::vector<double> m(static_cast<std::size_t>(lp::packed_size(2))),
      w(static_cast<std::size_t>(s.scratch_size()) + 1);
  s.matrix(&theta, m.data(), w.data());
  CHECK(entry(m, 1, 0) == doctest::Approx(natural(table[0], theta)).epsilon(1e-14));
}

}  // namespace

TEST_CASE("vector law catalogue: every entry is that of its type") {
  check_law<ld::mvgaussian1_distrib<lp::diagonal_pdmat>>("mvgaussian");
  check_law<ld::mvgaussian2_distrib<lp::diagonal_pdmat>>("mvgaussian2");
  check_law<ld::mvstudent_t1_distrib<lp::diagonal_pdmat>>("mvstudent");
  check_law<ld::mvstudent_t2_distrib<lp::diagonal_pdmat>>("mvstudent2");
  check_law<ld::mvpowerexp1_distrib<lp::diagonal_pdmat>>("mvpowerexp");
  check_law<ld::mvpowerexp2_distrib<lp::diagonal_pdmat>>("mvpowerexp2");
  check_law<ld::multinomial_distrib>("multinomial");
  check_law<ld::dirichlet_distrib>("dirichlet");
  check_law<ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<lp::ar1_pdmat>, ld::gaussian1_distrib>>("copula");
  using student = ld::elliptical_copula_distrib<ld::mvstudent_t1_distrib<lp::ar1_pdmat>, ld::gaussian1_distrib>;
  check_law<student>("copula");
  // the described parameters are as many as those of the type, for three margins
  const lm::distrib_description g = lm::named_distrib("gaussian1");
  CHECK(static_cast<int>(lm::described_parameters(lm::copula_distrib({g, g, g}, lm::student_coupling(lm::ar1_correlation())),
                                                  {"a", "b", "c"}).size()) ==
        student(lp::ar1_pdmat(3), {0, 0, 0}).param_size(0));
}

TEST_CASE("vector law catalogue: correlations with one coordinate are the entry of the matrix") {
  const std::vector<double> theta = {0.7};
  const auto ar1 = matrix_parameters(lm::ar1_correlation());
  const auto cs = matrix_parameters(lm::compound_symmetry_correlation());
  REQUIRE(ar1.size() == 1);
  REQUIRE(cs.size() == 1);
  CHECK(entry(matrix_of(lp::ar1_pdmat(dim), theta), 1, 0) == doctest::Approx(natural(ar1[0], 0.7)).epsilon(1e-14));
  CHECK(entry(matrix_of(lp::compound_symmetry_pdmat(dim), theta), 3, 0) ==
        doctest::Approx(natural(cs[0], 0.7)).epsilon(1e-14));
}

TEST_CASE("vector law catalogue: free coordinates belong to the pair they name") {
  check_pairs(lp::unstructured_corr_pdmat(dim), lm::unstructured_correlation());
  check_pairs(lp::graph_pdmat(dim, {{0, 1}, {1, 2}, {0, 3}}), lm::graph_correlation({{1, 4}, {2, 1}, {3, 2}}));
  check_pairs(lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>(dim), lm::unstructured_structure());
  check_pairs(lp::unit_diagonal_scaled_pdmat<lp::unstructured_corr_pdmat>(lp::unstructured_corr_pdmat(dim)),
              lm::scaled_structure(lm::unstructured_correlation()), dim);
  CHECK(matrix_parameters(lm::toeplitz_correlation()).size() ==
        static_cast<std::size_t>(lp::toeplitz_pdmat(dim).n_params()));
  // the first coordinate of a Toeplitz correlation is the atanh of the correlation at distance 1
  CHECK(entry(matrix_of(lp::toeplitz_pdmat(dim), {0.7, 0.2, -0.3}), 1, 0) ==
        doctest::Approx(std::tanh(0.7)).epsilon(1e-14));
}

TEST_CASE("vector law catalogue: scales and loadings rebuild the matrix") {
  // scales alone, and before a correlation
  const std::vector<double> scales = {0.1, -0.4, 0.3, 0.8};
  const auto diagonal = matrix_parameters(lm::diagonal_structure());
  REQUIRE(static_cast<int>(diagonal.size()) == lp::diagonal_pdmat(dim).n_params());
  const auto m = matrix_of(lp::diagonal_pdmat(dim), scales);
  std::vector<double> with_correlation = scales;
  with_correlation.push_back(0.6);
  const lp::unit_diagonal_scaled_pdmat<lp::ar1_pdmat> scaled{lp::ar1_pdmat(dim)};
  const auto table = matrix_parameters(lm::scaled_structure(lm::ar1_correlation()));
  REQUIRE(static_cast<int>(table.size()) == scaled.n_params());
  const auto ms = matrix_of(scaled, with_correlation);
  for (int i = 0; i < dim; ++i) {
    const auto k = static_cast<std::size_t>(i);
    CHECK(table[k].name == "sd[" + coordinates[k] + "]");
    CHECK(entry(m, i, i) == doctest::Approx(std::pow(natural(diagonal[k], scales[k]), 2)).epsilon(1e-14));
    CHECK(entry(ms, i, i) == doctest::Approx(std::pow(natural(table[k], scales[k]), 2)).epsilon(1e-14));
  }

  // two factors: M = loadings loadings' + diag(unique_sd^2), the loadings read by their names
  const lp::factor_analytic_pdmat factors(dim, 2);
  const auto named = matrix_parameters(lm::factor_structure(2));
  REQUIRE(static_cast<int>(named.size()) == factors.n_params());
  std::vector<double> theta;
  double loading[dim][2] = {}, unique[dim] = {};
  for (std::size_t k = 0; k < named.size(); ++k) {
    theta.push_back(0.1 * static_cast<double>(k) - 0.35);
    const std::string& name = named[k].name;
    const double value = natural(named[k], theta.back());
    if (named[k].bare_name == "loading")
      loading[name[8] - '0'][name[10] - '1'] = value;
    else
      unique[name[10] - '0'] = value;
  }
  const auto mf = matrix_of(factors, theta);
  for (int i = 0; i < dim; ++i)
    for (int j = 0; j <= i; ++j)
      CHECK(entry(mf, i, j) == doctest::Approx(loading[i][0] * loading[j][0] + loading[i][1] * loading[j][1] +
                                               (i == j ? unique[i] * unique[i] : 0.0))
                                   .epsilon(1e-13));
}

TEST_CASE("vector law catalogue: missing components and precisions") {
  check_missing_and_precision<ld::mvgaussian1_distrib>("mvgaussian", false);
  check_missing_and_precision<ld::mvgaussian2_distrib>("mvgaussian2", true);
  check_missing_and_precision<ld::mvstudent_t1_distrib>("mvstudent", false);
  check_missing_and_precision<ld::mvstudent_t2_distrib>("mvstudent2", true);
  check_missing_and_precision<ld::mvpowerexp1_distrib>("mvpowerexp", false);
  check_missing_and_precision<ld::mvpowerexp2_distrib>("mvpowerexp2", true);
}

TEST_CASE("vector law catalogue: two coordinates") {
  check_two_coordinates(lp::unstructured_corr_pdmat(2), lm::unstructured_correlation());
  check_two_coordinates(lp::ar1_pdmat(2), lm::ar1_correlation());
  check_two_coordinates(lp::toeplitz_pdmat(2), lm::toeplitz_correlation());
  check_two_coordinates(lp::compound_symmetry_pdmat(2), lm::compound_symmetry_correlation());
}

TEST_CASE("vector law catalogue: one scale") {
  const lp::unit_diagonal_scaled_pdmat<lp::ar1_pdmat> common(lp::ar1_pdmat(dim), true);
  const auto common_table = matrix_parameters(lm::common_scale_structure(lm::ar1_correlation()));
  REQUIRE(static_cast<int>(common_table.size()) == common.n_params());
  CHECK(common_table[0].name == "sd");
  const auto common_m = matrix_of(common, {0.3, 0.5});
  for (int i = 0; i < dim; ++i)
    CHECK(entry(common_m, i, i) == doctest::Approx(std::pow(natural(common_table[0], 0.3), 2)).epsilon(1e-14));

  const lp::scaled_identity_pdmat identity(dim);
  const auto identity_table = matrix_parameters(lm::scaled_identity_structure());
  REQUIRE(static_cast<int>(identity_table.size()) == identity.n_params());
  CHECK(identity_table[0].name == "sd");
  const auto identity_m = matrix_of(identity, {0.3});
  for (int i = 0; i < dim; ++i)
    CHECK(entry(identity_m, i, i) == doctest::Approx(std::pow(natural(identity_table[0], 0.3), 2)).epsilon(1e-14));
}
