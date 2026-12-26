// Input that used to end the process, or to be read past its end, and is refused with an exception: a vector response of a
// dimension above that of its unit kernel, and starting vectors of another length than the model's.
// Host code: the kernels are launched by the library's functions.

#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <stdexcept>

namespace {

namespace ld = laplace::distrib;
namespace lpd = laplace::pdmat;
using namespace engine_test;
using namespace fit_accessor_test;
using diagonal_student = ld::mvstudent_t1_distrib<lpd::diagonal_pdmat>;
using scaled_structure = lpd::unit_diagonal_scaled_pdmat<lpd::unstructured_corr_pdmat>;
using scaled_gaussian = ld::mvgaussian1_distrib<scaled_structure>;
using gaussian = le::distrib_list<ld::gaussian1_distrib>;
using vector_distribs = le::distrib_list<diagonal_student, scaled_gaussian>;

le::row_model vector_model(int d, int law) {
  constexpr int n = 4;
  rng r(5);
  le::row_model_spec s;
  s.response_dimension = d;
  for (int i = 0; i < n * d; ++i) s.y.push_back(r.norm());
  s.n_predictors = 1, s.n_global = 1;
  s.design = {le::design_column(0, std::vector<double>(n, 1.0), 0)};
  s.param_value = {0, 0};
  s.distrib = law;
  if (law == 0) {
    s.distrib_instance = le::make_row_distrib_instance(diagonal_student(lpd::diagonal_pdmat(d)));
  } else {
    s.distrib_instance = le::make_row_distrib_instance(scaled_gaussian(scaled_structure(lpd::unstructured_corr_pdmat(d))));
  }
  return le::build_row_model(s, 2);
}

void assemble(const le::row_model& m) {
  Kokkos::View<double*, le::row_model_view::mem> x("x", 1);
  le::row_assembly a;
  le::assemble_row_model<vector_distribs>(m, x, le::row_quantity::value, a);
}

}  // namespace

TEST_CASE("host refusals: a response of a dimension above that of its unit kernel") {
  for (int law : {0, 1}) {
    CAPTURE(law);
    const auto m = vector_model(33, law);
    const char* text = "the response has dimension 33, and this multivariate distrib admits at most 32";
    CHECK_THROWS_WITH_AS(assemble(m), doctest::Contains(text), std::invalid_argument);
    CHECK_THROWS_WITH_AS((void)le::row_model_start_value<vector_distribs>(m), doctest::Contains(text), std::invalid_argument);
    // at 32 the dimension passes, and the number of parameters is what is refused
    CHECK_THROWS_WITH_AS(assemble(vector_model(32, law)), doctest::Contains("differs from kernel parameter count"), std::invalid_argument);
  }
}

TEST_CASE("host refusals: starting vectors of another length") {
  const auto s = gauss_spec(60, 4, 3);
  const auto m = le::build_row_model(s, 2, 7);
  const int N = m.n_coordinates();
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  le::row_model_objective<gaussian, lo::sparse_curvature_matrix> obj(m, pen, {1.0});
  for (int length : {N - 1, N + 1}) {
    const std::string text = "fit_inner: x0 has length " + std::to_string(length) + " and the model has " + std::to_string(N);
    CHECK_THROWS_WITH_AS((void)le::fit_inner(obj, vec(std::vector<double>(length, 0.0)), tight()), doctest::Contains(text.c_str()),
                         std::invalid_argument);
  }
  le::laplace_marginal_criterion<gaussian> crit(m, pen, {{log_link()}}, {2}, {}, std::vector<double>(N, 0.0), tight());
  CHECK_THROWS_WITH_AS((void)le::fit_marginal(crit, vec({0.0})),
                       doctest::Contains("fit_marginal: u0 has length 1 and the criterion has 2 outer coordinates"),
                       std::invalid_argument);
  CHECK(crit.counts().inner_fits == 0);
}
