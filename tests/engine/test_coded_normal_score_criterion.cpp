// The Laplace marginal criterion with effects whose laws are chosen by a code: the references and the bounds of the
// typed penalty, and the same refusals.
#include "normal_score_common.hpp"

#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <stdexcept>
#include <string>

namespace {

using namespace normal_score_criterion_test;

using coupling = ld::mvgaussian1_distrib<lpd::ar1_pdmat>;
using coded = lpen::coded_normal_score_penalty<coupling, ld::student_t1_distrib, ld::gamma1_distrib, ld::gaussian1_distrib>;
constexpr int student = 0, gamma = 1, gaussian = 2;

// the bounds of test_normal_score_criterion_gamma.cpp and test_normal_score_criterion_student.cpp
constexpr double bound_centre[3] = {2e-15, 1e-12, 1e-12};
constexpr double bound_tail[3] = {2e-15, 1e-11, 1e-12};

void run_gaussian_gamma(const char* dataset, const double (&bound)[3]) {
  criterion_case("gaussian_gamma", dataset, coded(coupling(lpd::ar1_pdmat(2)), {gaussian, gamma}), {-1, 0, 1, 2, 3},
                 std::vector<double>(5, 0.0), {{log_link()}, {log_link()}, {log_link()}, {identity_link()}}, bound);
}

void run_gamma_student(const char* dataset, const double (&bound)[3]) {
  criterion_case("gamma_student", dataset, coded(coupling(lpd::ar1_pdmat(2)), {gamma, student}), {0, 1, -1, 2, 3, 4},
                 std::vector<double>(6, 0.0),
                 {{log_link()}, {log_link()}, {log_link()}, {log_link()}, {identity_link()}}, bound);
}

template <class F>
std::string refusal(const F& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

}  // namespace

TEST_CASE("engine coded normal score criterion: gaussian_gamma") {
  run_gaussian_gamma("centre", bound_centre);
  run_gaussian_gamma("tail", bound_tail);
}

TEST_CASE("engine coded normal score criterion: gamma_student") {
  run_gamma_student("centre", bound_centre);
  run_gamma_student("tail", bound_tail);
}

TEST_CASE("engine coded normal score criterion: refusals") {
  const auto spec = poisson_model_spec(read_reference_csv().at("gaussian_gamma,centre,y"));
  const auto model = le::build_row_model(spec, 1, 7);
  const auto effects = le::make_penalty_term(coded(coupling(lpd::ar1_pdmat(2)), {gaussian, gamma}),
                                             group_replicates(spec), {-1, -1, -1, -1, 0}, {0.0, 0.3, 1.0, 0.4, 0.0});
  const std::vector<le::penalty_hyperparameter> one = {{identity_link()}};

  le::laplace_marginal_criterion<poisson_list> criterion(model, {effects}, one, {0}, {}, tight());
  CHECK(refusal([&] { criterion.set_determinant_information(le::marginal_determinant_information::expected); }) ==
        "laplace_marginal_criterion: the expected information with a penalty that has a criterion term is not in this "
        "version");

  using kinked = ld::univariate_as_multivariate<ld::laplace1_distrib>;
  const lpen::distrib_penalty<kinked> lasso{kinked(ld::laplace1_distrib{})};
  const std::vector<le::penalty_term> both = {effects, le::make_penalty_term(lasso, {{0}}, {-1}, {1.0})};
  CHECK(refusal([&] { le::laplace_marginal_criterion<poisson_list>(model, both, one, {}, {}, tight()); }) ==
        "laplace_marginal_criterion: a penalty with a criterion term together with a penalty with kinks is not in this "
        "version");
}
