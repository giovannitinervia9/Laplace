// make_design_penalty_terms() from a penalty whose type is erased, against the call with the penalty itself: the
// marginal criterion with its gradient and Hessian, the terms, the refusals, and what the terms own.
#include "normal_score_common.hpp"

#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/engine/penalty_design.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace normal_score_criterion_test;

using scaled_ar1 = lpd::unit_diagonal_scaled_pdmat<lpd::ar1_pdmat>;
using gaussian_prior = lpen::distrib_penalty<ld::mvgaussian1_distrib<scaled_ar1>>;
using normal_score_prior =
    lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gaussian1_distrib, ld::gaussian1_distrib>;
using designs = std::vector<le::hyperparameter_design>;

gaussian_prior gaussian() { return gaussian_prior(ld::mvgaussian1_distrib<scaled_ar1>(scaled_ar1(lpd::ar1_pdmat(2)))); }

template <class P>
std::unique_ptr<le::penalty_evaluator> erased(const P& p) {
  return std::make_unique<le::penalty_evaluator_of<P>>(p);
}

// the value, the gradient and the Hessian of the criterion, one after the other
std::vector<double> criterion_numbers(const le::row_model& model, const std::vector<le::penalty_term>& terms,
                                      const std::vector<double>& u) {
  const std::vector<le::penalty_hyperparameter> hyper(u.size() - 1);
  le::laplace_marginal_criterion<poisson_list> criterion(model, terms, hyper, {0}, {}, tight());
  const int A = criterion.n_outer();
  REQUIRE(A == static_cast<int>(u.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  std::vector<double> r = {criterion.value_gradient_curvature(vec(u), g, H)};
  for (int a = 0; a < A; ++a) r.push_back(g(a));
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < A; ++b) r.push_back(H(a, b));
  for (const double v : r) REQUIRE(std::isfinite(v));
  return r;
}

void check_same_terms(const std::vector<le::penalty_term>& a, const std::vector<le::penalty_term>& b) {
  REQUIRE(a.size() == b.size());
  for (std::size_t t = 0; t < a.size(); ++t) {
    CHECK(a[t].replicates == b[t].replicates);
    CHECK(a[t].theta_source == b[t].theta_source);
    CHECK(a[t].theta_value == b[t].theta_value);
    CHECK(a[t].penalty->theta_size() == b[t].penalty->theta_size());
  }
}

// the row kernels sum in an order that depends on the threads: with one, the two routes give the same digits
void check_same_numbers(const std::string& label, const std::vector<double>& got, const std::vector<double>& ref) {
  REQUIRE(got.size() == ref.size());
  const bool one_thread = Kokkos::DefaultExecutionSpace().concurrency() == 1;
  double largest = 0.0, scale = 1.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    largest = std::max(largest, std::abs(got[i] - ref[i]));
    scale = std::max(scale, std::abs(ref[i]));
  }
  MESSAGE(label, ": largest difference ", largest, ", largest number ", scale);
  CHECK(largest <= (one_thread ? 0.0 : 1e-13 * scale));
}

template <class P>
void compare_routes(const std::string& label, const P& p, const designs& design, const std::vector<double>& u) {
  const auto table = read_reference_csv();
  const auto spec = poisson_model_spec(table.at("gaussian_gamma,centre,y"));
  const auto model = le::build_row_model(spec, 1, 7);
  const auto reps = group_replicates(spec);
  const auto typed = le::make_design_penalty_terms(p, reps, design);
  auto evaluator = erased(p);
  // hyperparameters set before the call have no effect, and the terms outlive the evaluator
  evaluator->set_theta(std::vector<double>(static_cast<std::size_t>(p.theta_size()), 0.6).data());
  const auto terms = le::make_design_penalty_terms(*evaluator, reps, design);
  evaluator.reset();
  check_same_terms(terms, typed);
  check_same_numbers(label, criterion_numbers(model, terms, u), criterion_numbers(model, typed, u));
}

const std::vector<double> ones(4, 1.0);                                      // one row per group
const std::vector<double> with_w = {1.0, -0.5, 1.0, 0.2, 1.0, 0.7, 1.0, 1.1};  // (1, w) per group

std::string refusal(const std::vector<std::vector<int>>& reps, const designs& design, const auto& p) {
  try {
    (void)le::make_design_penalty_terms(p, reps, design);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

template <class P>
void check_same_refusal(const P& p, const std::vector<std::vector<int>>& reps, const designs& design,
                        const std::string& expected) {
  CHECK(refusal(reps, design, p) == expected);
  CHECK(refusal(reps, design, static_cast<const le::penalty_evaluator&>(*erased(p))) == expected);
}

}  // namespace

TEST_CASE("penalty design, type erased: no hyperparameter with an explanatory variable") {
  const designs design = {{identity_link(), {0}, ones, 0.0}, {identity_link(), {1}, ones, 0.0}, {identity_link(), {}, {}, 0.3}};
  compare_routes("no variable", gaussian(), design, {std::log(0.3), std::log(0.4), 3.0});
}

TEST_CASE("penalty design, type erased: one hyperparameter with an explanatory variable") {
  const designs design = {{identity_link(), {0, 1}, with_w, 0.0}, {identity_link(), {2}, ones, 0.0},
                          {identity_link(), {3}, ones, 0.0}};
  compare_routes("one", gaussian(), design, {std::log(0.3), 0.2, std::log(0.4), 0.3, 3.0});
}

TEST_CASE("penalty design, type erased: several hyperparameters with explanatory variables") {
  const designs matrix = {{identity_link(), {0, 1}, with_w, 0.0}, {identity_link(), {2, 1}, with_w, 0.0},
                          {identity_link(), {3, 4}, with_w, 0.0}};
  const std::vector<double> u = {std::log(0.3), 0.2, std::log(0.4), 0.3, -0.1, 3.0};
  compare_routes("several, Gaussian", gaussian(), matrix, u);

  // a penalty that adds a term to the criterion and keeps what it computed per replicate
  const normal_score_prior p(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gaussian1_distrib{},
                             ld::gaussian1_distrib{});
  const designs scores = {{identity_link(), {}, {}, 0.0}, {log_link(), {0, 1}, with_w, 0.0}, {identity_link(), {}, {}, 0.0},
                          {log_link(), {2, 1}, with_w, 0.0}, {identity_link(), {3, 4}, with_w, 0.0}};
  compare_routes("several, normal scores", p, scores, u);
}

TEST_CASE("penalty design, type erased: the refusals") {
  const std::vector<std::vector<int>> reps = {{0, 1}, {2, 3}};
  const std::vector<double> two(2, 1.0);
  const designs valid = {{identity_link(), {0}, two, 0.0}, {identity_link(), {1}, two, 0.0}, {identity_link(), {}, {}, 0.0}};
  CHECK(refusal(reps, valid, gaussian()).empty());
  const auto check = [&](const std::vector<std::vector<int>>& r, const auto& change, const std::string& expected) {
    designs d = valid;
    change(d);
    check_same_refusal(gaussian(), r, d, "make_design_penalty_terms: " + expected);
  };
  const auto nothing = [](designs&) {};
  check(reps, [](designs& d) { d.pop_back(); }, "one design per hyperparameter");
  check({}, nothing, "at least one replicate is required");
  check({{0, 1}, {2}}, nothing, "a replicate of the wrong length");
  check(reps, [](designs& d) { d[0].rows = {1.0}; }, "rows size does not match replicates times outer");
  check(reps, [](designs& d) { d[0].outer = {-1}; }, "an outer index below 0");
  check(reps, [](designs& d) { d[0].outer = {0, 0}, d[0].rows.assign(4, 1.0); },
        "duplicate outer index in one hyperparameter");
  check(reps, [](designs& d) { d[0].rows[1] = std::nan(""); }, "non-finite row entry");

  using lasso_law = ld::univariate_as_multivariate<ld::laplace1_distrib>;
  check_same_refusal(lpen::distrib_penalty<lasso_law>{lasso_law(ld::laplace1_distrib{})}, {{0}}, {{log_link(), {0}, {1.0}, 0.0}},
                     "make_design_penalty_terms: penalties with kinks are not supported");
}
