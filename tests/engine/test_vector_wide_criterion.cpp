// The Laplace marginal criterion with 4 and 8 Gaussian components and a free correlation: its gradient and Hessian
// against central differences. The memory that a pass needs per thread is checked by the pass itself.
#include "vector_wide_common.hpp"

#include "censored_fit.hpp"

namespace {

using namespace vector_wide_test;

constexpr double bound_grad = 5e-10;
constexpr double bound_hess = 1e-11;

void check(int d, int n, int n_links) {
  const auto c = make_model(d, n, n_links);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(c.spec, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const auto e = censored_fit_test::check_criterion<laws>(c.model, pen, hyper, le::row_model_start_value<laws>(c.model),
                                                          {std::log(0.4)}, 1e-3);
  MESSAGE(c.name, ": grad err ", e.grad_err, " of ", e.grad_scale, ", hess err ", e.hess_err, " of ", e.hess_scale);
  CHECK(e.grad_err <= bound_grad * (1.0 + e.grad_scale));
  CHECK(e.hess_err <= bound_hess * (1.0 + e.hess_scale));
}

template <class F>
std::string refusal(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

}  // namespace

TEST_CASE("engine vector: marginal criterion with 4 components and a free correlation") { check(4, 120, 2); }

TEST_CASE("engine vector: marginal criterion with 8 components and a free correlation") { check(8, 160, 9); }

// 1700 coordinates and 8 directions: a thread of the information pass holds one matrix (12 MB), one of the pass of
// order 4 holds eight (93 MB, above the 83.9 MB of Kokkos on the host)
TEST_CASE("engine vector: a pass of order 4 above the memory of one thread is refused by name") {
  constexpr int d = 2, P = 5, n = 2, N = 1700, A = 8;
  const auto law = make_law(d);
  le::row_model_spec s;
  s.n_predictors = P;
  s.response_dimension = d;
  s.n_global = N;
  s.y = {0.3, -0.2, 0.1, 0.4};
  for (int c = 0; c < N; ++c) s.design.push_back(le::design_column(c % P, std::vector<double>(n, 0.01), c));
  s.param_value = {0, 1, 2, 3, 4};
  s.distrib_instance = le::make_row_distrib_instance(law);
  const auto m = le::build_row_model(s, P);
  const std::vector<double> x(N, 0.0);
  CHECK(std::isfinite(
      vector_unit_test::run_vector_rows<law_type, le::row_quantity::observed_information>(m, law, x).value));
  const std::string text = refusal([&] {
    vector_unit_test::run_vector_outer<law_type, 4>(m, law, x, std::vector<double>(m.view.information_size, 0.0),
                                                    std::vector<double>(static_cast<std::size_t>(N) * A, 0.0), A);
  });
  CAPTURE(text);
  CHECK(contains(text, "assemble_vector_outer_rows"));
  CHECK(contains(text, "order 4"));
  CHECK(contains(text, " MB of scratch"));
}

TEST_CASE("engine vector: the criterion of a model above its memory limit is refused by the pass, with the need") {
  auto c = make_model(8, 40, 9);
  c.spec.scratch_memory_limit = 1024;
  const auto m = le::build_row_model(c.spec, static_cast<int>(c.spec.param_value.size()), 8);
  le::laplace_marginal_criterion<laws> criterion(m, {engine_test::group_gaussian_prior(c.spec, 0, 0, 1.0)},
                                                 {{engine_test::log_link()}}, {}, {}, c.x);
  laplace::optimizers::optimizer_vector u("u", 1), g("g", 1);
  laplace::optimizers::dense_curvature_matrix H("H", 1, 1);
  const std::string text = refusal([&] { criterion.value_gradient_curvature(u, g, H); });
  CAPTURE(text);
  CHECK(contains(text, "assemble_vector_rows"));
  CHECK(contains(text, " bytes of scratch per thread"));
  CHECK(contains(text, "the scratch_memory_limit is"));
}
