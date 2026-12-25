// The start of row_model_start_value() for every multivariate law. Which start a law gets depends on what it
// declares: a start from the mean and covariance of the sample (theta alone, or with the dense parameter), or one
// that reads the sample itself and gives all the parameters. The others are refused.
#include <doctest/doctest.h>

#include <laplace/distrib/dirichlet.hpp>
#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/mvpowerexp2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/mvstudent_t2.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lp = laplace::pdmat;

using diagonal = lp::diagonal_pdmat;
using copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<lp::unstructured_corr_pdmat>,
                                             ld::gaussian1_distrib, ld::gamma1_distrib>;

const std::vector<double> plane = {5.1, 2.0, 5.9, 1.2, 4.2, 2.9, 5.5, 2.4, 6.3, 0.8, 4.7, 1.9, 5.0, 2.2, 5.8, 1.1};
const std::vector<double> shares = {0.2, 0.3, 0.5, 0.1, 0.45, 0.45, 0.3, 0.3, 0.4, 0.25, 0.15, 0.6, 0.15, 0.35, 0.5};
const std::vector<double> counts = {2, 3, 5, 1, 4, 5, 3, 3, 4, 2, 2, 6, 1, 4, 5};

// every parameter reads an intercept of its own, so that the start is the vector of the parameters
template <class Law>
std::vector<double> engine_start(const Law& law, const std::vector<double>& y, int P) {
  const int d = law.dim(), n = static_cast<int>(y.size()) / d;
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = P;
  s.distrib = 0;
  s.response_dimension = d;
  s.y = y;
  s.n_global = P;
  for (int p = 0; p < P; ++p) {
    s.design.push_back(le::design_column(p, one, p));
    s.param_value.push_back(p);
  }
  s.distrib_instance = le::make_row_distrib_instance(law);
  return le::row_model_start_value<le::distrib_list<Law>>(le::build_row_model(s, P, 8));
}

template <class Law>
ld::distrib_mv_sample_summary summary_of(const Law& law, const std::vector<double>& y) {
  return ld::summarize_mv_sample(y.data(), static_cast<int>(y.size()) / law.dim(), law.dim());
}

// the sample mean, then the theta that the law gives from the summary
template <class Law>
void check_mean_and_theta(const char* name, const Law& law) {
  INFO(std::string(name));
  const auto s = summary_of(law, plane);
  std::vector<double> want(law.dim() + law.theta_size());
  for (int j = 0; j < law.dim(); ++j) want[j] = s.mean[j];
  law.start_value(s, want.data() + law.dim());
  CHECK(engine_start(law, plane, static_cast<int>(want.size())) == want);
}

// both the dense parameter, of D values, and theta from the summary
template <class Law>
void check_dense_and_theta(const char* name, const Law& law, const std::vector<double>& y, int D) {
  INFO(std::string(name));
  std::vector<double> want(D + law.theta_size() + 1);  // one more, so that the pointer to theta is always valid
  law.start_value(summary_of(law, y), want.data() + D, want.data());
  want.pop_back();
  CHECK(engine_start(law, y, static_cast<int>(want.size())) == want);
}

}  // namespace

TEST_CASE("engine vector start: laws that start from the mean and the covariance of the sample") {
  check_mean_and_theta("mvgaussian1", ld::mvgaussian1_distrib<diagonal>(diagonal(2)));
  check_mean_and_theta("mvgaussian2", ld::mvgaussian2_distrib<diagonal>(diagonal(2)));
  check_mean_and_theta("mvstudent_t1", ld::mvstudent_t1_distrib<diagonal>(diagonal(2)));
  check_mean_and_theta("mvstudent_t2", ld::mvstudent_t2_distrib<diagonal>(diagonal(2)));
  check_mean_and_theta("mvpowerexp1", ld::mvpowerexp1_distrib<diagonal>(diagonal(2)));
  check_mean_and_theta("mvpowerexp2", ld::mvpowerexp2_distrib<diagonal>(diagonal(2)));
  check_dense_and_theta("dirichlet", ld::dirichlet_distrib(3), shares, 2);
  check_dense_and_theta("multinomial", ld::multinomial_distrib(3, 10.0), counts, 2);
}

TEST_CASE("engine vector start: a law without a start is refused") {
  using uam = ld::univariate_as_multivariate<ld::gaussian1_distrib>;
  std::string message;
  try {
    (void)engine_start(ld::independent_product_distrib<uam>({{}, 2, 1, nullptr}), plane, 3);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  INFO(message);
  CHECK(message.find("declares no start; give x0") != std::string::npos);
}

TEST_CASE("engine vector start: the copula starts from the sample itself") {
  const copula law(lp::unstructured_corr_pdmat(2), {0, 1});
  std::vector<double> want(law.param_size(0));
  law.start_value(plane.data(), 8, want.data());
  CHECK(engine_start(law, plane, static_cast<int>(want.size())) == want);
}
