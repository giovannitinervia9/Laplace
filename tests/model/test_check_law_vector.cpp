// The check of a law of several numbers: laws of the library, and one mistake in each function (laplace::model::check_law).
#include "check_law_common.hpp"

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/dirichlet.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/ordinal.hpp>
#include <laplace/model/model_error.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <string>
#include <vector>

namespace {

using covariance = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using gaussian = ld::mvgaussian1_distrib<covariance>;

// the Gaussian law with one function multiplied by 1.01 in one entry, or with a constant added to the log-density
class wrong_law final : public lm::checkable_vector_law {
 public:
  explicit wrong_law(int order) : order_(order) {}
  lm::checked_vector_shape shape() const override { return right_.shape(); }
  double log_density(const double* p, const double* y) const override {
    return right_.log_density(p, y) + (order_ == 0 ? 0.1 : 0.0);
  }
  std::vector<double> first(const double* p, const double* y) const override { return wrong(1, right_.first(p, y)); }
  std::vector<double> second(const double* p, const double* y) const override { return wrong(2, right_.second(p, y)); }
  std::vector<double> third(const double* p, const double* y, const double* u) const override {
    return wrong(3, right_.third(p, y, u));
  }
  double fourth(const double* p, const double* y, const double* u, const double* v) const override {
    return right_.fourth(p, y, u, v) * (order_ == 4 ? 1.01 : 1.0);
  }
  const laplace::engine::unit_law_operations& operations() const override { return right_.operations(); }
  laplace::engine::row_distrib_instance instance() const override { return right_.instance(); }

 private:
  int order_;
  lm::checkable_law_of<gaussian> right_{gaussian(covariance(2))};
  std::vector<double> wrong(int order, std::vector<double> v) const {
    if (order == order_) v.back() *= 1.01;
    return v;
  }
};

}  // namespace

TEST_CASE("check law: the Gaussian law of two numbers") { check_right("the draws", gaussian(covariance(2))); }
TEST_CASE("check law: the Student t law of two numbers") {
  check_right("the draws", ld::mvstudent_t1_distrib<covariance>(covariance(2)));
}
TEST_CASE("check law: laws of counts and of shares") {
  check_right("the density; the draws", ld::multinomial_distrib(3, 0.0));
  check_right("the density; the draws", ld::ordinal_distrib{});
  check_right("the density; the draws", ld::dirichlet_distrib(3));
}

TEST_CASE("check law: a mistake in each function of a law of two numbers") {
  const char* const checks[5] = {"the density", "the first derivatives of the log-density in the parameters",
                                 "the second derivatives of the log-density in the parameters",
                                 "the third derivatives of the log-density, along a direction",
                                 "the fourth derivatives of the log-density, along two directions"};
  for (int order = 0; order < 5; ++order) {
    CAPTURE(order);
    std::string last;
    try {
      lm::check_law("tested", wrong_law(order), [&](const std::string& check) { last = check; });
      FAIL("the check did not fail");
    } catch (const lm::model_error& e) {
      INFO(e.what());
      CHECK(e.code() == lm::model_error_code::law_check_failed);
      CHECK(last == checks[order]);
      CHECK(std::string(e.what()).find("mu[1] = ") != std::string::npos);
    }
  }
}
