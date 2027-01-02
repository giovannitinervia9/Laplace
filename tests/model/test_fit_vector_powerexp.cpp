// Multivariate power exponential: fits in scale and precision forms against the textbook log-density, and the plan, which
// has no expected information for it.
#include "fit_vector_common.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>

using namespace fit_vector_test;

namespace {

// Textbook log-likelihood of the bivariate power exponential at free parameters
// (a.mu, b.mu, log sd[a], log sd[b], atanh correlation, log beta).
double powerexp_log_likelihood(const vector_data& v, const std::array<double, 6>& free) {
  const double mu0 = free[0];
  const double mu1 = free[1];
  const double sd0 = std::exp(free[2]);
  const double sd1 = std::exp(free[3]);
  const double rho = std::tanh(free[4]);
  const double b = std::exp(free[5]);
  const matrix V = {sd0 * sd0, sd0 * sd1 * rho, sd0 * sd1 * rho, sd1 * sd1};
  const auto inv = invert(V, 2);

  const double d = 2.0;
  const double constant_part = std::log(b) + std::lgamma(0.5 * d) - 0.5 * d * std::log(std::numbers::pi) -
                               std::lgamma(0.5 * d / b) - (0.5 * d / b) * std::log(2.0) - 0.5 * inv.log_det;

  double sum = 0.0;
  for (std::size_t i = 0; i < static_cast<std::size_t>(v.n); ++i) {
    const double r0 = v.y[2 * i] - mu0;
    const double r1 = v.y[2 * i + 1] - mu1;
    const double q = inv.inverse[0] * r0 * r0 + 2.0 * inv.inverse[1] * r0 * r1 + inv.inverse[3] * r1 * r1;
    sum += constant_part - 0.5 * std::pow(q, b);
  }
  return sum;
}

}  // namespace

TEST_CASE("fit: bivariate power exponential in scale and precision forms matches textbook density") {
  const vector_data v = sample(400, {1.0, 0.0, 0.6, 0.9}, 2, 107, true);

  // Check the textbook reference at beta = 1 against the Gaussian maximum.
  const double s00 = v.covariance[0];
  const double s01 = v.covariance[1];
  const double s11 = v.covariance[3];
  const std::array<double, 6> gaussian_point = {v.mean[0], v.mean[1], 0.5 * std::log(s00), 0.5 * std::log(s11),
                                                std::atanh(s01 / std::sqrt(s00 * s11)), 0.0};
  check_close("powerexp reference at beta = 1", powerexp_log_likelihood(v, gaussian_point),
              gaussian_maximum(v, v.covariance), 1e-14);

  const lm::fitted_model f1 = fitted(v, lm::mvpowerexp_distrib());
  const std::array<double, 6> free = {free_value(f1, "a.mu"), free_value(f1, "b.mu"), free_value(f1, "sd[a]"),
                                      free_value(f1, "sd[b]"), free_value(f1, "correlation"), free_value(f1, "beta")};
  const double ll = powerexp_log_likelihood(v, free);
  check_close("mvpowerexp log-likelihood", f1.conditional_log_likelihood(), ll, value_bound);

  for (std::size_t k = 0; k < free.size(); ++k) {
    for (const double step : {-0.01, 0.01}) {
      std::array<double, 6> moved = free;
      moved[k] += step;
      CHECK(powerexp_log_likelihood(v, moved) < ll);
    }
  }

  const lm::fitted_model f2 = fitted(v, lm::mvpowerexp2_distrib());
  check_close("mvpowerexp2 vs mvpowerexp log-likelihood", f2.conditional_log_likelihood(),
              f1.conditional_log_likelihood(), value_bound);
  check_close("mvpowerexp2 vs mvpowerexp beta", free_value(f2, "beta"), free_value(f1, "beta"), estimate_bound);
}

TEST_CASE("plan: the vector power exponential has one remark on its shape, held or not") {
  const vector_data v = sample(40, {1.0, 0.0, 0.6, 0.9}, 2, 107);
  const auto shape_remarks = [&](const lm::distrib_description& law) {
    lm::model_description m;
    m.response(v.names, law);
    std::string all;
    for (const std::string& r : lm::check(m, v.table).remarks)
      if (r.find("is not smooth") != std::string::npos) all += r;
    return all;
  };
  for (const auto& law : {lm::mvpowerexp_distrib(), lm::mvpowerexp2_distrib()}) {
    CHECK(shape_remarks(law) == "The log-density of `" + law.name +
                                    "` is not smooth at a row whose response equals the location in every coordinate: there "
                                    "its gradient in the location is not finite with `beta` at 1/2 or less, and its Hessian "
                                    "with `beta` below 1.");
    // with the shape held the remark says only what holds at that value
    const auto at = [&](double beta) { return shape_remarks(lm::distrib_description(law).hold("beta", beta)); };
    const std::string start = "The log-density of `" + law.name +
                              "` is not smooth at a row whose response equals the location in every coordinate: there its ";
    CHECK(at(1.0).empty());
    CHECK(at(2.5).empty());
    CHECK(at(0.75) == start + "Hessian in the location is not finite with `beta` held at 0.75.");
    CHECK(at(0.5) == start + "gradient and its Hessian in the location are not finite with `beta` held at 0.5.");
  }
  CHECK(shape_remarks(lm::mvgaussian_distrib()).empty());
}

TEST_CASE("plan: the vector power exponential has no expected information") {
  const vector_data v = sample(40, {1.0, 0.0, 0.6, 0.9}, 2, 107);
  const auto model = [&](const lm::distrib_description& law) {
    lm::model_description m;
    m.response(v.names, law);
    return m;
  };
  CHECK(lm::check(model(lm::mvgaussian_distrib()), v.table).law.expected_information);
  lm::fit_options determinant, curvature;
  determinant.determinant_information = lm::information_kind::expected;
  curvature.inner_curvature = lm::curvature_kind::expected;
  for (const auto& law : {lm::mvpowerexp_distrib(), lm::mvpowerexp2_distrib()}) {
    CHECK_FALSE(lm::check(model(law), v.table).law.expected_information);
    for (const lm::fit_options& o : {determinant, curvature}) {
      std::string text;
      try {
        (void)lm::check(model(law), v.table, o);
      } catch (const lm::model_validation_error& e) {
        text = e.what();
      }
      CHECK(text.find("the expected information is asked for, and `" + law.name + "`") != std::string::npos);
    }
  }
}
