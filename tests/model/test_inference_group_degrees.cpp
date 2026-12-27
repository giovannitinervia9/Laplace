// The degrees of freedom, the standard errors and the certificate of a fit with a penalty on the norm of groups of
// coefficients, against tools/reference/model_group_degrees.py, the lasso and a closed form.
#include "fit_common.hpp"

#include <laplace/model/block_laws.hpp>

#include <fstream>
#include <map>
#include <sstream>

using namespace fit_test;

namespace {

// The largest error measured is in brackets.
constexpr double bound_fit = 1e-6;     // coefficients and count where the search ends (4.1e-7)
constexpr double bound_error = 1e-7;   // standard errors there, against the lasso (2.0e-8)
constexpr double bound_count = 1e-11;  // counts that do not depend on where it ends (1.6e-12)
const std::vector<int> three_groups = {1, 1, 1, 2, 2, 3}, single_columns = {1, 2, 3, 4, 5, 6};

struct reference_fit {
  std::string law;
  double tau, degrees;
  numbers b;  // the constant first
};
struct references {
  numbers x;  // 14 rows of 6
  std::map<std::string, numbers> y;
  std::vector<reference_fit> fits;
};

references read_references() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/model_group_degrees.csv");
  REQUIRE(in.good());
  references r;
  for (std::string line; std::getline(in, line);) {
    std::stringstream s(line);
    std::vector<std::string> c;
    for (std::string one; std::getline(s, one, ',');) c.push_back(one);
    const auto from = [&](std::size_t first) {
      numbers v;
      for (std::size_t k = first; k < c.size(); ++k) v.push_back(std::strtod(c[k].c_str(), nullptr));
      return v;
    };
    if (c[0] == "x") r.x = from(1);
    if (c[0] == "y") r.y[c[1]] = from(2);
    if (c[0] == "fit") r.fits.push_back({c[1], from(2)[0], from(3)[0], from(4)});
  }
  REQUIRE(r.x.size() == 84);
  REQUIRE(r.fits.size() == 9);
  return r;
}

lm::distrib_description unit_gaussian() { return lm::named_distrib("gaussian1").hold("sigma", 1.0); }

lm::fitted_model fit_groups(const numbers& y, const numbers& x, const lm::distrib_description& law,
                            const lm::distrib_description& penalty, std::vector<int> groups, bool constant_term = true) {
  const int n = static_cast<int>(y.size());
  lm::data_table t;
  t.add_column("y", y);
  t.add_matrix("X", x, n, static_cast<int>(x.size()) / n, lm::matrix_order::row_major);
  lm::model_description m;
  m.response("y", law);
  const auto columns = lm::penalized_term("X", penalty, {.groups = std::move(groups)});
  if (constant_term) m.parameter("mu") = lm::intercept_term() + columns;
  else m.parameter("mu") = columns;
  return lm::fit(m, t, {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
}
lm::fitted_model fit_reference(const references& r, const reference_fit& f, const lm::distrib_description& penalty,
                               std::vector<int> groups) {
  return fit_groups(r.y.at(f.law), r.x, f.law == "gaussian" ? unit_gaussian() : lm::named_distrib("poisson"), penalty,
                    std::move(groups));
}

// the penalty tau |b|, written as |b| / (2 sigma)
lm::distrib_description norm_penalty(double tau) {
  return lm::group_lasso_law({.sigma = lm::hold_value(1.0 / (2.0 * tau))});
}
double total_degrees(const lm::fitted_model& f) { return f.degrees_of_freedom_table().numbers("degrees_of_freedom").back(); }

// the coefficients of the mean, a kink where the state says so, and standard errors exactly for the others
void check_states(const lm::fitted_model& f) {
  const lm::result_table& t = f.coefficient_table();
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    CAPTURE(t.text("label")[i]);
    const bool zero = t.numbers("estimate")[i] == 0.0;
    CHECK((t.text("state")[i] == "at_kink") == zero);
    CHECK(std::isnan(t.numbers("standard_error")[i]) == zero);
  }
}

}  // namespace

TEST_CASE("inference: the count of a group penalty against the divergence of the fitted means") {
  const references r = read_references();
  for (const reference_fit& f : r.fits) {
    CAPTURE(f.law);
    CAPTURE(f.tau);
    const lm::fitted_model g = fit_reference(r, f, norm_penalty(f.tau), three_groups);
    REQUIRE(g.certificate().state == lm::certificate_state::converged);
    CHECK(g.certificate().reason == "The penalized likelihood has a maximum at the estimate.");
    CHECK(g.certificate().coefficient_curvature.positive_definite);
    CHECK(std::ssize(g.certificate().coefficients_at_kink) == std::ranges::count(f.b, 0.0));
    check_states(g);
    check_close(f.law + ", degrees of freedom", total_degrees(g), f.degrees, bound_fit);
    const numbers& b = g.coefficient_table().numbers("estimate");
    REQUIRE(b.size() == f.b.size());
    for (std::size_t j = 0; j < b.size(); ++j) {
      check_close(f.law + ", coefficient", b[j], f.b[j], bound_fit);
      CHECK((b[j] == 0.0) == (f.b[j] == 0.0));
    }
    check_close(f.law + ", conditional BIC", g.information_criterion_table().numbers("value")[2],
                f.degrees * std::log(14.0) - 2.0 * g.conditional_log_likelihood(), bound_fit);
  }
}

TEST_CASE("inference: groups of one coefficient count as a lasso") {
  const references r = read_references();
  for (const reference_fit& f : r.fits) {
    CAPTURE(f.law);
    CAPTURE(f.tau);
    const lm::fitted_model g = fit_reference(r, f, norm_penalty(f.tau), single_columns);
    const lm::fitted_model l = fit_reference(r, f, lm::lasso_law({.lambda = lm::hold_value(f.tau)}), {});
    check_close("degrees of freedom", total_degrees(g), total_degrees(l), bound_count);
    CHECK(g.coefficient_table().text("state") == l.coefficient_table().text("state"));
    for (const char* column : {"estimate", "standard_error"})
      for (std::size_t j = 0; j < 7; ++j) {
        const double a = g.coefficient_table().numbers(column)[j], b = l.coefficient_table().numbers(column)[j];
        if (std::isnan(a) || std::isnan(b)) CHECK(std::isnan(a) == std::isnan(b));
        else check_close(column, a, b, std::string(column) == "estimate" ? bound_fit : bound_error);
      }
  }
}

TEST_CASE("inference: an orthonormal group counts 1 + (d - 1)(1 - tau / |z|)") {
  numbers x = {1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, 1};  // by rows
  for (double& v : x) v /= 2.0;
  const numbers y = {3.0, 0.5, -1.0, 2.0};
  const double norm = std::sqrt(14.25);  // of X'y, as of y
  for (const double share : {0.1, 0.5, 0.9, 1.0 - 1e-4, 1.0 + 1e-4}) {
    CAPTURE(share);
    const lm::fitted_model f = fit_groups(y, x, unit_gaussian(), norm_penalty(share * norm), {1, 1, 1, 1}, false);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_states(f);
    check_close("degrees of freedom", total_degrees(f), share < 1.0 ? 1.0 + 3.0 * (1.0 - share) : 0.0, bound_count);
  }
}

TEST_CASE("inference: a group penalty with sigma estimated") {
  const references r = read_references();
  const lm::fitted_model f =
      fit_groups(r.y.at("gaussian"), r.x, lm::named_distrib("gaussian1"), norm_penalty(3.0), three_groups);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  check_states(f);
  // between one for each group left, with the constant and sigma, and one for each coefficient left
  const lm::result_table t = f.degrees_of_freedom_table();
  const auto kinks = static_cast<double>(f.certificate().coefficients_at_kink.size());
  CHECK(total_degrees(f) > 3.0);
  CHECK(total_degrees(f) < t.numbers("coefficients").back() - kinks);
  // the covariance has the standard errors on its diagonal
  const lm::named_covariance c = f.covariance(lm::covariance_kind::conditional, {f.coefficient_table().text("term")[1]});
  const std::size_t n = c.names.row_count();
  REQUIRE(n == 6);
  for (std::size_t j = 0; j < n; ++j) {
    const double e = f.coefficient_table().numbers("standard_error")[j + 1];
    if (!std::isnan(e)) check_close("variance", c.values[j * n + j], e * e, 1e-12);
    else CHECK(std::isnan(c.values[j * n + j]));
  }
}

TEST_CASE("inference: the shapes of a penalty on a norm") {
  const references r = read_references();
  const std::vector<int> pairs = {1, 1, 1, 2, 2, 2};
  const auto power = [&](double shape) {
    lm::distrib_description law = lm::named_distrib("mvpowerexp").hold("sd", 0.4).hold("beta", shape);
    law.structure = lm::scaled_identity_structure();
    return law;
  };
  const auto fit_of = [&](const lm::distrib_description& penalty) {
    return fit_groups(r.y.at("gaussian"), r.x, unit_gaussian(), penalty, pairs);
  };
  // at 1 the Gaussian
  const lm::fitted_model one = fit_of(power(1.0)),
                         gaussian = fit_of(lm::mvgaussian_distrib(lm::scaled_identity_structure()).hold("sd", 0.4));
  REQUIRE(one.certificate().state == lm::certificate_state::converged);
  check_states(one);
  check_close("degrees of freedom at 1", total_degrees(one), total_degrees(gaussian), bound_count);
  for (std::size_t j = 0; j < 7; ++j)
    check_close("standard error at 1", one.coefficient_table().numbers("standard_error")[j],
                gaussian.coefficient_table().numbers("standard_error")[j], bound_count);
  // at 1/2 the group lasso
  const lm::fitted_model half = fit_of(power(0.5)), lasso = fit_of(lm::group_lasso_law({.sigma = lm::hold_value(0.4)}));
  CHECK(half.certificate().state == lm::certificate_state::converged);
  check_close("degrees of freedom at 1/2", total_degrees(half), total_degrees(lasso), bound_count);
  // below 1/2 the slope at zero is infinite: nothing after the fit
  const lm::fitted_model below = fit_of(power(0.4));
  CHECK(std::isnan(total_degrees(below)));
  for (const double e : below.coefficient_table().numbers("standard_error")) CHECK(std::isnan(e));
  if (below.certificate().state == lm::certificate_state::converged)
    CHECK(below.certificate().reason.find("there are no standard errors") != std::string::npos);
}
