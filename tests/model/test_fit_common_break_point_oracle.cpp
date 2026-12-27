// fit() with break-points at places common to all the rows, against tools/reference/model_common_break_points.py, which finds
// the places by enumeration and Newton's method on the likelihood with the places among the parameters.
#include "common_break_point_data.hpp"

#include <fstream>
#include <map>
#include <sstream>
#include <string>

using namespace common_break_point_test;

namespace {

using reference_values = std::map<std::string, numbers>;  // "case,quantity"

reference_values read_references() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/model_common_break_points.csv");
  REQUIRE(in.good());
  reference_values out;
  for (std::string line; std::getline(in, line);) {
    std::stringstream s(line);
    std::string name, what, one;
    std::getline(s, name, ','), std::getline(s, what, ',');
    numbers& v = out[name + "," + what];
    while (std::getline(s, one, ',')) v.push_back(std::strtod(one.c_str(), nullptr));
  }
  REQUIRE(out.at("data,z").size() == 40);
  return out;
}

lm::data_table table_of(const reference_values& r, const std::string& name) {
  lm::data_table t;
  t.add_column("y", r.at("data," + name)), t.add_column("z", r.at("data,z")), t.add_column("w", r.at("data,w"));
  return t;
}

// the coefficients in the order of the reference: the line, the changes, the places
std::vector<std::pair<std::string, std::string>> names_of(int count, bool varying) {
  std::vector<std::pair<std::string, std::string>> out = {{"mu", "intercept"}, {"mu", "z"}};
  for (int k = 1; k <= count; ++k) {
    out.push_back({"mu.change[" + std::to_string(k) + "]", "intercept"});
    if (varying) out.push_back({"mu.change[" + std::to_string(k) + "]", "w"});
  }
  for (int k = 1; k <= count; ++k) out.push_back({"mu.position[" + std::to_string(k) + "]", "intercept"});
  return out;
}

void check_slope(const std::string& name, const std::string& law, int count, bool varying) {
  CAPTURE(name);
  const reference_values r = read_references();
  lm::break_point_model_term term = breaks(lm::slope_change, count);
  if (varying) term.change(one() + lm::linear_term("w"));
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + term, law), table_of(r, name), likelihood_options());
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const auto names = names_of(count, varying);
  const numbers &estimate = r.at(name + ",estimate"), &error = r.at(name + ",expected");
  REQUIRE(names.size() == estimate.size());
  for (std::size_t j = 0; j < names.size(); ++j) {
    const auto& [equation, label] = names[j];
    check_close(name + ": " + equation + " " + label, coefficient(f, equation, label), estimate[j], 1e-6);
    check_close(name + ": error of " + equation + " " + label, coefficient(f, equation, label, "standard_error"), error[j], 1e-6);
  }
  check_close(name + ": minus the log-likelihood", -f.conditional_log_likelihood(), r.at(name + ",loss")[0], 1e-9);
  if (law == "gaussian1") check_close(name + ": sigma", constant(f, "sigma"), r.at(name + ",sigma")[0], 1e-7);
}

void check_jump(const std::string& name, const std::string& law) {
  CAPTURE(name);
  const reference_values r = read_references();
  const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change), law), table_of(r, name), likelihood_options());
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table& t = f.break_point_table();
  CHECK(t.numbers("between_lower")[0] == r.at(name + ",cell")[0]);
  CHECK(t.numbers("between_upper")[0] == r.at(name + ",cell")[1]);
  const numbers &estimate = r.at(name + ",estimate"), &error = r.at(name + ",expected");
  check_close(name + ": level", coefficient(f, "mu", "intercept"), estimate[0], 1e-8);
  check_close(name + ": change", coefficient(f, "mu.change[1]", "intercept"), estimate[1], 1e-8);
  check_close(name + ": error of the level", coefficient(f, "mu", "intercept", "standard_error"), error[0], 1e-7);
  check_close(name + ": error of the change", coefficient(f, "mu.change[1]", "intercept", "standard_error"), error[1], 1e-7);
  check_close(name + ": minus the log-likelihood", -f.conditional_log_likelihood(), r.at(name + ",loss")[0], 1e-9);
}

}  // namespace

TEST_CASE("fit, common break-points against mpmath: one and two changes of slope") {
  check_slope("slope", "gaussian1", 1, false);
  check_slope("two", "gaussian1", 2, false);
}

TEST_CASE("fit, common break-points against mpmath: a change of slope that depends on an explanatory variable") {
  check_slope("varying", "gaussian1", 1, true);
}

TEST_CASE("fit, common break-points against mpmath: a change of slope in the logarithm of a Poisson mean") {
  check_slope("poisson", "poisson", 1, false);
}

TEST_CASE("fit, common break-points against mpmath: jumps") {
  check_jump("jump", "gaussian1");
  check_jump("poisson_jump", "poisson");
}

TEST_CASE("fit, common break-points against mpmath: the marginal criterion with the place among the integrated numbers") {
  const reference_values r = read_references();
  const lm::fit_options o{.inner_tolerance = 1e-12, .outer_tolerance = 1e-10};
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), table_of(r, "slope"), o);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const double sigma = r.at("restricted,sigma")[0];
  check_close("marginal: criterion", f.criterion().value, r.at("restricted,criterion")[0], 1e-9);
  check_close("marginal: sigma", constant(f, "sigma"), sigma, 1e-6);
  check_close("marginal: error of sigma", constant(f, "sigma", "standard_error"), sigma * r.at("restricted,log_sigma_error")[0], 1e-6);
  const auto names = names_of(1, false);
  for (std::size_t j = 0; j < names.size(); ++j) {
    const auto& [equation, label] = names[j];
    check_close("marginal: " + equation + " " + label, coefficient(f, equation, label), r.at("slope,estimate")[j], 1e-6);
    check_close("marginal: error of " + equation + " " + label, coefficient(f, equation, label, "standard_error"),
                r.at("restricted,expected")[j], 1e-6);
  }
}
