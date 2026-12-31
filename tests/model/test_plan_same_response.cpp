// check() and the lowering on one model: the forms of a response, the properties of its law and the laws of a vector.
#include "plan_same_common.hpp"

using namespace plan_same_test;
using namespace lm;

namespace {

distrib_description gauss() { return named_distrib("gaussian1"); }
distrib_description poisson() { return named_distrib("poisson"); }
term_sum line() { return intercept_term() + linear_term("x"); }

}  // namespace

TEST_CASE("plan and lowering: a Box-Cox response") {
  const auto box_cox = [](const distrib_description& law = gauss()) {
    model_description m = with_law(box_cox_response("y"), law);
    m.parameter("mu") = line();
    return m;
  };
  check_same("alone", box_cox());
  model_description m = box_cox();
  m.parameter("exponent") = line();
  check_same("an equation of the exponent", m);
  m.parameter("exponent").link(log_map()) = intercept_term();
  check_same("a link of the exponent", m);
  m = box_cox();
  m.parameter("exponent") = intercept_term().hold(0.5);
  check_same("the exponent held", m);
  m = box_cox(gauss().mixture(2));
  m.parameter("mu").per_component() = line();
  check_same("a mixture", m);

  const std::string scale = ": the law is that of the transform, whose scale moves with `exponent`";
  check_both_refuse("truncated", box_cox(gauss().truncated({.above = -9.0})), code::unsupported_combination,
                    "a Box-Cox response with a truncated law" + scale);
  check_both_refuse("atom", box_cox(gauss().adjusted_at(1.0)), code::unsupported_combination,
                    "a Box-Cox response with a point of mass" + scale);
}

TEST_CASE("plan and lowering: censored rows, windows, truncation and points of mass") {
  model_description m = with_law(right_censored_response("y", "event"), named_distrib("weibull"));
  check_same("censored", m);
  m = with_law(column_response("y").entry("entry").exit("exit"), named_distrib("weibull"));
  check_same("windows", m);
  check_same("truncated", with_law("count", poisson().truncated({.below = 20.0})));
  m = with_law("count", poisson().inflated_at(0.0));
  m.parameter("mass_at_0") = line();
  check_same("a point of mass", m);
  m.parameter("mass_at_0").link(log_map()) = intercept_term();
  check_both_refuse("the link of a point of mass", m, code::unsupported_combination,
                    "equation of `mass_at_0`: the link of the probability of a point of mass is `logit`, `probit`, `cauchit`, "
                    "`cloglog` or `loglog`, and not `log`. Leave the link out");
}

TEST_CASE("plan and lowering: the links of a point of mass") {
  for (const map_description& link : {logit_map(), probit_map(), cauchit_map(), cloglog_map(), loglog_map()}) {
    model_description m = with_law("count", poisson().inflated_at(0.0));
    m.parameter("mass_at_0").link(link) = line();
    check_same(link.name, m);
    m.parameter("mu") = line() + m.parameter("mass_at_0").value();
    check_same(link.name + " read by mu", m);
    m = with_law("count", poisson().inflated_at(0.0).mixture(2));
    m.parameter("mu").per_component() = line();
    m.parameter("mass_at_0").link(link) = line();
    check_same(link.name + " in a mixture", m);
  }
  model_description two = with_law("count", poisson().inflated_at(0.0).inflated_at(3.0));
  two.parameter("mass_at_0").link(probit_map()) = line();
  CHECK_THROWS_AS(check(two, same_table()), model_error);
}

TEST_CASE("plan and lowering: laws of a vector and copulas") {
  const auto copula = [](const auto& coupling) {
    return with_law({"y", "y2"}, copula_distrib({gauss(), named_distrib("gamma1")}, coupling));
  };
  const structure_description free = unstructured_correlation();
  check_same("Gaussian copula", copula(free));
  model_description m = copula(student_coupling(free));
  check_same("Student t copula", m);
  m.parameter("nu") = line();
  m.parameter("correlation") = line();
  check_same("equations of the coupling", m);
  check_same("a coupling of three", with_law({"y", "y2", "y3"}, copula_distrib({gauss(), named_distrib("gamma1"), named_distrib("weibull")},
                                                                                student_coupling(compound_symmetry_correlation()))));
  m = with_law({"y", "y2"}, mvgaussian_distrib());
  m.parameter("mu") = line();
  m.parameter("sd[y]") = line();
  check_same("Gaussian vector", m);
  m.parameter("y2.mu") = line() + m.parameter("sd[y]").value();
  check_same("a mean that reads a standard deviation", m);
  m.parameter("sd[y]").link(softplus_map(1.0)) = line();
  check_both_refuse("the link of a standard deviation", m, code::unsupported_combination,
                    "equation of `sd[y]`: the law takes it on the scale of `log`, and no other link. Leave the link out");

  data_table t = same_table();
  t.add_column("none", numbers{1, 0, 0, 0, 0, 0});
  t.add_column("trials", numbers{6, 5, 5, 5, 5, 5});
  m = with_law(column_response({"count", "none", "others"}).field("size", "trials"), multinomial_distrib());
  check_same("shares", m, t);
  m.parameter("mu[none]") = intercept_term() + m.parameter("mu[count]").value();
  check_both_refuse("a share that reads another", m, code::unsupported_combination,
                    "is a share, which depends on the equations of all the shares, and cannot be read in this version", t);
}
