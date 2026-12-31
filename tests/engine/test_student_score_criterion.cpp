// Engine Laplace marginal criterion tests for Student t coupled normal-score random effects:
//   - gradient and Hessian against Richardson central differences on both latent_inverse_routes;
//   - a first step beyond the finite range of the Student scores (finite value and gradient);
//   - a mode beyond that range (an infinite criterion, counted, and finite again nearer the data);
//   - against an independent mpmath Laplace integral and numerical quadrature reference.
#include "normal_score_common.hpp"
#include "../../src/model/block_laws/effect_density_penalty.hpp"

#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/penalty/student_score_coupling.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace normal_score_criterion_test;

using student_e = ld::mvstudent_t1_distrib<lpd::ar1_pdmat>;
using coupling = lpen::student_score_coupling<student_e>;
using coded_student =
    lpen::coded_normal_score_penalty<coupling, ld::student_t1_distrib, ld::gamma1_distrib, ld::gaussian1_distrib>;
template <class P>
using score_density = laplace::model::detail_block::effect_density_penalty<P>;

constexpr double bound_g = 1e-10;    // 9.2e-12 on gcc
constexpr double bound_H = 2e-9;     // 1.9e-10 on gcc
constexpr double bound_far = 1e-10;  // 6.8e-13 on gcc
constexpr double bound_V = 1e-13;  // 1.8e-16 on gcc
constexpr double bound_integral = 0.18;  // 0.173: the error of the Laplace approximation itself

// The criterion reads the model by reference, so the two stay together.
struct model_and_criterion {
  decltype(le::build_row_model(poisson_model_spec(std::vector<double>()), 1, 7)) model;
  le::laplace_marginal_criterion<poisson_list> crit;

  template <class Pen>
  model_and_criterion(const std::vector<double>& y, const Pen& pen, std::vector<int> theta_source,
                      std::vector<double> theta_value, std::vector<le::penalty_hyperparameter> hyperparameters)
      : model(le::build_row_model(poisson_model_spec(y), 1, 7)),
        crit(model,
             {le::make_penalty_term(pen, group_replicates(poisson_model_spec(y)), std::move(theta_source),
                                    std::move(theta_value))},
             std::move(hyperparameters), {0}, {}, tight()) {}
};

std::vector<double> richardson_grad(le::laplace_marginal_criterion<poisson_list>& crit, const std::vector<double>& u,
                                    double h) {
  const int A = static_cast<int>(u.size());
  std::vector<double> g_fd(static_cast<std::size_t>(A), 0.0);
  for (int a = 0; a < A; ++a) {
    auto diff = [&](double step) {
      std::vector<double> up = u, dn = u;
      up[static_cast<std::size_t>(a)] += step;
      dn[static_cast<std::size_t>(a)] -= step;
      const double vp = crit.value(vec(up));
      const double vm = crit.value(vec(dn));
      REQUIRE(std::isfinite(vp));
      REQUIRE(std::isfinite(vm));
      return (vp - vm) / (2.0 * step);
    };
    g_fd[static_cast<std::size_t>(a)] = (4.0 * diff(0.5 * h) - diff(h)) / 3.0;
  }
  return g_fd;
}

std::map<std::string, std::vector<double>> read_student_reference_csv() {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/engine_student_score.csv";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), (std::string("could not open ") + path));
  std::map<std::string, std::vector<double>> table;
  std::string line;
  REQUIRE(static_cast<bool>(std::getline(in, line)));  // header
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string field, item;
    REQUIRE(static_cast<bool>(std::getline(ss, field, ',')));
    std::vector<double> vals;
    while (std::getline(ss, item, ',')) vals.push_back(std::strtod(item.c_str(), nullptr));
    table[field] = std::move(vals);
  }
  return table;
}

}  // namespace

TEST_CASE("engine student score criterion: gradient and Hessian against differences") {
  const auto y = read_reference_csv().at("gamma_student,centre,y");
  const auto pen = score_density<coded_student>(coded_student(coupling(student_e(lpd::ar1_pdmat(2))), {2, 1}));
  const std::vector<int> theta_source = {-1, 0, 1, 2, 3, 4};
  const std::vector<double> theta_value(6, 0.0);
  const std::vector<le::penalty_hyperparameter> hyper = {
      {log_link()}, {log_link()}, {log_link()}, {identity_link()}, {log_link()}};
  const std::vector<double> u = {std::log(0.3), std::log(1.0), std::log(0.4), 0.3, std::log(4.0), 3.0};
  constexpr double h = 1e-3;

  const le::latent_inverse_route routes[2] = {le::latent_inverse_route::dense, le::latent_inverse_route::selected};
  for (const auto route : routes) {
    model_and_criterion fitted(y, pen, theta_source, theta_value, hyper);
    auto& crit = fitted.crit;
    crit.set_latent_inverse_route(route);
    const int A = crit.n_outer();
    REQUIRE(A == static_cast<int>(u.size()));

    lo::optimizer_vector g("g", A);
    lo::dense_curvature_matrix H("H", A, A);
    const double V = crit.value_gradient_curvature(vec(u), g, H);
    REQUIRE(std::isfinite(V));

    const auto g_fd = richardson_grad(crit, u, h);
    double g_err = 0.0, g_scale = 0.0;
    for (int a = 0; a < A; ++a) {
      g_err = std::max(g_err, std::abs(g(a) - g_fd[static_cast<std::size_t>(a)]));
      g_scale = std::max(g_scale, std::abs(g(a)));
    }
    const double rel_g = g_err / (g_scale > 0.0 ? g_scale : 1.0);

    double H_err = 0.0, H_scale = 0.0;
    lo::optimizer_vector gp("gp", A), gm("gm", A), gp2("gp2", A), gm2("gm2", A);
    for (int a = 0; a < A; ++a) {
      std::vector<double> up = u, dn = u, up2 = u, dn2 = u;
      up[static_cast<std::size_t>(a)] += h;
      dn[static_cast<std::size_t>(a)] -= h;
      up2[static_cast<std::size_t>(a)] += 0.5 * h;
      dn2[static_cast<std::size_t>(a)] -= 0.5 * h;
      REQUIRE(std::isfinite(crit.value_gradient(vec(up), gp)));
      REQUIRE(std::isfinite(crit.value_gradient(vec(dn), gm)));
      REQUIRE(std::isfinite(crit.value_gradient(vec(up2), gp2)));
      REQUIRE(std::isfinite(crit.value_gradient(vec(dn2), gm2)));
      for (int b = 0; b < A; ++b) {
        const double d_full = (gp(b) - gm(b)) / (2.0 * h);
        const double d_half = (gp2(b) - gm2(b)) / h;
        const double h_fd = (4.0 * d_half - d_full) / 3.0;
        H_err = std::max(H_err, std::abs(H(b, a) - h_fd));
        H_scale = std::max(H_scale, std::abs(H(b, a)));
      }
    }
    const double rel_H = H_err / (H_scale > 0.0 ? H_scale : 1.0);

    const std::string rname = route == le::latent_inverse_route::dense ? "dense" : "selected";
    MESSAGE((std::string("student score criterion (") + rname + std::string("): rel_g=")), rel_g, ", rel_H=", rel_H);
    CHECK(rel_g <= bound_g);
    CHECK(rel_H <= bound_H);
  }
}

TEST_CASE("engine student score criterion: a first step beyond the range of the scores") {
  const std::vector<double> y(24, 100.0);
  const auto pen = score_density<coded_student>(coded_student(coupling(student_e(lpd::ar1_pdmat(2))), {2, 2}));
  const std::vector<int> theta_source = {-1, -1, -1, -1, -1, 0};
  const std::vector<double> theta_value = {0.0, 0.4, 0.0, 0.4, 0.3, 0.0};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  // At nu = 1 the range of the scores ends at 12.8, and the first step from b = 0 goes beyond it.
  const std::vector<double> u = {0.0, 0.0};

  model_and_criterion fitted(y, pen, theta_source, theta_value, hyper);
  auto& crit = fitted.crit;
  const int A = crit.n_outer();
  REQUIRE(A == 2);

  lo::optimizer_vector g("g", A);
  const double V = crit.value_gradient(vec(u), g);
  REQUIRE(std::isfinite(V));
  for (int a = 0; a < A; ++a) REQUIRE(std::isfinite(g(a)));

  const auto g_fd = richardson_grad(crit, u, 1e-3);
  double g_err = 0.0, g_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    g_err = std::max(g_err, std::abs(g(a) - g_fd[static_cast<std::size_t>(a)]));
    g_scale = std::max(g_scale, std::abs(g(a)));
  }
  const double rel_g = g_err / (g_scale > 0.0 ? g_scale : 1.0);
  MESSAGE(std::string("student score criterion beyond range: V="), V, ", rel_g=", rel_g);
  CHECK(rel_g <= bound_far);
}

TEST_CASE("engine student score criterion: a mode beyond the range of the scores is refused") {
  const std::vector<double> y(24, 100.0);
  const auto pen = score_density<coded_student>(coded_student(coupling(student_e(lpd::ar1_pdmat(2))), {2, 2}));
  const std::vector<int> theta_source = {-1, -1, -1, -1, -1, 0};
  const std::vector<double> theta_value = {0.0, 0.4, 0.0, 0.4, 0.3, 0.0};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  // With the constant at 0 the mode is near b = log(100) = 4.6, a score of 11.5; at nu = 0.3 the range ends at 6.9.
  model_and_criterion fitted(y, pen, theta_source, theta_value, hyper);
  auto& crit = fitted.crit;
  CHECK(crit.value(vec({std::log(0.3), 0.0})) == std::numeric_limits<double>::infinity());
  CHECK(crit.counts().inner_failures == 1);

  // The criterion goes on after the refusal: the value at a point nearer the data is that of a new criterion.
  model_and_criterion fresh(y, pen, theta_source, theta_value, hyper);
  const double V = crit.value(vec({std::log(0.3), 3.0}));
  const double V_fresh = fresh.crit.value(vec({std::log(0.3), 3.0}));
  REQUIRE(std::isfinite(V_fresh));
  MESSAGE(std::string("student score criterion after a refusal: "), std::abs(V - V_fresh) / std::abs(V_fresh));
  CHECK(std::abs(V - V_fresh) <= 1e-13 * std::abs(V_fresh));
}

TEST_CASE("engine student score criterion: against an independent integral") {
  const auto table = read_student_reference_csv();
  const auto& y = table.at("y");
  const double V_ref = table.at("V").at(0);
  const double Vexact = table.at("Vexact").at(0);
  REQUIRE(y.size() == 24);

  const auto pen = score_density<coded_student>(coded_student(coupling(student_e(lpd::ar1_pdmat(2))), {2, 2}));
  const std::vector<int> theta_source = {-1, -1, -1, -1, -1, -1};
  const std::vector<double> theta_value = {0.0, 0.5, 0.0, 0.4, std::atanh(0.6), 5.0};
  const std::vector<le::penalty_hyperparameter> hyper = {};
  const std::vector<double> u = {0.7};

  model_and_criterion fitted(y, pen, theta_source, theta_value, hyper);
  auto& crit = fitted.crit;
  REQUIRE(crit.n_outer() == 1);
  const double V = crit.value(vec(u));
  REQUIRE(std::isfinite(V));

  const double rel_V = std::abs(V - V_ref) / std::abs(V_ref);
  const double diff_int = std::abs(V - Vexact);
  MESSAGE(std::string("student score criterion independent integral: rel_V="), rel_V, ", |V - Vexact|=", diff_int);
  CHECK(rel_V <= bound_V);
  CHECK(diff_int <= bound_integral);
}
