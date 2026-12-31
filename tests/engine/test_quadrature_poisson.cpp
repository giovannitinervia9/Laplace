// Engine adaptive Gauss-Hermite quadrature tests for Poisson models against mpmath reference values,
// Laplace equivalence at one point, convergence to the integral, and unit weights.
#include "quadrature_common.hpp"

namespace {

using namespace quadrature_test;

using poisson_list = le::distrib_list<ld::poisson_distrib>;

}  // namespace

TEST_CASE("engine quadrature: poisson_gaussian_1") {
  run_case<poisson_list>("poisson_gaussian_1", poisson_spec(1, counts_data(), default_x()), {margin_law::gaussian},
                         coupling_kind::separate, 1, {-0.35, 0.20, -0.40});
}

TEST_CASE("engine quadrature: poisson_gaussian_7") {
  run_case<poisson_list>("poisson_gaussian_7", poisson_spec(1, counts_data(), default_x()), {margin_law::gaussian},
                         coupling_kind::separate, 7, {-0.35, 0.20, -0.40});
}

TEST_CASE("engine quadrature: poisson_two_gaussian_coupling_5") {
  run_case<poisson_list>("poisson_two_gaussian_coupling_5", poisson_spec(2, counts_data(), default_x()),
                         {margin_law::student, margin_law::gaussian}, coupling_kind::gaussian, 5,
                         {-0.35, 1.60, -0.70, 0.50, 0.20, -0.40});
}

TEST_CASE("engine quadrature: poisson_two_separate_3") {
  run_case<poisson_list>("poisson_two_separate_3", poisson_spec(2, counts_data(), default_x()),
                         {margin_law::gaussian, margin_law::gaussian}, coupling_kind::separate, 3,
                         {-0.35, -0.70, 0.20, -0.40});
}

TEST_CASE("engine quadrature: one point is Laplace for normal effects") {
  const auto spec = poisson_spec(1, counts_data(), default_x());
  const auto model = le::build_row_model(spec, 1, 7);
  const std::vector<double> u = {-0.35, 0.20, -0.40};
  const std::vector<double> x0(static_cast<std::size_t>(model.n_coordinates()), 0.0);

  auto q_setup = build_penalty(spec, {margin_law::gaussian}, coupling_kind::separate, true);
  le::quadrature_criterion<poisson_list> q_crit(model, std::move(q_setup.penalties), std::move(q_setup.hyper),
                                                {0, 1}, {}, x0, tight());
  q_crit.integrate_by_points(std::move(q_setup.effects), 1);

  auto l_setup = build_penalty(spec, {margin_law::gaussian}, coupling_kind::separate, false);
  le::laplace_marginal_criterion<poisson_list> l_crit(model, std::move(l_setup.penalties), std::move(l_setup.hyper),
                                                      {0, 1}, {}, x0, tight());

  const int A = q_crit.n_outer();
  REQUIRE(A == l_crit.n_outer());
  lo::optimizer_vector gq("gq", A), gl("gl", A);
  lo::dense_curvature_matrix Hq("Hq", A, A), Hl("Hl", A, A);
  const double Vq = q_crit.value_gradient_curvature(vec(u), gq, Hq);
  const double Vl = l_crit.value_gradient_curvature(vec(u), gl, Hl);
  REQUIRE(std::isfinite(Vq));
  REQUIRE(std::isfinite(Vl));

  const double err_V = std::abs(Vq - Vl) / std::abs(Vl);
  double g_err = 0.0, g_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    g_err = std::max(g_err, std::abs(gq(a) - gl(a)));
    g_scale = std::max(g_scale, std::abs(gl(a)));
  }
  const double err_g = g_err / g_scale;

  double H_err = 0.0, H_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    for (int b = 0; b < A; ++b) {
      H_err = std::max(H_err, std::abs(Hq(a, b) - Hl(a, b)));
      H_scale = std::max(H_scale, std::abs(Hl(a, b)));
    }
  }
  const double err_H = H_err / H_scale;

  MESSAGE(std::string("one point vs Laplace: rel_V="), err_V, ", rel_g=", err_g, ", rel_H=", err_H);
  CHECK(err_V <= 1e-12);
  CHECK(err_g <= 1e-10);
  CHECK(err_H <= 1e-9);
}

TEST_CASE("engine quadrature: more points approach the integral") {
  const auto table = read_reference_csv();
  const auto& ref = table.at("poisson_gaussian_7");
  REQUIRE(ref.has_integral);

  const auto spec = poisson_spec(1, counts_data(), default_x());
  const auto model = le::build_row_model(spec, 1, 7);
  const std::vector<double> u = {-0.35, 0.20, -0.40};
  const std::vector<double> x0(static_cast<std::size_t>(model.n_coordinates()), 0.0);

  const int Ks[4] = {3, 7, 15, 31};
  double prev = 0.0;
  for (int idx = 0; idx < 4; ++idx) {
    auto setup = build_penalty(spec, {margin_law::gaussian}, coupling_kind::separate, true);
    le::quadrature_criterion<poisson_list> crit(model, std::move(setup.penalties), std::move(setup.hyper),
                                                {0, 1}, {}, x0, tight());
    crit.integrate_by_points(std::move(setup.effects), Ks[idx]);
    const double V = crit.value(vec(u));
    REQUIRE(std::isfinite(V));
    const double err = std::abs(V - ref.integral);
    MESSAGE(std::string("K="), Ks[idx], ": |V - integral|=", err);
    if (idx > 0) CHECK((err <= prev || err <= 1e-9));
    prev = err;
  }
  CHECK(prev <= 1e-9);
}

TEST_CASE("engine quadrature: unit weights are repeated rows") {
  const std::vector<double> weights = {2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0};
  const auto spec_w = poisson_spec(2, counts_data(), default_x(), weights);
  const std::vector<std::vector<double>> x_rep = {
      {-0.5, -0.5, 0.3, 1.0}, {-0.5, -0.5, 0.3, 1.0}, {-0.5, -0.5, 0.3, 1.0}};
  const std::vector<std::vector<double>> y_rep = {{2.0, 2.0, 0.0, 3.0}, {0.0, 0.0, 1.0, 1.0}, {4.0, 4.0, 2.0, 7.0}};
  const auto spec_r = poisson_spec(2, y_rep, x_rep);

  const auto model_w = le::build_row_model(spec_w, 1, 7);
  const auto model_r = le::build_row_model(spec_r, 1, 7);
  const std::vector<double> u = {-0.35, 1.60, -0.70, 0.50, 0.20, -0.40};
  const std::vector<double> x0_w(static_cast<std::size_t>(model_w.n_coordinates()), 0.0);
  const std::vector<double> x0_r(static_cast<std::size_t>(model_r.n_coordinates()), 0.0);

  auto setup_w = build_penalty(spec_w, {margin_law::student, margin_law::gaussian}, coupling_kind::gaussian, true);
  le::quadrature_criterion<poisson_list> crit_w(model_w, std::move(setup_w.penalties), std::move(setup_w.hyper),
                                                {0, 1}, {}, x0_w, tight());
  crit_w.integrate_by_points(std::move(setup_w.effects), 5);

  auto setup_r = build_penalty(spec_r, {margin_law::student, margin_law::gaussian}, coupling_kind::gaussian, true);
  le::quadrature_criterion<poisson_list> crit_r(model_r, std::move(setup_r.penalties), std::move(setup_r.hyper),
                                                {0, 1}, {}, x0_r, tight());
  crit_r.integrate_by_points(std::move(setup_r.effects), 5);

  const int A = crit_w.n_outer();
  REQUIRE(A == crit_r.n_outer());
  lo::optimizer_vector gw("gw", A), gr("gr", A);
  lo::dense_curvature_matrix Hw("Hw", A, A), Hr("Hr", A, A);
  const double Vw = crit_w.value_gradient_curvature(vec(u), gw, Hw);
  const double Vr = crit_r.value_gradient_curvature(vec(u), gr, Hr);
  REQUIRE(std::isfinite(Vw));
  REQUIRE(std::isfinite(Vr));

  const double err_V = std::abs(Vw - Vr) / std::abs(Vr);
  double g_err = 0.0, g_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    g_err = std::max(g_err, std::abs(gw(a) - gr(a)));
    g_scale = std::max(g_scale, std::abs(gr(a)));
  }
  const double err_g = g_err / g_scale;

  double H_err = 0.0, H_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    for (int b = 0; b < A; ++b) {
      H_err = std::max(H_err, std::abs(Hw(a, b) - Hr(a, b)));
      H_scale = std::max(H_scale, std::abs(Hr(a, b)));
    }
  }
  const double err_H = H_err / H_scale;

  MESSAGE(std::string("weights vs repeated rows: rel_V="), err_V, ", rel_g=", err_g, ", rel_H=", err_H);
  CHECK(err_V <= 1e-12);
  CHECK(err_g <= 1e-10);
  CHECK(err_H <= 1e-10);
}

TEST_CASE("engine quadrature: without points the criterion is Laplace's") {
  const auto spec = poisson_spec(1, counts_data(), default_x());
  const auto model = le::build_row_model(spec, 1, 7);
  const auto setup = build_penalty(spec, {margin_law::student}, coupling_kind::separate, false);
  const std::vector<double> x0(static_cast<std::size_t>(model.n_coordinates()), 0.0);
  le::laplace_marginal_criterion<poisson_list> plain(model, setup.penalties, setup.hyper, {0, 1}, {}, x0, tight());
  le::quadrature_criterion<poisson_list> crit(model, setup.penalties, setup.hyper, {0, 1}, {}, x0, tight());
  const int A = plain.n_outer();
  const auto u = vec({-0.35, 1.6, 0.2, -0.4});
  lo::optimizer_vector g1("g", A), g2("g", A);
  lo::dense_curvature_matrix H1("H", A, A), H2("H", A, A);
  CHECK(crit.points() == 0);
  CHECK(plain.value_gradient_curvature(u, g1, H1) == crit.value_gradient_curvature(u, g2, H2));
  for (int a = 0; a < A; ++a) {
    CHECK(g1(a) == g2(a));
    for (int b = 0; b < A; ++b) CHECK(H1(a, b) == H2(a, b));
  }
  CHECK(crit.has_point());
  CHECK(crit.last_outer_hessian().hessian == plain.last_outer_hessian().hessian);
  CHECK_THROWS_AS(crit.integrate_by_points(setup.effects, 202), std::invalid_argument);
  CHECK(crit.points() == 0);
}

// A search that ends with a trial that it refuses reads its best point again so: the mode of that point, then the value there.
TEST_CASE("engine quadrature: after another point, the value at a mode already found") {
  const auto spec = poisson_spec(1, counts_data(), default_x());
  const auto model = le::build_row_model(spec, 1, 7);
  const auto setup = build_penalty(spec, {margin_law::student}, coupling_kind::separate, true);
  const std::vector<double> x0(static_cast<std::size_t>(model.n_coordinates()), 0.0);
  le::quadrature_criterion<poisson_list> crit(model, setup.penalties, setup.hyper, {0, 1}, {}, x0, tight());
  crit.integrate_by_points(setup.effects, 9);
  const std::vector<double> best{-0.35, 1.6, 0.2, -0.4}, trial{0.1, 1.2, 0.5, -0.1};
  const double v = crit.value(vec(best));
  const std::vector<double> mode = crit.inner_point();
  REQUIRE(std::isfinite(crit.value(vec(trial))));
  CHECK(crit.last_outer_point() == trial);
  (void)crit.value_at_mode(vec(best), mode);
  CHECK(crit.value(vec(best)) == doctest::Approx(v).epsilon(1e-14));
  CHECK(crit.last_outer_point() == best);
  CHECK(crit.has_point());
  for (std::size_t i = 0; i < mode.size(); ++i) CHECK(std::abs(crit.inner_point()[i] - mode[i]) <= 1e-12);
}
