// Engine adaptive Gauss-Hermite quadrature tests for Bernoulli cloglog and Gaussian location-scale models,
// constructor refusals, and point-pass caching.
#include "quadrature_common.hpp"

#include <stdexcept>

namespace {

using namespace quadrature_test;

using general_list = le::distrib_list<ld::bernoulli_distrib, ld::gaussian1_distrib>;

}  // namespace

TEST_CASE("engine quadrature: cloglog_student_9") {
  run_case<general_list>("cloglog_student_9", cloglog_spec(binary_data(), default_x()), {margin_law::student},
                         coupling_kind::separate, 9, {0.20, 1.30, -0.30, 0.45});
}

TEST_CASE("engine quadrature: cloglog_student_9_expected") {
  run_case<general_list>("cloglog_student_9_expected", cloglog_spec(binary_data(), default_x()), {margin_law::student},
                         coupling_kind::separate, 9, {0.20, 1.30, -0.30, 0.45},
                         le::marginal_determinant_information::expected);
}

TEST_CASE("engine quadrature: scale_two_student_coupling_3_expected") {
  run_case<general_list>("scale_two_student_coupling_3_expected", location_scale_spec(real_data()),
                         {margin_law::gaussian, margin_law::student}, coupling_kind::student, 3,
                         {-0.20, -0.60, 1.70, -0.30, 1.40, 0.25, 0.10},
                         le::marginal_determinant_information::expected);
}

TEST_CASE("engine quadrature: scale_two_gaussian_coupling_4") {
  run_case<general_list>("scale_two_gaussian_coupling_4", location_scale_spec(real_data()),
                         {margin_law::gaussian, margin_law::gaussian}, coupling_kind::gaussian, 4,
                         {-0.90, -1.20, 0.35, 0.25, 0.10});
}

// Rows of negative information at the mode of two groups, and a map from the normal score to the effect that is not linear.
// The gradient changes by 961 for each unit of the mode of the first group, 0.68: ten roundings of it are 4.4e-13 of the gradient.
TEST_CASE("engine quadrature: cauchit_student_9") {
  run_case<general_list>("cauchit_student_9", one_predictor_spec(0, cauchit_link(), 1, same_data(), default_x()),
                         {margin_law::student}, coupling_kind::separate, 9, {-0.50, 1.30, -3.00, 0.45},
                         le::marginal_determinant_information::observed, 5e-12);
}

TEST_CASE("engine quadrature: scale_two_student_coupling_3") {
  run_case<general_list>("scale_two_student_coupling_3", location_scale_spec(away_data()),
                         {margin_law::gaussian, margin_law::student}, coupling_kind::student, 3,
                         {-1.50, -0.60, 1.70, -0.30, 1.40, 0.25, 0.10});
}

TEST_CASE("engine quadrature: refusals") {
  const auto spec1 = cloglog_spec(binary_data(), default_x());
  const auto model1 = le::build_row_model(spec1, 1, 7);
  const auto setup1 = build_penalty(spec1, {margin_law::student}, coupling_kind::separate, true);
  const std::vector<double> x0_1(static_cast<std::size_t>(model1.n_coordinates()), 0.0);

  const auto make1 = [&](int pts, le::quadrature_effects eff, std::vector<int> outer) {
    le::quadrature_criterion<general_list> crit(model1, setup1.penalties, setup1.hyper,
                                                std::move(outer), {}, x0_1, tight());
    crit.integrate_by_points(std::move(eff), pts);
    (void)crit;
  };

  CHECK_THROWS_AS(make1(0, setup1.effects, {0, 1}), std::invalid_argument);
  CHECK_THROWS_AS(make1(202, setup1.effects, {0, 1}), std::invalid_argument);

  auto bad_corr = setup1.effects;
  bad_corr.correlation = 0;
  CHECK_THROWS_AS(make1(5, bad_corr, {0, 1}), std::invalid_argument);

  CHECK_THROWS_AS(make1(5, setup1.effects, {0}), std::invalid_argument);

  const auto spec2 = location_scale_spec(real_data());
  const auto model2 = le::build_row_model(spec2, 2, 7);
  const auto setup2 = build_penalty(spec2, {margin_law::gaussian, margin_law::gaussian}, coupling_kind::gaussian, true);
  const std::vector<double> x0_2(static_cast<std::size_t>(model2.n_coordinates()), 0.0);

  auto one_law = setup2.effects;
  one_law.law.pop_back();
  CHECK_THROWS_AS(([&] {
                    le::quadrature_criterion<general_list> crit(model2, setup2.penalties, setup2.hyper,
                                                                {0, 1}, {}, x0_2, tight());
                    crit.integrate_by_points(one_law, 3);
                    (void)crit;
                  }()),
                  std::invalid_argument);
}

TEST_CASE("engine quadrature: the check with more points") {
  const auto spec = cloglog_spec(binary_data(), default_x());
  const auto model = le::build_row_model(spec, 1, 7);
  const std::vector<double> u = {0.20, 1.30, -0.30, 0.45};
  const std::vector<double> x0(static_cast<std::size_t>(model.n_coordinates()), 0.0);

  auto setup9 = build_penalty(spec, {margin_law::student}, coupling_kind::separate, true);
  le::quadrature_criterion<general_list> crit9(model, std::move(setup9.penalties), std::move(setup9.hyper),
                                               {0, 1}, {}, x0, tight());
  crit9.integrate_by_points(std::move(setup9.effects), 9);

  auto setup19 = build_penalty(spec, {margin_law::student}, coupling_kind::separate, true);
  le::quadrature_criterion<general_list> crit19(model, std::move(setup19.penalties), std::move(setup19.hyper),
                                                {0, 1}, {}, x0, tight());
  crit19.integrate_by_points(std::move(setup19.effects), 19);

  const double v9 = crit9.value(vec(u));
  const double v19 = crit19.value(vec(u));
  REQUIRE(std::isfinite(v9));
  REQUIRE(std::isfinite(v19));
  MESSAGE(std::string("cloglog_student: V(9)="), v9, ", V(19)=", v19, ", diff=", (v19 - v9));
  CHECK(crit9.quadrature_count().point_passes == 9);
  CHECK(crit19.quadrature_count().point_passes == 19);

  CHECK(crit9.value(vec(u)) == v9);
  CHECK(crit19.value(vec(u)) == v19);
  CHECK(crit9.quadrature_count().point_passes == 9);
  CHECK(crit19.quadrature_count().point_passes == 19);
}
