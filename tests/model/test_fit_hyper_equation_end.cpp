// Fits of a hyperparameter equation when the standard deviation of a group of levels goes to zero.
#include "hyper_equation_fit_common.hpp"

using namespace hyper_equation_test;

namespace {

// A vector of the length of `f.data().u`, starting with `head` and padded with zeros.
numbers padded(const lm::fitted_model& f, std::initializer_list<double> head) {
  const std::size_t m = f.data().u.size();
  REQUIRE(head.size() <= m);
  numbers v(m, 0.0);
  std::copy(head.begin(), head.end(), v.begin());
  return v;
}

double linear_u(const lm::fitted_model& f, const numbers& v) {
  const numbers& u = f.data().u;
  REQUIRE(v.size() == u.size());
  double sum = 0.0;
  for (std::size_t i = 0; i < u.size(); ++i) sum += v[i] * u[i];
  return sum;
}

void check_infinite_row(const lm::fitted_model& f, const std::string& label) {
  const lm::result_table& h = f.hyper_table();
  const std::size_t r = row_of_label(f, label);
  CHECK(h.text("state")[r] == "infinite");
  CHECK(std::isnan(h.numbers("free_standard_error")[r]));
}

void check_estimated_row(const lm::fitted_model& f, const std::string& label) {
  const lm::result_table& h = f.hyper_table();
  const std::size_t r = row_of_label(f, label);
  CHECK(h.text("state")[r] == "estimated");
  CHECK(std::isfinite(h.numbers("free_standard_error")[r]));
}

void check_all_errors_finite(const lm::fitted_model& f) {
  const lm::result_table& h = f.hyper_table();
  for (std::size_t i = 0; i < h.row_count(); ++i) CHECK(std::isfinite(h.numbers("free_standard_error")[i]));
}

numbers unit_grid(int count) {
  numbers z(static_cast<std::size_t>(count));
  for (int k = 0; k < count; ++k) z[static_cast<std::size_t>(k)] = static_cast<double>(k) / static_cast<double>(count - 1);
  return z;
}

}  // namespace

TEST_CASE("equation of a hyperparameter: a group whose effects are all zero, a coefficient for each group") {
  const grouped_subjects d(11, {0.0, 0.8}, 40, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B")), d.table);
  CAPTURE(f.certificate().reason);
  print_fit("one group zero (in_A + in_B)", f);

  CHECK(f.certificate().state == lm::certificate_state::boundary);
  REQUIRE(f.certificate().boundary.size() == 1);
  CHECK(f.certificate().boundary[0].direction == -1);
  CHECK(f.certificate().boundary[0].value < 0.02);
  CHECK(f.certificate().boundary[0].name.starts_with("sd"));

  check_infinite_row(f, "in_A");
  check_estimated_row(f, "in_B");
  const std::size_t rb = row_of_label(f, "in_B");
  CHECK(std::fabs(f.hyper_table().numbers("free_estimate")[rb] - std::log(0.8)) <= 0.4);
}

TEST_CASE("equation of a hyperparameter: the same with a constant and a difference") {
  const grouped_subjects d(11, {0.0, 0.8}, 40, 6, 0.5);
  const lm::fitted_model a = lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B")), d.table);
  const lm::fitted_model b = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table);
  CAPTURE(b.certificate().reason);
  print_fit("one group zero (1 + in_B)", b);

  CHECK(b.certificate().state == lm::certificate_state::boundary);
  REQUIRE(b.certificate().boundary.size() == 1);
  check_infinite_row(b, "intercept");
  check_infinite_row(b, "in_B");

  REQUIRE(a.data().u.size() >= 2);
  REQUIRE(b.data().u.size() >= 2);
  check_close("log sd of B", b.data().u[0] + b.data().u[1], a.data().u[1], 1e-3);
  const double var_b = variance_of(b, padded(b, {1.0, 1.0}));
  CHECK(var_b >= 0.0);
  const double se_a = a.hyper_table().numbers("free_standard_error")[row_of_label(a, "in_B")];
  check_close("se of log sd of B", std::sqrt(var_b), se_a, 1e-3);
  check_close("criterion value", b.criterion().value, a.criterion().value, 1e-5);
  check_close("se of mu x", coefficient(b, "mu", "x", "standard_error"), coefficient(a, "mu", "x", "standard_error"), 1e-3);
  check_close("se of mu intercept", coefficient(b, "mu", "intercept", "standard_error"),
              coefficient(a, "mu", "intercept", "standard_error"), 1e-3);
}

TEST_CASE("equation of a hyperparameter: three groups, none at zero") {
  const grouped_subjects d(12, {0.3, 0.8, 1.5}, 40, 6, 0.5);
  const lm::fitted_model f0 =
      lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B") + lm::linear_term("in_C")), d.table);
  const lm::fitted_model f1 =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B") + lm::linear_term("in_C")), d.table);
  const lm::fitted_model f2 =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_A") + lm::linear_term("in_B")), d.table);

  print_fit("three groups, none zero (in_A + in_B + in_C)", f0);
  print_fit("three groups, none zero (1 + in_B + in_C)", f1);
  print_fit("three groups, none zero (1 + in_A + in_B)", f2);

  for (const lm::fitted_model* fp : {&f0, &f1, &f2}) {
    const lm::fitted_model& f = *fp;
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    CHECK(f.certificate().boundary.empty());
    const lm::result_table& h = f.hyper_table();
    for (std::size_t i = 0; i < h.row_count(); ++i) {
      CHECK(h.text("state")[i] != "infinite");
      CHECK(std::isfinite(h.numbers("free_standard_error")[i]));
    }
  }
  check_close("criterion (1 + in_B + in_C vs indicators)", f1.criterion().value, f0.criterion().value, 1e-7);
  check_close("criterion (1 + in_A + in_B vs indicators)", f2.criterion().value, f0.criterion().value, 1e-7);
}

TEST_CASE("equation of a hyperparameter: three groups, one at zero, whatever the reference is") {
  const grouped_subjects d(13, {0.0, 0.8, 1.5}, 40, 6, 0.5);
  const lm::fitted_model f0 =
      lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B") + lm::linear_term("in_C")), d.table);
  const lm::fitted_model f1 =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B") + lm::linear_term("in_C")), d.table);
  const lm::fitted_model f2 =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_A") + lm::linear_term("in_B")), d.table);

  print_fit("three groups, one zero (in_A + in_B + in_C)", f0);
  print_fit("three groups, one zero (1 + in_B + in_C)", f1);
  print_fit("three groups, one zero (1 + in_A + in_B)", f2);

  for (const lm::fitted_model* fp : {&f0, &f1, &f2}) {
    CAPTURE(fp->certificate().reason);
    CHECK(fp->certificate().state == lm::certificate_state::boundary);
    REQUIRE(fp->certificate().boundary.size() == 1);
  }

  check_infinite_row(f0, "in_A");
  check_estimated_row(f0, "in_B");
  check_estimated_row(f0, "in_C");

  check_infinite_row(f1, "intercept");
  check_infinite_row(f1, "in_B");
  check_infinite_row(f1, "in_C");

  check_estimated_row(f2, "intercept");
  check_infinite_row(f2, "in_A");
  check_estimated_row(f2, "in_B");

  const numbers v0 = padded(f0, {0.0, 0.0, 1.0});
  const numbers v1 = padded(f1, {1.0, 0.0, 1.0});
  const numbers v2 = padded(f2, {1.0, 0.0, 0.0});
  const double c0 = linear_u(f0, v0), c1 = linear_u(f1, v1), c2 = linear_u(f2, v2);
  const double var0 = variance_of(f0, v0), var1 = variance_of(f1, v1), var2 = variance_of(f2, v2);
  CHECK(var0 >= 0.0);
  CHECK(var1 >= 0.0);
  CHECK(var2 >= 0.0);
  check_close("log sd of C (1 + in_B + in_C vs indicators)", c1, c0, 1e-3);
  check_close("log sd of C (1 + in_A + in_B vs indicators)", c2, c0, 1e-3);
  check_close("se of log sd of C (1 + in_B + in_C vs indicators)", std::sqrt(var1), std::sqrt(var0), 1e-3);
  check_close("se of log sd of C (1 + in_A + in_B vs indicators)", std::sqrt(var2), std::sqrt(var0), 1e-3);
}

TEST_CASE("equation of a hyperparameter: two groups of three at zero") {
  const grouped_subjects d(14, {0.0, 0.0, 1.0}, 40, 6, 0.5);
  const lm::fitted_model f0 =
      lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B") + lm::linear_term("in_C")), d.table);
  const lm::fitted_model f1 =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B") + lm::linear_term("in_C")), d.table);
  const lm::fitted_model f2 =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_A") + lm::linear_term("in_B")), d.table);

  print_fit("three groups, two zero (in_A + in_B + in_C)", f0);
  print_fit("three groups, two zero (1 + in_B + in_C)", f1);
  print_fit("three groups, two zero (1 + in_A + in_B)", f2);

  for (const lm::fitted_model* fp : {&f0, &f1, &f2}) {
    CAPTURE(fp->certificate().reason);
    CHECK(fp->certificate().state == lm::certificate_state::boundary);
    REQUIRE(fp->certificate().boundary.size() == 1);
  }

  check_infinite_row(f0, "in_A");
  check_infinite_row(f0, "in_B");
  check_estimated_row(f0, "in_C");

  const numbers v0 = padded(f0, {0.0, 0.0, 1.0});
  const numbers v1 = padded(f1, {1.0, 0.0, 1.0});
  const numbers v2 = padded(f2, {1.0, 0.0, 0.0});
  const double c0 = linear_u(f0, v0), c1 = linear_u(f1, v1), c2 = linear_u(f2, v2);
  const double var0 = variance_of(f0, v0), var1 = variance_of(f1, v1), var2 = variance_of(f2, v2);
  CHECK(var0 >= 0.0);
  CHECK(var1 >= 0.0);
  CHECK(var2 >= 0.0);
  check_close("log sd of C (1 + in_B + in_C vs indicators)", c1, c0, 1e-3);
  check_close("log sd of C (1 + in_A + in_B vs indicators)", c2, c0, 1e-3);
  check_close("se of log sd of C (1 + in_B + in_C vs indicators)", std::sqrt(var1), std::sqrt(var0), 1e-3);
  check_close("se of log sd of C (1 + in_A + in_B vs indicators)", std::sqrt(var2), std::sqrt(var0), 1e-3);
}

TEST_CASE("equation of a hyperparameter: a numeric variable, no end") {
  numbers z = unit_grid(80);
  const grouped_subjects d1(15, z, [](double zv) { return std::exp(-1.0 + 1.2 * zv); }, 6, 0.5);
  const lm::fitted_model f1 = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("z")), d1.table);
  CAPTURE(f1.certificate().reason);
  print_fit("numeric z, no end", f1);

  CHECK(f1.certificate().state == lm::certificate_state::converged);
  CHECK(f1.certificate().boundary.empty());
  check_all_errors_finite(f1);

  z.back() = 30.0;
  const grouped_subjects d2(15, z, [](double zv) { return std::exp(-1.0 + 1.2 * std::min(zv, 1.0)); }, 6, 0.5);
  const lm::fitted_model f2 = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("z")), d2.table);
  CAPTURE(f2.certificate().reason);
  print_fit("numeric z, last subject at 30", f2);

  CHECK(f2.certificate().boundary.empty());
  check_all_errors_finite(f2);
}

TEST_CASE("equation of a hyperparameter: a numeric variable, all the effects zero") {
  const numbers z = unit_grid(80);
  const grouped_subjects d(16, z, [](double) { return 0.0; }, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("z")), d.table);
  CAPTURE(f.certificate().reason);
  print_fit("numeric z, all zero", f);

  CHECK(f.certificate().state == lm::certificate_state::boundary);
  REQUIRE(f.certificate().boundary.size() == 1);
  check_infinite_row(f, "intercept");
  check_infinite_row(f, "z");
}

TEST_CASE("equation of a hyperparameter: a small standard deviation that is not zero") {
  const grouped_subjects d(17, {0.15, 0.8}, 60, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table);
  CAPTURE(f.certificate().reason);
  print_fit("small non-zero sd (1 + in_B)", f);

  const bool ok =
      f.certificate().state == lm::certificate_state::converged || f.certificate().state == lm::certificate_state::boundary;
  REQUIRE(ok);
  if (f.certificate().boundary.empty()) check_all_errors_finite(f);
}

// The search goes to a standard deviation of e^-45 or less, where the derivatives of the criterion along it are rounding.
TEST_CASE("equation of a hyperparameter: a search that lands far beyond the end") {
  const std::pair<std::uint64_t, int> samples[] = {{20092, 6}, {20165, 6}, {50068, 16}};
  for (const auto& [seed, subjects] : samples) {
    CAPTURE(seed);
    const grouped_subjects d(seed, {0.1, 0.175, 0.25}, subjects, 6, 0.5);
    const lm::fitted_model f =
        lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B") + lm::linear_term("in_C")), d.table);
    print_fit("far end, seed " + std::to_string(seed), f);
    CHECK(f.certificate().state == lm::certificate_state::boundary);
    CHECK(f.certificate().boundary.size() == 1);
  }
}

// One standard deviation for each group, without an equation. In the first samples the search goes to e^-16 or less in one
// step, where the slope of the criterion is exactly 0: an end of the domain, which was given as an estimate with a standard
// error of 1e7. In the last one the criterion has a minimum at a small standard deviation, with a standard error of about 50.
TEST_CASE("a standard deviation without an equation: far beyond the end, and small with a minimum") {
  const auto model = [](bool held) {
    lm::model_description m;
    auto a = m.effects("a", {.by = "g", .size = 1});
    auto b = m.effects("b", {.by = "g", .size = 1});
    if (held) a.hyper("sd") = lm::hold_value(1e-8);
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") =
        lm::intercept_term() + lm::linear_term("x") + a[1] * lm::column("in_A") + b[1] * lm::column("in_B");
    return m;
  };
  const std::pair<std::uint64_t, int> samples[] = {{20076, 5}, {20204, 10}, {20234, 5}, {20282, 10}};
  for (const auto& [seed, subjects] : samples) {
    CAPTURE(seed);
    const grouped_subjects d(seed, {0.05, 0.09}, subjects, 6, 0.5);
    const lm::fitted_model f = lm::fit(model(false), d.table);
    print_fit("no equation, seed " + std::to_string(seed), f);
    CHECK(f.certificate().state == lm::certificate_state::boundary);
    const lm::result_table& h = f.hyper_table();
    int far = 0;
    for (std::size_t i = 0; i < h.row_count(); ++i)
      if (h.numbers("free_estimate")[i] < -8.0) {
        ++far;
        CHECK(h.text("state")[i] == "boundary");
        CHECK(std::isnan(h.numbers("free_standard_error")[i]));
      }
    CHECK(far >= 1);
  }
  const grouped_subjects d(20277, {0.05, 0.09}, 10, 6, 0.5);
  const lm::fitted_model f = lm::fit(model(false), d.table);
  const lm::result_table& h = f.hyper_table();
  const std::size_t a = row_of(h, {{"term", "a"}});
  CHECK(h.text("state")[a] == "estimated");
  CHECK(h.numbers("free_estimate")[a] < -3.0);
  CHECK(std::isfinite(h.numbers("free_standard_error")[a]));
  const double rise = lm::fit(model(true), d.table).criterion().value - f.criterion().value;
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("the criterion at 0 above that minimum: %.3g\n", rise);
  CHECK(rise > 0.0);
}
