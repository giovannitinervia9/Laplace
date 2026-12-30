// correlation_table(correlation_request): correlations and standard deviations of effect blocks with Wald intervals,
// structures, Student t effects, held correlations, a response with an equation, and refusals.
#include "effect_correlation_data.hpp"

#include <laplace/math/normal.hpp>
#include <laplace/model/confidence_intervals.hpp>

using namespace after_fit_test;

namespace {

constexpr double exact_bound = 1e-12;
constexpr double fd_step = 1e-5;
constexpr double fd_se_bound = 1e-7;
constexpr double held_bound = 1e-14;

// Central-difference standard errors for the standard deviations and correlations of the first block, skipping held and
// boundary hyperparameters.
numbers fd_spread_errors(const lm::fitted_model& f) {
  const lm::penalized_block& b = f.data().penalties.blocks.at(0);
  const numbers& free = f.hyper_table().numbers("free_estimate");
  REQUIRE(free.size() == b.table.hyperparameters.size());
  const std::size_t d = b.table.coordinates.size();
  const std::size_t n_pairs = d * (d - 1) / 2;
  const lm::named_covariance w = f.criterion_covariance();
  const std::size_t n = w.names.row_count();
  std::vector<numbers> g(d + n_pairs, numbers(n, 0.0));
  for (std::size_t k = 0; k < free.size(); ++k) {
    const int a = b.sources[k].coordinate;
    if (a < 0) continue;
    const auto ua = static_cast<std::size_t>(a);
    if (std::isnan(w.values[ua * n + ua])) continue;
    numbers plus = free, minus = free;
    plus[k] += fd_step;
    minus[k] -= fd_step;
    const lm::block_covariance cp = lm::covariance_of_block(b.table, plus);
    const lm::block_covariance cm = lm::covariance_of_block(b.table, minus);
    for (std::size_t i = 0; i < d; ++i) g[i][ua] += (cp.sd[i] - cm.sd[i]) / (2.0 * fd_step);
    std::size_t pair = 0;
    for (std::size_t i = 1; i < d; ++i)
      for (std::size_t j = 0; j < i; ++j, ++pair)
        g[d + pair][ua] += (cp.correlation[i * d + j] - cm.correlation[i * d + j]) / (2.0 * fd_step);
  }
  numbers se(d + n_pairs, 0.0);
  for (std::size_t r = 0; r < d + n_pairs; ++r) {
    double var = 0.0;
    for (std::size_t a = 0; a < n; ++a) {
      if (std::isnan(w.values[a * n + a])) continue;
      for (std::size_t q = 0; q < n; ++q) {
        if (std::isnan(w.values[q * n + q])) continue;
        var += g[r][a] * g[r][q] * w.values[a * n + q];
      }
    }
    se[r] = std::sqrt(var);
  }
  return se;
}

}  // namespace

TEST_CASE("correlation_table(request): two columns match hyper_table and confidence_intervals") {
  const two_col_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1", "x"});
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const auto check_level = [&](double level, const lm::result_table& t, const lm::result_table& ci) {
    REQUIRE(t.row_count() == 3);
    CHECK(t.text("quantity") == labels{"standard_deviation", "standard_deviation", "correlation"});
    CHECK(t.text("first") == labels{"1", "x", "1"});
    CHECK(t.text("second") == labels{"", "", "x"});
    CHECK(t.text("state") == labels{"estimated", "estimated", "estimated"});
    CHECK(t.text("covariance") ==
          labels{"with_criterion_uncertainty", "with_criterion_uncertainty", "with_criterion_uncertainty"});
    CHECK(t.text("note") == labels{"", "", ""});

    const lm::result_table& h = f.hyper_table();
    const std::string names[3] = {"sd[1]", "sd[x]", "correlation"};
    for (std::size_t i = 0; i < 3; ++i) {
      const std::size_t hr = row_of(h, {{"name", names[i]}});
      const std::size_t cr = row_of(ci, {{"term", "random(g: 1, x)"}, {"name", names[i]}});
      const std::string tag = names[i] + " (level " + std::to_string(level) + ")";
      check_close(tag + " estimate", t.numbers("estimate")[i], h.numbers("estimate")[hr], exact_bound);
      check_close(tag + " standard_error", t.numbers("standard_error")[i], h.numbers("standard_error")[hr], exact_bound);
      check_close(tag + " lower", t.numbers("lower")[i], ci.numbers("lower")[cr], exact_bound);
      check_close(tag + " upper", t.numbers("upper")[i], ci.numbers("upper")[cr], exact_bound);
    }
  };

  check_level(0.95, f.correlation_table({.standard_deviations = true}), lm::confidence_intervals(f));
  check_level(0.8, f.correlation_table({.interval = {.level = 0.8}, .standard_deviations = true}),
              lm::confidence_intervals(f, {.level = 0.8}));
}

TEST_CASE("correlation_table(request): three columns against central differences and interval formulas") {
  const three_col_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"}) + lm::random_term("g", {"1", "x1", "x2"});
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table t = f.correlation_table({.standard_deviations = true});
  REQUIRE(t.row_count() == 6);
  CHECK(t.text("quantity") == labels{"standard_deviation", "standard_deviation", "standard_deviation", "correlation",
                                     "correlation", "correlation"});
  CHECK(t.text("first") == labels{"1", "x1", "x2", "1", "1", "x1"});
  CHECK(t.text("second") == labels{"", "", "", "x1", "x2", "x2"});

  const lm::penalized_block& b = f.data().penalties.blocks.at(0);
  const numbers& free = f.hyper_table().numbers("free_estimate");
  REQUIRE(free.size() == b.table.hyperparameters.size());
  const lm::block_covariance cov = lm::covariance_of_block(b.table, free);
  const std::size_t corr_idx[3] = {1 * 3 + 0, 2 * 3 + 0, 2 * 3 + 1};
  for (std::size_t i = 0; i < 3; ++i)
    check_close("sd estimate", t.numbers("estimate")[i], cov.sd[i], exact_bound);
  for (std::size_t p = 0; p < 3; ++p)
    check_close("correlation estimate", t.numbers("estimate")[3 + p], cov.correlation[corr_idx[p]], exact_bound);

  const numbers fd = fd_spread_errors(f);
  const double z = laplace::math::Phi_inv(0.5 * (1.0 + 0.95));
  for (std::size_t r = 0; r < 6; ++r) {
    const double se = t.numbers("standard_error")[r];
    check_close("delta method se", se, fd[r], fd_se_bound);
    const double est = t.numbers("estimate")[r];
    double lo = 0.0, hi = 0.0;
    if (r < 3) {
      const double step = z * se / est;
      lo = est * std::exp(-step);
      hi = est * std::exp(step);
    } else {
      const double at = std::atanh(est);
      const double step = z * se / (1.0 - est * est);
      lo = std::tanh(at - step);
      hi = std::tanh(at + step);
    }
    check_close("interval lower", t.numbers("lower")[r], lo, exact_bound);
    check_close("interval upper", t.numbers("upper")[r], hi, exact_bound);
  }
}

TEST_CASE("correlation_table(request): unstructured and factor structures on three columns") {
  const three_col_data d;
  for (const lm::structure_description& s : {lm::unstructured_structure(), lm::factor_structure(1)}) {
    CAPTURE(s.name);
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"}) +
                        lm::random_term("g", {"1", "x1", "x2"}, {.structure = s});
    const lm::fitted_model f = lm::fit(m, d.table);
    REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
    const bool at_end = f.certificate().state == lm::certificate_state::boundary;  // a unique deviation of the factor at zero

    const lm::result_table t = f.correlation_table({.standard_deviations = true});
    REQUIRE(t.row_count() == 6);
    const lm::penalized_block& b = f.data().penalties.blocks.at(0);
    const numbers& free = f.hyper_table().numbers("free_estimate");
    const lm::block_covariance cov = lm::covariance_of_block(b.table, free);
    const std::size_t corr_idx[3] = {1 * 3 + 0, 2 * 3 + 0, 2 * 3 + 1};
    for (std::size_t i = 0; i < 3; ++i)
      check_close("sd estimate", t.numbers("estimate")[i], cov.sd[i], exact_bound);
    for (std::size_t p = 0; p < 3; ++p)
      check_close("correlation estimate", t.numbers("estimate")[3 + p], cov.correlation[corr_idx[p]], exact_bound);
    if (at_end) {
      const lm::result_table& h = f.hyper_table();
      std::string coord;
      int boundary_count = 0;
      for (std::size_t k = 0; k < h.row_count(); ++k)
        if (h.text("state")[k] == "boundary") {
          ++boundary_count;
          const std::string& name = h.text("name")[k];
          REQUIRE(name.starts_with("unique_sd["));
          REQUIRE(name.ends_with("]"));
          coord = name.substr(10, name.size() - 11);
        }
      REQUIRE(boundary_count == 1);
      const numbers fd = fd_spread_errors(f);
      for (std::size_t r = 0; r < 6; ++r) {
        const bool touches = t.text("first")[r] == coord || t.text("second")[r] == coord;
        CHECK(t.text("state")[r] == (touches ? "given_boundary" : "estimated"));
        CHECK(t.text("note")[r] ==
              (touches ? "a number of the matrix is at the end of its domain, and the standard error takes it as known" : ""));
        const double se = t.numbers("standard_error")[r];
        CHECK((std::isfinite(se) && se > 0.0));
        check_close("factor boundary se", se, fd[r], fd_se_bound);
        CHECK(t.numbers("lower")[r] < t.numbers("estimate")[r]);
        CHECK(t.numbers("estimate")[r] < t.numbers("upper")[r]);
      }
      continue;
    }
    for (std::size_t r = 0; r < 6; ++r) {
      const double se = t.numbers("standard_error")[r];
      CHECK(t.text("state")[r] == "estimated");
      CHECK((std::isfinite(se) && se > 0.0));
      CHECK(t.numbers("lower")[r] < t.numbers("estimate")[r]);
      CHECK(t.numbers("estimate")[r] < t.numbers("upper")[r]);
    }
  }
}

TEST_CASE("correlation_table(request): a correlation at its end leaves the others their errors") {
  numbers y, x1, x2;
  std::vector<int> g;
  labels names;
  et::rng r(88);
  for (int k = 0; k < 40; ++k) {
    names.push_back("g" + std::to_string(k));
    const double z0 = r.norm(), z1 = r.norm();
    const double b0 = 0.9 * z0;
    const double b1 = 0.7 * (0.4 * z0 + std::sqrt(0.84) * z1);
    const double b2 = 0.5 * b0 + 0.6 * b1;
    for (int m = 0; m < 12; ++m) {
      const double a = r.norm(), b = r.norm();
      g.push_back(k);
      x1.push_back(a);
      x2.push_back(b);
      y.push_back(0.5 + 0.3 * a - 0.2 * b + b0 + b1 * a + b2 * b + 0.4 * r.norm());
    }
  }
  lm::data_table table;
  table.add_column("y", y);
  table.add_column("x1", x1);
  table.add_column("x2", x2);
  table.add_factor("g", g, names);

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"}) + lm::random_term("g", {"1", "x1", "x2"});
  const lm::fitted_model f = lm::fit(m, table);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);

  const lm::result_table& h = f.hyper_table();
  int boundary_count = 0;
  std::string boundary_name;
  for (std::size_t k = 0; k < h.row_count(); ++k)
    if (h.text("state")[k] == "boundary") {
      ++boundary_count;
      boundary_name = h.text("name")[k];
    }
  REQUIRE(boundary_count == 1);
  REQUIRE(boundary_name.starts_with("correlation"));

  const lm::result_table t = f.correlation_table({.standard_deviations = true});
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    for (std::size_t row = 0; row < t.row_count(); ++row)
      std::printf("%-18s %-3s %-3s est=% .6f se=% .6f [% .6f, % .6f] %-14s %s\n", t.text("quantity")[row].c_str(),
                  t.text("first")[row].c_str(), t.text("second")[row].c_str(), t.numbers("estimate")[row],
                  t.numbers("standard_error")[row], t.numbers("lower")[row], t.numbers("upper")[row],
                  t.text("state")[row].c_str(), t.text("note")[row].c_str());
  }
  REQUIRE(t.row_count() == 6);
  CHECK(t.text("state")[3] == "estimated");
  bool any_given = false;
  for (std::size_t row = 3; row < 6; ++row)
    if (t.text("state")[row] == "given_boundary") any_given = true;
  CHECK(any_given);

  const numbers fd = fd_spread_errors(f);
  for (std::size_t row = 0; row < 6; ++row) {
    const double se = t.numbers("standard_error")[row];
    if (t.text("state")[row] == "boundary") {
      CHECK((std::isnan(se) && std::isnan(t.numbers("lower")[row]) && std::isnan(t.numbers("upper")[row])));
    } else {
      CHECK((std::isfinite(se) && se > 0.0));
      check_close("correlation boundary se", se, fd[row], fd_se_bound);
      CHECK(t.numbers("lower")[row] < t.numbers("estimate")[row]);
      CHECK(t.numbers("estimate")[row] < t.numbers("upper")[row]);
    }
  }
  const std::string sd_names[3] = {"sd[1]", "sd[x1]", "sd[x2]"};
  for (std::size_t i = 0; i < 3; ++i) {
    CHECK(t.text("state")[i] == "estimated");
    const std::size_t hr = row_of(h, {{"name", sd_names[i]}});
    check_close(sd_names[i] + " standard_error", t.numbers("standard_error")[i], h.numbers("standard_error")[hr], exact_bound);
  }

  const lm::result_table plain = f.correlation_table();
  REQUIRE(plain.row_count() == 3);
  for (std::size_t p = 0; p < 3; ++p) CHECK(plain.text("state")[p] == t.text("state")[3 + p]);
}

TEST_CASE("correlation_table(request): two columns at their end") {
  numbers y, x;
  std::vector<int> g;
  labels names;
  et::rng r(84);
  for (int k = 0; k < 30; ++k) {
    names.push_back("g" + std::to_string(k));
    const double b0 = 0.9 * r.norm();
    const double b1 = 0.8 * b0;
    for (int m = 0; m < 8; ++m) {
      const double xi = r.norm();
      g.push_back(k);
      x.push_back(xi);
      y.push_back(1.0 + 0.4 * xi + b0 + b1 * xi + 0.4 * r.norm());
    }
  }
  lm::data_table table;
  table.add_column("y", y);
  table.add_column("x", x);
  table.add_factor("g", g, names);

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1", "x"});
  const lm::fitted_model f = lm::fit(m, table);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);

  const lm::result_table t = f.correlation_table({.standard_deviations = true});
  REQUIRE(t.row_count() == 3);
  for (std::size_t i = 0; i < 2; ++i) {
    CHECK(t.text("state")[i] == "estimated");
    CHECK((std::isfinite(t.numbers("standard_error")[i]) && t.numbers("standard_error")[i] > 0.0));
    CHECK(t.numbers("lower")[i] < t.numbers("estimate")[i]);
    CHECK(t.numbers("estimate")[i] < t.numbers("upper")[i]);
  }
  CHECK(t.text("state")[2] == "boundary");
  CHECK(std::isnan(t.numbers("standard_error")[2]));
  CHECK(std::isnan(t.numbers("lower")[2]));
  CHECK(std::isnan(t.numbers("upper")[2]));

  const lm::result_table plain = f.correlation_table();
  REQUIRE(plain.row_count() == 1);
  CHECK(plain.text("state")[0] == "boundary");
  CHECK(std::isnan(plain.numbers("standard_error")[0]));
}

TEST_CASE("correlation_table(request): Student t effects with nu held at 5 and at 2") {
  const two_col_data d;
  const auto fit_student = [&](double nu) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") +
                        lm::random_term("g", {"1", "x"}, {.law = lm::mvstudent_distrib().hold("nu", nu)});
    return lm::fit(m, d.table);
  };

  const lm::fitted_model f5 = fit_student(5.0);
  REQUIRE(f5.certificate().state == lm::certificate_state::converged);
  const lm::result_table t5 = f5.correlation_table({.standard_deviations = true});
  REQUIRE(t5.row_count() == 3);
  const lm::result_table& h5 = f5.hyper_table();
  const double factor = std::sqrt(5.0 / 3.0);
  check_close("Student t sd[1]", t5.numbers("estimate")[0], h5.numbers("estimate")[row_of(h5, {{"name", "sd[1]"}})] * factor,
              exact_bound);
  check_close("Student t sd[x]", t5.numbers("estimate")[1], h5.numbers("estimate")[row_of(h5, {{"name", "sd[x]"}})] * factor,
              exact_bound);
  for (std::size_t r = 0; r < 3; ++r) {
    CHECK((std::isfinite(t5.numbers("standard_error")[r]) && t5.numbers("standard_error")[r] > 0.0));
    CHECK(t5.numbers("lower")[r] < t5.numbers("estimate")[r]);
    CHECK(t5.numbers("estimate")[r] < t5.numbers("upper")[r]);
    CHECK(t5.text("note")[r].empty());
  }

  lm::model_description held;
  held.response("y", lm::named_distrib("gaussian1"));
  held.parameter("mu") = lm::intercept_term() + lm::linear_term("x") +
                         lm::random_term("g", {"1", "x"}, {.law = lm::mvstudent_distrib().hold("correlation", 0.5)});
  const lm::result_table with_nu = lm::fit(held, d.table).correlation_table();
  REQUIRE(with_nu.row_count() == 1);
  CHECK(with_nu.text("state")[0] == "held");

  const lm::fitted_model f2 = fit_student(2.0);
  REQUIRE(f2.certificate().state == lm::certificate_state::converged);
  const lm::result_table t2 = f2.correlation_table({.standard_deviations = true});
  REQUIRE(t2.row_count() == 3);
  for (std::size_t i = 0; i < 2; ++i) {
    CHECK((std::isinf(t2.numbers("estimate")[i]) && t2.numbers("estimate")[i] > 0.0));
    CHECK(std::isnan(t2.numbers("standard_error")[i]));
    CHECK(std::isnan(t2.numbers("lower")[i]));
    CHECK(std::isnan(t2.numbers("upper")[i]));
    CHECK_FALSE(t2.text("note")[i].empty());
  }
  CHECK(std::isfinite(t2.numbers("estimate")[2]));
  CHECK((std::isfinite(t2.numbers("standard_error")[2]) && t2.numbers("standard_error")[2] > 0.0));
  CHECK(t2.numbers("lower")[2] < t2.numbers("estimate")[2]);
  CHECK(t2.numbers("estimate")[2] < t2.numbers("upper")[2]);
  CHECK(t2.text("note")[2].empty());
}

TEST_CASE("correlation_table(request): held correlation keeps standard deviations estimated") {
  const two_col_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") +
                      lm::random_term("g", {"1", "x"}, {.hyper = {{"correlation", lm::hold_value(0.5)}}});
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table t = f.correlation_table({.standard_deviations = true});
  REQUIRE(t.row_count() == 3);
  for (std::size_t i = 0; i < 2; ++i) {
    CHECK(t.text("state")[i] == "estimated");
    CHECK((std::isfinite(t.numbers("standard_error")[i]) && t.numbers("standard_error")[i] > 0.0));
    CHECK(t.numbers("lower")[i] < t.numbers("estimate")[i]);
    CHECK(t.numbers("estimate")[i] < t.numbers("upper")[i]);
  }
  CHECK(t.text("state")[2] == "held");
  check_close("held correlation", t.numbers("estimate")[2], 0.5, held_bound);
  CHECK(std::isnan(t.numbers("standard_error")[2]));
  CHECK(std::isnan(t.numbers("lower")[2]));
  CHECK(std::isnan(t.numbers("upper")[2]));
}

TEST_CASE("correlation_table(request): with held scales of a precision the standard deviations read the correlation") {
  const two_col_data d;
  const double roots[2] = {1.2, 1.5};
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") =
      lm::intercept_term() + lm::linear_term("x") +
      lm::random_term("g", {"1", "x"},
                      {.law = lm::mvgaussian2_distrib().hold("root_precision[1]", roots[0]).hold("root_precision[x]", roots[1])});
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table& h = f.hyper_table();
  const std::size_t row = row_of(h, {{"name", "precision_correlation"}});
  const double r = h.numbers("estimate")[row], error = h.numbers("standard_error")[row], rest = 1.0 - r * r;
  const lm::result_table t = f.correlation_table({.standard_deviations = true});
  REQUIRE(t.row_count() == 3);
  for (std::size_t i = 0; i < 2; ++i) {  // the inverse of the precision has diagonal 1 / (root^2 (1 - r^2))
    CHECK(t.text("state")[i] == "estimated");
    check_close("sd from a precision", t.numbers("estimate")[i], 1.0 / (roots[i] * std::sqrt(rest)), exact_bound);
    check_close("its standard error", t.numbers("standard_error")[i],
                std::fabs(r) / (roots[i] * rest * std::sqrt(rest)) * error, exact_bound);
  }
  check_close("correlation from a precision", t.numbers("estimate")[2], -r, exact_bound);
}

TEST_CASE("correlation_table(request): a correlation of the response with an equation has the state varies") {
  const two_col_data d;
  lm::model_description m;
  m.response({"y", "x"}, lm::mvgaussian_distrib());
  m.parameter("correlation") = lm::intercept_term() + lm::linear_term("w");
  lm::data_table table = d.table;
  numbers w;
  for (const int k : d.g) w.push_back(k / 30.0 - 0.5);
  table.add_column("w", w);
  const lm::fitted_model f = lm::fit(m, table);
  CHECK(f.correlation_table().row_count() == 0);
  const lm::result_table t = f.correlation_table({.standard_deviations = true});
  REQUIRE(t.row_count() == 1);
  CHECK(t.text("state")[0] == "varies");
  for (const char* column : {"estimate", "standard_error", "lower", "upper"}) CHECK(std::isnan(t.numbers(column)[0]));
  CHECK_FALSE(t.text("note")[0].empty());
}

TEST_CASE("correlation_table(request): refusals and unchanged eight-column table") {
  const two_col_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1", "x"});
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  CHECK(error_of([&] { (void)f.correlation_table({.interval = {.level = 1.0}}); }).code() == code::invalid_number);
  CHECK(error_of([&] { (void)f.correlation_table({.interval = {.statistic = lm::lrt_statistic{}}}); }).code() ==
        code::not_applicable);
  CHECK(error_of([&] {
          (void)f.correlation_table(
              {.interval = {.statistic = lm::wald_statistic{.reference = lm::wald_reference::satterthwaite}}});
        }).code() == code::not_applicable);

  const lm::result_table old_table = f.correlation_table();
  labels columns;
  for (const lm::result_column& col : old_table.columns()) columns.push_back(col.name);
  CHECK(columns == labels{"equation", "term", "part", "first", "second", "estimate", "standard_error", "state"});
  const lm::result_table new_table = f.correlation_table({});
  REQUIRE(old_table.row_count() == 1);
  REQUIRE(new_table.row_count() == 1);
  CHECK(old_table.numbers("estimate")[0] == new_table.numbers("estimate")[0]);
  CHECK(old_table.numbers("standard_error")[0] == new_table.numbers("standard_error")[0]);
  CHECK(old_table.text("state")[0] == new_table.text("state")[0]);
}
