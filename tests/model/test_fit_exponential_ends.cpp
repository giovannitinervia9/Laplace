// fit() where the strengths of some smooths go to infinity: the search reads them from the gradient (exponential_end_reader),
// reaches its end in a few steps, and the strengths are at a boundary.
#include "description_models.hpp"
#include "optimizer_fit_common.hpp"

#include <laplace/model/confidence_intervals.hpp>

#include <utility>

using namespace optimizer_fit_test;

namespace {

double count(et::rng& r, double mean) {
  double c = 0.0;
  for (double t = -std::log(r.unif()); t < mean; t -= std::log(r.unif())) ++c;
  return c;
}

struct curves {
  lm::data_table table;
  lm::model_description model;
  std::vector<std::string> names;  // the terms, those without effect last
};

// y on `smooths` curves, of which the last `null` have no effect; the columns times `column_unit`, the response times `unit`
curves simulate(const std::string& law, int rows, int smooths, int null, int seed, double unit = 1.0, double column_unit = 1.0) {
  et::rng r(seed);
  curves d;
  std::vector<numbers> x(static_cast<std::size_t>(smooths), numbers(static_cast<std::size_t>(rows)));
  numbers y(static_cast<std::size_t>(rows));
  for (std::size_t i = 0; i < y.size(); ++i) {
    double eta = 0.3;
    for (int s = 0; s < smooths; ++s) {
      double& at = x[static_cast<std::size_t>(s)][i];
      at = r.unif();
      if (s < smooths - null) eta += 0.5 * std::sin((3.0 + s % 4) * at + s);
      at *= column_unit;
    }
    y[i] = law == "gaussian1" ? unit * (eta + 0.5 * r.norm()) : law == "poisson" ? count(r, std::exp(eta)) : r.unif() < 1.0 / (1.0 + std::exp(-eta));
  }
  d.table.add_column("y", std::move(y));
  d.model.response("y", lm::named_distrib(law));
  lm::term_sum mu = lm::intercept_term();
  for (std::size_t s = 0; s < x.size(); ++s) {
    const std::string name = "x" + std::to_string(s);
    d.table.add_column(name, std::move(x[s]));
    mu = mu + lm::smooth_term(name, {.dimension = 8});
    d.names.push_back("smooth(" + name + ")");
  }
  d.model.parameter("mu") = mu;
  return d;
}

std::vector<int> at_boundary(const lm::fitted_model& f) {
  std::vector<int> out;
  const auto& state = f.hyper_table().text("state");
  for (std::size_t i = 0; i < state.size(); ++i)
    if (state[i] == "boundary") out.push_back(static_cast<int>(i));
  return out;
}

void print(const std::string& what, const lm::fitted_model& f) {
  if (std::getenv("LAPLACE_PRINT_ERRORS") == nullptr) return;
  const auto& s = *f.certificate().criterion_search;
  std::printf("%-28s state %d, %ld iterations, %ld Hessians, V %.9f, strengths", what.c_str(), static_cast<int>(f.certificate().state),
              static_cast<long>(s.iterations), static_cast<long>(s.curvature_evaluations), f.criterion().value);
  const auto h = f.hyper_table();
  for (std::size_t i = 0; i < h.row_count(); ++i) std::printf(" %.3f%s", h.numbers("free_estimate")[i], h.text("state")[i] == "boundary" ? "*" : "");
  std::printf("\n");
}

// V with the strengths at the boundary infinite: V = a + b exp(-u) far out, from two fits that hold them at exp(12) and exp(13),
// where the rounding of V is about 1e-10
void check_limit(const std::string& what, const curves& d, const lm::fitted_model& f) {
  const auto at = at_boundary(f);
  double v[2];
  for (const int k : {0, 1}) {
    lm::term_sum mu = lm::intercept_term();
    for (std::size_t s = 0; s < d.names.size(); ++s) {
      lm::smooth_options o{.dimension = 8};
      if (std::ranges::find(at, static_cast<int>(s)) != at.end()) o.hyper = {{"lambda", lm::hold_value(std::exp(12.0 + k))}};
      mu = mu + lm::smooth_term("x" + std::to_string(s), o);
    }
    lm::model_description m = d.model;
    m.parameter("mu") = mu;
    v[k] = lm::fit(m, d.table, {.outer_tolerance = 1e-9}).criterion().value;
  }
  const double limit = v[1] - (v[0] - v[1]) / (std::exp(1.0) - 1.0);
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
    std::printf("%s: V - limit %.2e, V at 12 - limit %.2e\n", what.c_str(), f.criterion().value - limit, v[0] - limit);
  CHECK(std::fabs(f.criterion().value - limit) <= 2e-6);  // twice the tolerance of the search
}

}  // namespace

TEST_CASE("fit exponential ends: strengths without a finite estimate are reached in a few steps") {
  for (const char* law : {"poisson", "bernoulli"}) {
    const curves d = simulate(law, 1500, 10, 5, 101);
    CAPTURE(law);
    const lm::fitted_model f = lm::fit(d.model, d.table);
    print(law, f);
    CAPTURE(f.certificate().reason);
    REQUIRE(f.certificate().state == lm::certificate_state::boundary);
    CHECK(f.certificate().criterion_search->curvature_evaluations <= 14);
    CHECK(count_of(f, "search_moved_back") == 0);
    const auto at = at_boundary(f);
    CHECK(at.size() >= 3);
    for (const auto& b : f.certificate().boundary) CHECK(b.direction == 1);
    // the curve without effect keeps its line: one degree of freedom
    const auto edf = f.degrees_of_freedom_table();
    for (const int a : at) {
      CHECK(a >= 5);
      const auto row = row_of(edf, {{"term", d.names[static_cast<std::size_t>(a)]}});
      CHECK(std::fabs(edf.numbers("degrees_of_freedom")[row] - 1.0) < 1e-3);
    }
    for (const double e : f.coefficient_table().numbers("standard_error")) CHECK(std::isfinite(e));
    check_limit(law, d, f);
  }
}

TEST_CASE("fit exponential ends: twenty smooths, six without effect" * doctest::test_suite("slow")) {
  const curves d = simulate("poisson", 2000, 20, 6, 6);
  const lm::fitted_model f = lm::fit(d.model, d.table);
  print("twenty", f);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  CHECK(f.certificate().criterion_search->curvature_evaluations <= 14);  // 78 when Newton reads the second derivatives there
  CHECK(count_of(f, "search_moved_back") == 0);
  check_limit("twenty", d, f);
}

// A line plus a bend of 0.1 to 0.3 per cent: the minimum of V is at a strength of about exp(10).
TEST_CASE("fit exponential ends: a minimum far out is an estimate and no boundary") {
  for (const auto& [seed, bend] : {std::pair(5, 0.001), std::pair(45, 0.002), std::pair(22, 0.003)}) {
    CAPTURE(seed);
    et::rng r(seed), noise(seed + 50);
    numbers x, y;
    for (int i = 0; i < 4000; ++i) x.push_back(r.unif()), (void)r.norm();
    for (const double v : x) y.push_back(1.5 + v + bend * std::sin(6.0 * v) + 0.05 * noise.norm());
    lm::data_table t;
    t.add_column("x0", x), t.add_column("y", y);
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::smooth_term("x0", {.dimension = 8});
    const lm::fitted_model f = lm::fit(m, t), b = lm::fit(m, t, {.outer_optimizer = lo::bfgs_settings{}});
    print("seed " + std::to_string(seed), f), print("  bfgs", b);
    const double at = f.hyper_table().numbers("free_estimate")[0];
    CHECK(at > 9.5);
    CHECK(std::fabs(at - b.hyper_table().numbers("free_estimate")[0]) < 0.05);
    CHECK(std::fabs(f.criterion().value - b.criterion().value) <= 1e-6);
    for (const auto* g : {&f, &b}) {
      CHECK(g->certificate().state == lm::certificate_state::converged);
      CHECK(g->hyper_table().text("state")[0] == "estimated");
    }
  }
}

TEST_CASE("fit exponential ends: the units of the response and of the columns do not change what goes to infinity") {
  const lm::fitted_model f = lm::fit(simulate("gaussian1", 400, 5, 3, 103).model, simulate("gaussian1", 400, 5, 3, 103).table);
  print("units of one", f);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  for (const auto& [unit, column] : {std::pair(1e3, 1.0), std::pair(1e-3, 1.0), std::pair(1.0, 1e3), std::pair(1.0, 1e-3)}) {
    CAPTURE(unit);
    CAPTURE(column);
    const curves d = simulate("gaussian1", 400, 5, 3, 103, unit, column);
    const lm::fitted_model g = lm::fit(d.model, d.table);
    print("other units", g);
    CHECK(g.certificate().state == lm::certificate_state::boundary);
    CHECK(at_boundary(g) == at_boundary(f));
  }
}

// A level whose counts are all 0 has no finite effect, and its own table says so; the strength is no reason to say it of others.
TEST_CASE("fit exponential ends: a coefficient that goes to infinity beside a strength that does") {
  et::rng r(1);
  numbers y, x;
  std::vector<int> g;
  for (int i = 0; i < 400; ++i) {
    g.push_back(i % 4), x.push_back(r.unif());
    y.push_back(g.back() == 2 ? 0.0 : count(r, 2.0 + g.back()));
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("x", x), t.add_factor("g", g, {"a", "b", "c", "d"});
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("g").role(lm::on_criterion) + lm::smooth_term("x", {.dimension = 8});
  const lm::fitted_model f = lm::fit(m, t);
  print("no counts", f);
  CHECK(f.certificate().state == lm::certificate_state::boundary);
  CHECK(at_boundary(f).size() == 1);
  const auto state = f.coefficient_table().text("state");
  for (std::size_t j = 0; j < state.size(); ++j) CHECK(state[j] == (j == 2 ? "to_minus_infinity" : "estimated"));
}

TEST_CASE("fit exponential ends: beside a penalty with kinks") {
  curves d = simulate("poisson", 800, 4, 3, 2);
  et::rng r(92);
  numbers w(800 * 4);
  for (double& v : w) v = r.norm();
  d.table.add_matrix("W", w, 800, 4, lm::matrix_order::row_major);
  lm::term_sum mu = lm::intercept_term();
  for (int s = 0; s < 4; ++s) mu = mu + lm::smooth_term("x" + std::to_string(s), {.dimension = 8});
  d.model.parameter("mu") = mu + lm::penalized_term("W", lm::lasso_law({.lambda = lm::hold_value(30.0)}));
  const lm::fitted_model f = lm::fit(d.model, d.table, {.method = lm::fit_method::marginal_laplace});
  print("kinks", f);
  CHECK(f.certificate().state == lm::certificate_state::boundary);
  CHECK(f.certificate().criterion_search->curvature_evaluations <= 14);
}

// From so far out the restricted fits cannot search along the strengths at the boundary, whose derivatives are rounding.
TEST_CASE("fit exponential ends: every strength has its likelihood ratio interval") {
  const curves d = simulate("poisson", 1500, 10, 5, 101);
  const lm::fitted_model f = lm::fit(d.model, d.table);
  const auto at = at_boundary(f);
  REQUIRE(at.size() >= 3);
  std::vector<lm::fitted_quantity> all;
  for (const auto& term : d.names) all.push_back({"mu", term, "lambda"});
  const lm::result_table t = lm::confidence_intervals(f, d.table, all, {.statistic = lm::lrt_statistic{}});
  for (std::size_t i = 0; i < all.size(); ++i) {
    CAPTURE(all[i].term);
    const bool end = std::ranges::find(at, static_cast<int>(i)) != at.end();
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
      std::printf("%s%s [%.6g, %.6g] %s %s\n", all[i].term.c_str(), end ? "*" : "", t.numbers("lower")[i], t.numbers("upper")[i], t.text("lower_state")[i].c_str(), t.text("upper_state")[i].c_str());
    CHECK((t.text("lower_state")[i] == "found" || t.text("lower_state")[i] == "domain_end"));
    CHECK((t.text("upper_state")[i] == "found" || t.text("upper_state")[i] == "domain_end"));
    if (end) CHECK(t.text("upper_state")[i] == "domain_end");
  }
}
