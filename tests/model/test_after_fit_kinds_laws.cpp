// Circular and simplex responses (entered by this unit) against the predicted quantities, the residuals and simulate().
#include "fit_common.hpp"

#include <laplace/distrib/dirichlet.hpp>
#include <laplace/distrib/vonmises.hpp>
#include <laplace/model/register_law.hpp>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

using namespace fit_test;

namespace {

#ifdef LAPLACE_TEST_ENTER_VONMISES
[[maybe_unused]] const bool entered_vonmises =
    lm::enter_law_form<laplace::distrib::vonmises_distrib, laplace::engine::distrib_list>("vonmises");
#endif
#ifdef LAPLACE_TEST_ENTER_DIRICHLET
[[maybe_unused]] const bool entered_dirichlet =
    lm::enter_law_form<laplace::distrib::dirichlet_distrib, laplace::engine::distrib_list>("dirichlet");
#endif

using enum lm::residual_kind;

constexpr int draws_count = 4000;
constexpr double bound = 1e-12;

double mean_of(const numbers& v) {
  double s = 0.0;
  for (const double x : v) s += x;
  return s / static_cast<double>(v.size());
}

numbers draws_of(const lm::result_table& t, std::size_t row, const std::string& suffix = {}) {
  numbers out;
  out.reserve(draws_count);
  for (const auto& c : t.columns())
    if (suffix.empty() || c.name.ends_with(suffix)) out.push_back(std::get<numbers>(c.values)[row]);
  return out;
}

template <class F>
void check_refusal(F&& call, const std::string& word, code expected = code::not_applicable) {
  const lm::model_error e = error_of(std::forward<F>(call));
  CAPTURE(std::string(e.what()));
  CHECK(e.code() == expected);
  CHECK(std::string(e.what()).find(word) != std::string::npos);
}

}  // namespace

TEST_CASE("kinds of response: an angle") {
  constexpr int N = 60;
  constexpr double pi = std::numbers::pi;
  et::rng r(131);
  numbers y;
  y.reserve(N);
  for (int i = 0; i < N; ++i) y.push_back(std::remainder(0.5 + 0.6 * r.norm(), 2.0 * pi));
  lm::data_table table;
  table.add_column("y", y);

  lm::model_description m;
  m.response("y", lm::named_distrib("vonmises"));
  const lm::fitted_model f = lm::fit(m, table);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table params = f.fitted_value_table({lm::predicted_parameters()});
  const double mu = params.numbers("mu")[0];
  const double s = params.numbers("s")[0];
  const double kappa = laplace::distrib::vonmises_kappa_from_s(s);

  check_refusal([&] { (void)f.fitted_value_table({lm::predicted_mean()}); }, "vonmises");
  check_refusal([&] { (void)f.fitted_value_table({lm::predicted_variance()}); }, "vonmises");
  check_refusal([&] { (void)f.residual_table(response); }, "vonmises");
  check_refusal([&] { (void)f.residual_table(pearson); }, "vonmises");

  const double i0 = std::cyl_bessel_i(0.0, kappa);
  const auto simpson_cdf = [&](double b) {
    constexpr int panels = 2000;
    const double a = -pi, h = (b - a) / panels, norm = 2.0 * pi * i0;
    const auto pdf = [&](double angle) { return std::exp(kappa * std::cos(angle - mu)) / norm; };
    double sum = pdf(a) + pdf(b);
    for (int k = 1; k < panels; ++k) sum += (k % 2 == 0 ? 2.0 : 4.0) * pdf(a + k * h);
    return sum * h / 3.0;
  };

  const double p07 = simpson_cdf(0.7);
  const lm::result_table prob = f.fitted_value_table({lm::predicted_probability_at_most(0.7)});
  check_close("probability(<=0.7)", prob.numbers("probability(<=0.7)")[0], p07, 1e-9);

  const lm::result_table quant = f.fitted_value_table({lm::predicted_quantile(p07)});
  check_close("quantile(p)", quant.numbers(quant.columns().front().name)[0], 0.7, 1e-7);

  const lm::result_table r_quant = f.residual_table(quantile, 1);
  check_close("quantile residual probability_at_most", r_quant.numbers("probability_at_most")[0], simpson_cdf(y[0]),
              1e-9);
  CHECK(std::isfinite(r_quant.numbers("residual")[0]));

  const lm::result_table drawn_table = f.simulate(table, draws_count, 41, {.effects = lm::simulated_effects::fitted});
  REQUIRE(drawn_table.columns().size() == draws_count);
  const double target_cos = std::cyl_bessel_i(1.0, kappa) / i0;
  for (const std::size_t row : {0u, 7u}) {
    const numbers drawn = draws_of(drawn_table, row);
    bool in_range = true;
    double sum_cos = 0.0;
    for (const double v : drawn) {
      in_range = in_range && v >= -pi && v <= pi;
      sum_cos += std::cos(v - mu);
    }
    CHECK(in_range);
    CHECK(std::fabs(sum_cos / draws_count - target_cos) <= 5.0 / std::sqrt(draws_count));
  }
}

TEST_CASE("kinds of response: shares") {
  constexpr int N = 60;
  et::rng r(137);
  numbers a, b, c;
  a.reserve(N), b.reserve(N), c.reserve(N);
  for (int i = 0; i < N; ++i) {
    const double wa = std::exp(0.3 + 0.3 * r.norm());
    const double wb = std::exp(-0.2 + 0.3 * r.norm());
    const double wc = std::exp(0.0 + 0.3 * r.norm());
    const double total = wa + wb + wc;
    a.push_back(wa / total);
    b.push_back(wb / total);
    c.push_back(wc / total);
  }
  lm::data_table table;
  table.add_column("a", a);
  table.add_column("b", b);
  table.add_column("c", c);

  lm::model_description m;
  m.response(lm::column_response({"a", "b", "c"}), lm::dirichlet_distrib());
  const lm::fitted_model f = lm::fit(m, table);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table q =
      f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_variance()});
  const double mu_a = q.numbers("mu[a]")[0];
  const double mu_b = q.numbers("mu[b]")[0];
  const double mu_c = 1.0 - mu_a - mu_b;
  const double phi = q.numbers("phi")[0];
  const std::vector<std::tuple<std::string, const numbers*, double>> parts{
      {"a", &a, mu_a}, {"b", &b, mu_b}, {"c", &c, mu_c}};

  const lm::result_table r_resp = f.residual_table(response);
  const lm::result_table r_pear = f.residual_table(pearson);

  for (const auto& [name, obs, mu_k] : parts) {
    const double var_k = mu_k * (1.0 - mu_k) / (phi + 1.0);
    for (std::size_t i = 0; i < N; ++i) {
      check_close("mean(" + name + ")", q.numbers("mean(" + name + ")")[i], mu_k, bound);
      check_close("variance(" + name + ")", q.numbers("variance(" + name + ")")[i], var_k, bound);
      check_close("response(" + name + ")", r_resp.numbers("residual(" + name + ")")[i], (*obs)[i] - mu_k, bound);
      check_close("pearson(" + name + ")", r_pear.numbers("residual(" + name + ")")[i],
                  ((*obs)[i] - mu_k) / std::sqrt(var_k), bound);
    }
  }
  check_refusal([&] { (void)f.fitted_value_table({lm::predicted_quantile(0.5)}); }, "several numbers");
  check_refusal([&] { (void)f.fitted_value_table({lm::predicted_probability_at_most(0.5)}); }, "several numbers");
  check_refusal([&] { (void)f.residual_table(quantile); }, "several numbers");

  const lm::result_table s = f.simulate(table, draws_count, 43, {.effects = lm::simulated_effects::fitted});
  REQUIRE(s.columns().size() == 3 * draws_count);
  for (const std::size_t row : {0u, 7u}) {
    const numbers da = draws_of(s, row, "(a)"), db = draws_of(s, row, "(b)"), dc = draws_of(s, row, "(c)");
    bool positive_unit_sum = true;
    for (std::size_t d = 0; d < draws_count; ++d) {
      positive_unit_sum = positive_unit_sum && da[d] > 0.0 && db[d] > 0.0 && dc[d] > 0.0 &&
                          std::fabs(da[d] + db[d] + dc[d] - 1.0) <= 1e-12;
    }
    CHECK(positive_unit_sum);
    for (const auto& [name, drawn, mu_k] :
         {std::tuple{"a", &da, mu_a}, std::tuple{"b", &db, mu_b}, std::tuple{"c", &dc, mu_c}}) {
      const double var_k = mu_k * (1.0 - mu_k) / (phi + 1.0);
      CAPTURE(std::string(name));
      CHECK(std::fabs(mean_of(*drawn) - mu_k) <= 5.0 * std::sqrt(var_k / draws_count));
    }
  }
}
