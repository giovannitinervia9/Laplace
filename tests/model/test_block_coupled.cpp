// Penalties and tables of blocks whose coordinates have laws of their own joined by a Gaussian coupling.
#include "block_common.hpp"
#include "refusal_common.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace block_test;
using code = lm::model_error_code;

namespace {

le::penalty_term coupled_term(std::vector<lm::distrib_description> laws,
                              lm::structure_description corr = lm::unstructured_correlation(),
                              bool student = false) {
  const int d = static_cast<int>(laws.size());
  lm::block_description desc{.laws = std::move(laws), .coordinates = labels(d)};
  desc.score_correlation = std::move(corr);
  desc.student_coupling = student;
  const lm::block_law_table table = lm::describe_block_law(desc);
  std::vector<int> coords(static_cast<std::size_t>(d));
  std::iota(coords.begin(), coords.end(), 0);
  std::vector<int> outer(table.hyperparameters.size());
  std::iota(outer.begin(), outer.end(), 0);
  const std::vector<double> natural(table.hyperparameters.size(), std::numeric_limits<double>::quiet_NaN());
  auto terms = lm::make_block_penalty_terms(table, {coords}, outer, natural, {});
  REQUIRE(terms.size() == 1);
  return std::move(terms[0]);
}

void check_identity(const std::vector<double>& r, std::size_t d, double bound) {
  REQUIRE(r.size() == d * d);
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t j = 0; j < d; ++j)
      CHECK(std::fabs(r[i * d + j] - (i == j ? 1.0 : 0.0)) <= bound);
}

void refused(code c, const std::string& text, const lm::block_description& block, const std::string& column = {}) {
  check_refused(c, column, text, [&] { lm::describe_block_law(block); });
}

void check_derivatives(std::vector<lm::distrib_description> laws, const std::vector<double>& th,
                       const std::vector<double>& b, bool student = false) {
  using vec = std::vector<double>;
  const le::penalty_term term = coupled_term(std::move(laws), lm::unstructured_correlation(), student);
  CHECK_FALSE(term.penalty->has_criterion_term());
  const auto p = term.penalty->clone();
  const int n = static_cast<int>(th.size());
  const int d = static_cast<int>(b.size());
  REQUIRE(p->theta_size() == n);

  const auto size = [&](int J) {
    int s = 1;
    for (int k = 0; k < J; ++k) s = s * (d + k) / (k + 1);
    return s;
  };
  const auto at = [&](int J, int K, const int* idx, const vec& t, const vec& x) {
    vec o(static_cast<std::size_t>(size(J)), 0.0);
    p->set_theta(t.data());
    if (J + K == 0) o[0] = p->value(x.data());
    else if (!p->derivative(J, K, idx, x.data(), o.data())) o.assign(static_cast<std::size_t>(size(J)), 0.0);
    return o;
  };
  const auto tuples = [&](int J) {
    std::vector<std::vector<int>> r;
    if (J == 2) {
      for (int i = 0; i < d; ++i)
        for (int j = 0; j <= i; ++j) r.push_back({j, i});
      return r;
    }
    std::vector<int> t(static_cast<std::size_t>(J), 0);
    while (true) {
      r.push_back(t);
      int i = J - 1;
      while (i >= 0 && t[static_cast<std::size_t>(i)] == d - 1) --i;
      if (i < 0) break;
      ++t[static_cast<std::size_t>(i)];
      for (int k = i + 1; k < J; ++k) t[static_cast<std::size_t>(k)] = t[static_cast<std::size_t>(i)];
    }
    return r;
  };
  const auto diff = [&](auto f) {
    const double h = 2e-3;
    vec a = f(h), b_ = f(-h), c_ = f(2.0 * h), e = f(-2.0 * h);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = (8.0 * (a[i] - b_[i]) - (c_[i] - e[i])) / (12.0 * h);
    return a;
  };
  const auto compare = [&](const vec& a, const vec& e) {
    REQUIRE(a.size() == e.size());
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      CHECK(std::isfinite(a[i]));
      CHECK(std::isfinite(e[i]));
      m = std::fmax(m, std::fabs(a[i] - e[i]) / (1.0 + std::fabs(e[i])));
    }
    return m;
  };

  for (int J = 0; J <= 4; ++J) {
    for (int K = 0; K <= 2 && J + K <= 4; ++K) {
      if (J + K == 0) continue;
      CAPTURE(J);
      CAPTURE(K);
      double worst = 0.0;
      std::vector<std::vector<int>> ks{{}};
      if (K == 1) {
        ks.clear();
        for (int i = 0; i < n; ++i) ks.push_back({i});
      }
      if (K == 2) {
        ks.clear();
        for (int i = 0; i < n; ++i)
          for (int j = i; j < n; ++j) ks.push_back({i, j});
      }
      for (const auto& k : ks) {
        const vec a = at(J, K, k.data(), th, b);
        if (K > 0) {
          const int l = k.back();
          const vec e = diff([&](double h) {
            vec t = th;
            t[static_cast<std::size_t>(l)] += h;
            return at(J, K - 1, k.data(), t, b);
          });
          worst = std::fmax(worst, compare(a, e));
        } else {
          const auto lo = tuples(J - 1);
          const auto hi = tuples(J);
          std::vector<vec> D;
          for (int l = 0; l < d; ++l)
            D.push_back(diff([&](double h) {
              vec x = b;
              x[static_cast<std::size_t>(l)] += h;
              return at(J - 1, 0, nullptr, th, x);
            }));
          vec e;
          for (const auto& t : hi) {
            const std::vector<int> s(t.begin(), t.end() - 1);
            std::size_t q = 0;
            if (J > 1)
              while (lo[q] != s) ++q;
            e.push_back(D[static_cast<std::size_t>(t.back())][q]);
          }
          worst = std::fmax(worst, compare(a, e));
        }
      }
      CHECK(worst <= 5e-8);
    }
  }

  p->set_theta(th.data());
  vec out(static_cast<std::size_t>(p->tensor_size(5)), 0.0);
  CHECK_THROWS_AS(p->derivative(5, 0, nullptr, b.data(), out.data()), std::logic_error);
}

}  // namespace

TEST_CASE("block coupled: two Gaussian laws are the bivariate normal") {
  const double pi = std::acos(-1.0);
  const le::penalty_term term =
      coupled_term({lm::named_distrib("gaussian1").hold("mu", 0.3), lm::named_distrib("gaussian1").hold("mu", -0.2)});
  CHECK(term.theta_source == std::vector<int>{-1, 0, -1, 1, 2});
  REQUIRE(term.theta_value.size() == 5);
  CHECK(term.theta_value[0] == doctest::Approx(0.3));
  CHECK(term.theta_value[2] == doctest::Approx(-0.2));
  CHECK_FALSE(term.penalty->has_criterion_term());

  const auto p = term.penalty->clone();
  const std::vector<double> theta{0.3, 0.7, -0.2, 1.9, 0.8};
  const std::vector<double> b{0.9, -1.4};
  p->set_theta(theta.data());
  const double r = std::tanh(0.8);
  const double z1 = (0.9 - 0.3) / 0.7;
  const double z2 = (-1.4 + 0.2) / 1.9;
  const double expected = std::log(2.0 * pi * 0.7 * 1.9) + 0.5 * std::log(1.0 - r * r) +
                          (z1 * z1 - 2.0 * r * z1 * z2 + z2 * z2) / (2.0 * (1.0 - r * r));
  const double got = p->value(b.data());
  const double error = difference(got, expected);
  print_error("coupled two gaussian1", error);
  CHECK(error <= 1e-13);
}

TEST_CASE("block coupled: without correlation the density is that of separate laws") {
  const double pi = std::acos(-1.0);
  const le::penalty_term term = coupled_term({lm::named_distrib("student_t1"), lm::named_distrib("logistic")});
  CHECK(term.theta_source == std::vector<int>{-1, 0, 1, -1, 2, 3});

  const auto p = term.penalty->clone();
  const std::vector<double> theta{0.0, 0.6, 4.5, 0.0, 0.4, 0.0};
  const std::vector<double> b{2.2, -0.7};
  p->set_theta(theta.data());
  const double nu = 4.5;
  const double t = b[0] / 0.6;
  const double u = b[1] / 0.4;
  const double expected =
      -(std::lgamma((nu + 1.0) / 2.0) - std::lgamma(nu / 2.0) - 0.5 * std::log(nu * pi) - std::log(0.6) -
        (nu + 1.0) / 2.0 * std::log1p(t * t / nu)) +
      u + std::log(0.4) + 2.0 * std::log1p(std::exp(-u));
  const double got = p->value(b.data());
  const double error = difference(got, expected);
  print_error("coupled zero correlation", error);
  CHECK(error <= 1e-13);
}

TEST_CASE("block coupled: the derivatives agree with differences") {
  check_derivatives({lm::named_distrib("student_t1"), lm::named_distrib("gaussian1"), lm::named_distrib("skewnormal")},
                    {0.0, 0.6, 4.5, 0.0, 1.3, 0.0, 0.8, 0.4, 0.4, -0.3, 0.5}, {0.8, -0.7, 0.5});
}

TEST_CASE("block coupled: the derivatives of a Student t copula") {
  check_derivatives({lm::named_distrib("student_t1"), lm::named_distrib("gaussian1")},
                    {0.0, 0.6, 4.5, 0.0, 1.3, 0.4, 5.0}, {0.8, -0.7}, true);
  check_derivatives({lm::named_distrib("logistic"), lm::named_distrib("skewnormal")},
                    {0.0, 0.6, 0.0, 0.8, 0.4, 0.4, 3.0}, {0.8, -0.7}, true);
}

TEST_CASE("block coupled: a correlation held at 0.45 under a Student t copula, by hand") {
  constexpr double rho = 0.45, nu = 5.0, s0 = 0.7, s1 = 1.3, pi = 3.14159265358979323846;
  lm::block_description desc{.laws = {lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1")}, .coordinates = labels(2)};
  desc.score_correlation = lm::ar1_correlation();
  desc.student_coupling = true;
  const lm::block_law_table table = lm::describe_block_law(desc);
  REQUIRE(table.hyperparameters.size() == 4);
  const std::vector<double> natural = {s0, s1, rho, nu};
  const auto terms = lm::make_block_penalty_terms(table, {{0, 1}}, {-1, -1, -1, -1}, natural, {});
  REQUIRE(terms.size() == 1);
  const std::vector<double>& theta = terms[0].theta_value;
  REQUIRE(theta.size() == 6);  // each law with its location
  CHECK(std::fabs(theta[4] - std::atanh(rho)) <= 1e-15);

  const std::vector<double> b = {0.8, -0.7}, sd = {s0, s1};
  double zeta[2], expected = 0.0;
  for (int k = 0; k < 2; ++k) {
    const double z = b[k] / sd[k];
    zeta[k] = lm::effect_quantile("student_t1", 0.0, {1.0, nu}, z);
    expected += 0.5 * z * z + 0.5 * std::log(2.0 * pi) + std::log(sd[k]);  // the law of the effect
    expected += std::lgamma(0.5 * (nu + 1.0)) - std::lgamma(0.5 * nu) - 0.5 * std::log(nu * pi) -
                0.5 * (nu + 1.0) * std::log1p(zeta[k] * zeta[k] / nu);  // that of its score
  }
  const double q = (zeta[0] * zeta[0] - 2.0 * rho * zeta[0] * zeta[1] + zeta[1] * zeta[1]) / (1.0 - rho * rho);
  expected += std::log(2.0 * pi) + 0.5 * std::log(1.0 - rho * rho) + 0.5 * (nu + 2.0) * std::log1p(q / nu);
  const auto p = terms[0].penalty->clone();
  p->set_theta(theta.data());
  CHECK(std::fabs(p->value(b.data()) - expected) <= 1e-12);
}

TEST_CASE("block coupled: the derivatives of every law") {
  struct row {
    std::string law;
    std::vector<double> params;
  };
  const std::vector<row> rows = {
      {"cauchy", {0.0, 0.6}},
      {"gaussian1", {0.0, 0.6}},
      {"gaussian2", {0.0, 0.6}},
      {"gaussian3", {0.0, 1.7}},
      {"gumbel", {0.0, 0.6}},
      {"logistic", {0.0, 0.6}},
      {"pseudohuber", {0.0, 0.6, 1.5}},
      {"skewnormal", {0.0, 0.8, 0.4}},
      {"student_t1", {0.0, 0.6, 4.5}},
      {"student_t2", {0.0, 0.6, 4.5}},
      {"gamma1", {0.0, 0.6}},  // of the exponential of the coefficient
  };
  for (const auto& [law, params] : rows) {
    CAPTURE(law);
    std::vector<double> theta = params;
    theta.push_back(0.0);
    theta.push_back(1.3);
    theta.push_back(0.4);
    lm::distrib_description first = lm::named_distrib(law);
    if (law == "gamma1") first.transformed(lm::log_map());
    check_derivatives({first, lm::named_distrib("gaussian1")}, theta, {0.8, -0.7});
  }
}

TEST_CASE("block coupled: at correlation 0 every derivative is that of the separate laws") {
  struct pair_case {
    std::string law0;
    std::vector<double> th0;
    std::string law1;
    std::vector<double> th1;
  };
  const std::vector<pair_case> pairs = {
      {"student_t1", {0.0, 0.6, 4.5}, "gaussian1", {0.0, 1.3}},
      {"skewnormal", {0.0, 0.8, 0.4}, "logistic", {0.0, 0.6}},
  };
  const std::vector<double> b{0.8, -0.7};

  for (const auto& c : pairs) {
    CAPTURE(c.law0);
    CAPTURE(c.law1);

    const le::penalty_term joined = coupled_term({lm::named_distrib(c.law0), lm::named_distrib(c.law1)});
    const auto p = joined.penalty->clone();
    std::vector<double> th = c.th0;
    th.insert(th.end(), c.th1.begin(), c.th1.end());
    th.push_back(0.0);
    REQUIRE(p->theta_size() == static_cast<int>(th.size()));
    p->set_theta(th.data());

    lm::block_description desc{.laws = {lm::named_distrib(c.law0), lm::named_distrib(c.law1)},
                               .coordinates = labels(2)};
    const lm::block_law_table table = lm::describe_block_law(desc);
    std::vector<int> outer(table.hyperparameters.size());
    std::iota(outer.begin(), outer.end(), 0);
    const std::vector<double> natural(table.hyperparameters.size(), std::numeric_limits<double>::quiet_NaN());
    auto sep_terms = lm::make_block_penalty_terms(table, {{0, 1}}, outer, natural, {});
    REQUIRE(sep_terms.size() == 2);

    const auto s0 = sep_terms[0].penalty->clone();
    const auto s1 = sep_terms[1].penalty->clone();
    // a law alone may be without its location, the first parameter, which is 0
    const int skip[2] = {static_cast<int>(c.th0.size()) - s0->theta_size(), static_cast<int>(c.th1.size()) - s1->theta_size()};
    for (const int k : skip) REQUIRE((k == 0 || k == 1));
    s0->set_theta(c.th0.data() + skip[0]);
    s1->set_theta(c.th1.data() + skip[1]);

    const auto joined_at = [&](int J, int K, const int* idx) {
      std::vector<double> out(static_cast<std::size_t>(J + 1), 0.0);
      if (!p->derivative(J, K, idx, b.data(), out.data())) out.assign(static_cast<std::size_t>(J + 1), 0.0);
      return out;
    };
    const auto sep_at = [&](int k, int J, int K, const int* idx) {
      double out = 0.0;
      auto& s = k == 0 ? s0 : s1;
      if (!s->derivative(J, K, idx, &b[static_cast<std::size_t>(k)], &out)) out = 0.0;
      return out;
    };

    {
      const double got = p->value(b.data());
      const double expected = s0->value(&b[0]) + s1->value(&b[1]);
      CHECK(std::fabs(got - expected) <= 1e-12 * (1.0 + std::fabs(expected)));
    }

    for (int J = 0; J <= 4; ++J) {
      REQUIRE(p->tensor_size(J) == J + 1);
      REQUIRE(s0->tensor_size(J) == 1);
      REQUIRE(s1->tensor_size(J) == 1);
      for (int K = 0; K <= 2 && J + K <= 4; ++K) {
        if (J == 0 && K == 0) continue;
        CAPTURE(J);
        CAPTURE(K);
        if (K == 0) {
          const auto got = joined_at(J, 0, nullptr);
          for (int k = 0; k < 2; ++k) {
            const double expected = sep_at(k, J, 0, nullptr);
            const std::size_t pos = k == 0 ? 0 : static_cast<std::size_t>(J);
            CHECK(std::fabs(got[pos] - expected) <= 1e-12 * (1.0 + std::fabs(expected)));
          }
          for (int m = 1; m < J; ++m) CHECK(std::fabs(got[static_cast<std::size_t>(m)]) <= 1e-12);
        } else {
          for (int k = 0; k < 2; ++k) {
            const int n_k = (k == 0 ? s0 : s1)->theta_size();
            const int shift = skip[k] + (k == 0 ? 0 : static_cast<int>(c.th0.size()));
            std::vector<std::vector<int>> ks;
            if (K == 1) {
              for (int i = 0; i < n_k; ++i) ks.push_back({i});
            } else {
              for (int i = 0; i < n_k; ++i)
                for (int j = i; j < n_k; ++j) ks.push_back({i, j});
            }
            for (const auto& local : ks) {
              std::vector<int> shifted = local;
              for (int& q : shifted) q += shift;
              const auto got = joined_at(J, K, shifted.data());
              const double expected = sep_at(k, J, K, local.data());
              const std::size_t pos = (J == 0 || k == 0) ? 0 : static_cast<std::size_t>(J);
              CHECK(std::fabs(got[pos] - expected) <= 1e-12 * (1.0 + std::fabs(expected)));
              for (int m = 1; m < J; ++m) CHECK(std::fabs(got[static_cast<std::size_t>(m)]) <= 1e-12);
            }
          }
        }
      }
    }
  }
}

TEST_CASE("block coupled: the table") {
  lm::block_description desc{
      .laws = {lm::named_distrib("student_t1"), lm::named_distrib("gaussian1"), lm::named_distrib("skewnormal")},
      .coordinates = labels(3)};
  desc.score_correlation = lm::unstructured_correlation();
  const lm::block_law_table table = lm::describe_block_law(desc);

  std::vector<std::string> names;
  std::vector<int> law_indices;
  for (const auto& h : table.hyperparameters) {
    names.push_back(h.name);
    law_indices.push_back(h.law);
  }
  CHECK(names == std::vector<std::string>{"a.sigma", "a.nu", "b.sigma", "c.sigma", "c.gamma", "correlation[1]",
                                          "correlation[2]", "correlation[3]"});
  CHECK(law_indices == std::vector<int>{0, 0, 1, 2, 2, -1, -1, -1});
  CHECK_FALSE(lm::has_student_coupling(table));

  lm::block_description desc_t = desc;
  desc_t.student_coupling = true;
  const lm::block_law_table table_t = lm::describe_block_law(desc_t);
  CHECK(lm::has_student_coupling(table_t));
  REQUIRE_FALSE(table_t.hyperparameters.empty());
  CHECK(table_t.hyperparameters.back().name == "nu");
  CHECK(table_t.hyperparameters.back().law == -1);

  const std::vector<double> start = lm::block_start_values(table, {1.0, 1.0, 1.0}, {});
  REQUIRE(start.size() == 8);
  CHECK(start[5] == 0.0);
  CHECK(start[6] == 0.0);
  CHECK(start[7] == 0.0);
  check_identity(lm::score_correlation_of_block(table, start), 3, 1e-14);

  lm::block_description two{.laws = {lm::named_distrib("student_t1"), lm::named_distrib("gaussian1")},
                            .coordinates = labels(2)};
  two.score_correlation = lm::unstructured_correlation();
  const lm::block_law_table table2 = lm::describe_block_law(two);
  std::vector<double> free2 = lm::block_start_values(table2, {1.0, 1.0}, {});
  REQUIRE(free2.size() == 4);
  free2[3] = 0.8;
  const std::vector<double> r2 = lm::score_correlation_of_block(table2, free2);
  REQUIRE(r2.size() == 4);
  CHECK(std::fabs(r2[1] - std::tanh(0.8)) <= 1e-14);

  for (const auto& s : {lm::ar1_correlation(), lm::toeplitz_correlation(), lm::compound_symmetry_correlation()}) {
    CAPTURE(s.name);
    lm::block_description d3 = desc;
    d3.score_correlation = s;
    const lm::block_law_table t3 = lm::describe_block_law(d3);
    const std::vector<double> f3 = lm::block_start_values(t3, {1.0, 1.0, 1.0}, {});
    check_identity(lm::score_correlation_of_block(t3, f3), 3, 1e-14);
  }
}

TEST_CASE("block coupled: refusals") {
  lm::block_description kink{
      .laws = {lm::named_distrib("laplace1").hold("sigma", 1.0), lm::named_distrib("gaussian1")},
      .coordinates = labels(2)};
  kink.score_correlation = lm::unstructured_correlation();
  refused(code::unsupported_combination,
          "`laplace1` cannot be joined by a coupling: its density has a kink. Use a smooth law, such as `logistic` or "
          "`student_t1`",
          kink);

  lm::block_description wide;
  for (int k = 0; k < 17; ++k) {
    wide.laws.push_back(lm::named_distrib("gaussian1"));
    wide.coordinates.push_back("x" + std::to_string(k));
  }
  wide.score_correlation = lm::unstructured_correlation();
  refused(code::capacity_exceeded, "a coupling joins at most 16 coordinates, and here there are 17", wide);

  lm::block_description weighted{
      .laws = {lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1")},
      .coordinates = labels(2),
      .weights = {1.0, 2.0}};
  weighted.score_correlation = lm::unstructured_correlation();
  refused(code::unsupported_combination, "weights and a coupling together have no compiled penalty", weighted);

  lm::block_description one{.laws = {lm::named_distrib("gaussian1")}, .coordinates = labels(2)};
  one.score_correlation = lm::unstructured_correlation();
  refused(code::missing_statement, "a coupling joins one law per coordinate, of at least two coordinates", one);

  lm::block_description not_corr{
      .laws = {lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1")}, .coordinates = labels(2)};
  not_corr.score_correlation = lm::diagonal_structure();
  refused(code::not_applicable, "a coupling of coefficients takes a correlation, and `diagonal` is not one", not_corr);

  lm::block_description positive{
      .laws = {lm::named_distrib("gamma1"), lm::named_distrib("gaussian1")}, .coordinates = labels(2)};
  positive.score_correlation = lm::unstructured_correlation();
  refused(code::unsupported_combination,
          "`gamma1` is a law of positive values, and a coefficient takes any value. "
          "On a predictor with the link `log`, give `gamma1` transformed by `log`: the exponential of the "
          "coefficient, which multiplies the parameter, has then the law `gamma1`",
          positive);

  lm::block_description bad_setting{
      .laws = {lm::named_distrib("gaussian1"), lm::named_distrib("gaussian1")}, .coordinates = labels(2)};
  bad_setting.score_correlation = lm::unstructured_correlation();
  bad_setting.correlation_settings["rho"] = lm::hold_value(0.2);
  refused(code::unknown_name, "`gaussian_coupling` has no parameter `rho`; its parameters are `correlation`",
          bad_setting);
}
