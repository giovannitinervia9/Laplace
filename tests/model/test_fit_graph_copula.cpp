// Fits of Gaussian and Student t copulas with graph structures on the correlation and its inverse.
#include "fit_vector_common.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace fit_vector_test;
using pairs = std::vector<std::pair<int, int>>;

const matrix factor = {1.0, 0.0, 0.0, 0.5, 0.8, 0.0, 0.4, 0.3, 0.9};
const pairs full = {{1, 2}, {1, 3}, {2, 3}};
const pairs chain = {{1, 2}, {2, 3}};

lm::structure_description inverse(pairs p) {
  return lm::correlation_inverse_structure(lm::graph_correlation(std::move(p)));
}

lm::data_table copula_data(bool heavy) {
  const vector_data v = sample(400, factor, 3, 107, heavy);
  const auto n = static_cast<std::size_t>(v.n);
  numbers a(n), b(n), c(n);
  for (std::size_t i = 0; i < n; ++i) {
    a[i] = v.y[3 * i + 0];
    b[i] = std::exp(0.3 * v.y[3 * i + 1]);
    c[i] = v.y[3 * i + 2];
  }
  lm::data_table table;
  table.add_column("a", std::move(a));
  table.add_column("b", std::move(b));
  table.add_column("c", std::move(c));
  return table;
}

lm::fitted_model fit_of(const lm::data_table& table, lm::coupling_description coupling) {
  const lm::distrib_description g = lm::named_distrib("gaussian1");
  const lm::distrib_description h = lm::named_distrib("gamma1");
  lm::model_description m;
  m.response({"a", "b", "c"}, lm::copula_distrib({g, h, g}, std::move(coupling)));
  lm::fitted_model f = lm::fit(m, table, {.method = lm::fit_method::penalized_likelihood});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  return f;
}

}  // namespace

TEST_CASE("a full graph and its inverse are one model") {
  const auto check_pair = [](const std::string& label, const lm::fitted_model& g, const lm::fitted_model& inv) {
    check_close(label + ": log-likelihood", g.conditional_log_likelihood(), inv.conditional_log_likelihood(), 1e-14);
    const lm::result_table cg = g.correlation_table();
    const lm::result_table ci = inv.correlation_table();
    REQUIRE(cg.row_count() == 3);
    REQUIRE(ci.row_count() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
      const std::string idx = std::to_string(i);
      check_close(label + ": correlation " + idx, cg.numbers("estimate")[i], ci.numbers("estimate")[i], 1e-9);
      check_close(label + ": standard error " + idx, cg.numbers("standard_error")[i], ci.numbers("standard_error")[i],
                  1e-10);
    }
  };

  const lm::data_table light = copula_data(false);
  check_pair("gaussian coupling", fit_of(light, lm::gaussian_coupling(lm::graph_correlation(full))),
             fit_of(light, lm::gaussian_coupling(inverse(full))));

  const lm::data_table heavy = copula_data(true);
  check_pair("student coupling", fit_of(heavy, lm::student_coupling(lm::graph_correlation(full))),
             fit_of(heavy, lm::student_coupling(inverse(full))));
}

TEST_CASE("a pair that is not in the graph") {
  const auto check_missing = [](const lm::fitted_model& f) {
    const lm::result_table c = f.correlation_table();
    REQUIRE(c.row_count() == 3);
    const numbers& estimate = c.numbers("estimate");
    const numbers& error = c.numbers("standard_error");
    const labels& state = c.text("state");

    CHECK(estimate[1] == 0.0);
    CHECK(state[1] == "held");
    CHECK(std::isnan(error[1]));

    for (const std::size_t i : {std::size_t{0}, std::size_t{2}}) {
      CHECK(state[i] == "estimated");
      CHECK(std::isfinite(error[i]));
      CHECK(error[i] > 0.0);
    }
  };

  check_missing(fit_of(copula_data(false), lm::gaussian_coupling(lm::graph_correlation(chain))));
  check_missing(fit_of(copula_data(true), lm::student_coupling(lm::graph_correlation(chain))));
}

TEST_CASE("zeros in the inverse") {
  const auto check_chain = [](const lm::fitted_model& f) {
    const lm::result_table c = f.correlation_table();
    REQUIRE(c.row_count() == 3);
    const numbers& estimate = c.numbers("estimate");
    const numbers& error = c.numbers("standard_error");
    const labels& state = c.text("state");

    const double rab = estimate[0];
    const double rac = estimate[1];
    const double rbc = estimate[2];
    CHECK(std::fabs(rac - rab * rbc) <= 1e-14);

    const matrix R = {1.0, rab, rac, rab, 1.0, rbc, rac, rbc, 1.0};
    const matrix inv_r = invert(R, 3).inverse;
    CHECK(std::fabs(inv_r[2]) < 1e-13);

    CHECK(state[1] == "estimated");
    CHECK(std::isfinite(error[1]));
    CHECK(error[1] > 0.0);
  };

  check_chain(fit_of(copula_data(false), lm::gaussian_coupling(inverse(chain))));
  check_chain(fit_of(copula_data(true), lm::student_coupling(inverse(chain))));
}

TEST_CASE("Gaussian margins give the Gaussian law") {
  const vector_data v = sample(400, factor, 3, 106);
  matrix V = v.covariance;
  V[2] = V[6] = V[1] * V[5] / V[4];

  const lm::distrib_description g = lm::named_distrib("gaussian1");
  const lm::fitted_model f = fitted(v, lm::copula_distrib({g, g, g}, lm::gaussian_coupling(inverse(chain))));
  check_close("Gaussian margins chain log-likelihood", f.conditional_log_likelihood(), gaussian_maximum(v, V),
              value_bound);
}
