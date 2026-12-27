// A censored Gaussian with one truncation window per unit through the inner fit.
// The models, the references and the bounds are in censored_fit.hpp.
#include "censored_fit.hpp"

using namespace censored_fit_test;

namespace {
using censored_distribs = le::distrib_list<cens_gauss>;
}

TEST_CASE("engine censored fit: gaussian1 with windows, value against minus_loglik, gradient and curvature against differences") { objective_case<censored_distribs>(GAUSS); }

TEST_CASE("engine censored fit: gaussian1 with windows, glms fitted by the engine, at a stationary point of minus_loglik") { glm_case<censored_distribs>(GAUSS); }

TEST_CASE("engine censored fit: gaussian1 with windows, glms started without x0") { start_case<censored_distribs>(GAUSS); }

TEST_CASE("engine censored fit: gaussian1 with windows, check_observation_rows accepts the simulated sample") { rows_case(GAUSS); }

// Where the observed information has no factor, observed_else_expected takes the expected one, which a
// censored distrib does not have: the matrix stays the observed one, the event is counted, and the fit from
// that point still reaches the point of the fit from near the truth.
TEST_CASE("engine censored fit: the observed information is kept where it has no factor") {
  const int k = GAUSS;
  const auto s = censored_spec(k, 2000, 0, 1201 + k);
  const auto m = le::build_row_model(s, case_params[k], 16);
  const int N = m.n_coordinates();
  const std::vector<double> far = {6.0, 0.0, 0.0, 0.0};
  le::row_model_objective<censored_distribs, lo::sparse_curvature_matrix> o(m, {}, {}, le::row_curvature::observed_else_expected);
  const auto r = le::fit_inner(o, vec(far), tight()).optimizer;
  const auto counts = o.counts();  // each fit starts its counts again
  const auto rt = le::fit_inner(o, vec(near_truth(k)), tight()).optimizer;
  MESSAGE("expected information not available ", counts.expected_unavailable, " times; iterations ", r.iterations);
  CHECK(counts.expected_unavailable > 0);
  CHECK(counts.expected_fallbacks == 0);
  REQUIRE(lo::optimizer_succeeded(r.status));
  REQUIRE(lo::optimizer_succeeded(rt.status));
  for (int j = 0; j < N; ++j) CHECK(std::abs(r.point(j) - rt.point(j)) <= 1e-9 * (1.0 + std::abs(rt.point(j))));
}

TEST_CASE("engine censored fit: the expected information is refused by every kernel that is called directly") {
  const auto s = censored_spec(GAUSS, 400, 8, 1301 + GAUSS);
  const auto m = le::build_row_model(s, case_params[GAUSS], 7);
  const int N = m.n_coordinates();
  const int I = m.view.information_size;

  std::vector<double> x0 = near_truth(GAUSS);
  x0.resize(static_cast<std::size_t>(N), 0.0);
  Kokkos::View<double*, le::row_model_view::mem> x("x", N);
  auto hx = Kokkos::create_mirror_view(x);
  for (int j = 0; j < N; ++j) hx(j) = x0[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(x, hx);

  Kokkos::View<double*, le::row_model_view::mem> Hi_buf("Hi", I);
  Kokkos::deep_copy(Hi_buf, 0.0);
  const le::outer_information_view Hi = Hi_buf;

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V_buf("V", N, 1);
  Kokkos::deep_copy(V_buf, 0.0);
  const le::outer_matrix_view V = V_buf;

  const auto refusal = [](auto&& f) -> std::string {
    try {
      f();
    } catch (const std::invalid_argument& e) {
      return e.what();
    }
    return {};
  };

  le::row_assembly a;
  {
    const std::string msg = refusal([&] {
      le::assemble_row_model<censored_distribs>(m, x, le::row_quantity::expected_information, a);
    });
    INFO(msg);
    CHECK(msg.find("no expected information") != std::string::npos);
  }

  std::vector<double> out;
  for (int order : {3, 4}) {
    const std::string msg = refusal([&] {
      le::assemble_outer_row_model<censored_distribs>(m, order, x, Hi, V, order == 4 ? 1 : 0, out,
                                                      le::marginal_determinant_information::expected);
    });
    INFO(msg);
    CHECK(msg.find("no expected information") != std::string::npos);
  }

  const cens_gauss law = le::detail_rows::model_instance<cens_gauss>(m);
  {
    le::row_model_view::dview acc("acc", 1 + N + I);
    const std::string msg = refusal([&] {
      le::assemble_rows<cens_gauss, le::row_quantity::expected_information>(m.view, law, x, acc);
    });
    INFO(msg);
    CHECK(msg.find("no expected information") != std::string::npos);
  }
  {
    le::row_model_view::dview acc3("acc3", le::outer_pass_layout{N, 0, I}.size(3));
    const std::string msg = refusal([&] {
      le::assemble_outer_rows<cens_gauss, 3, le::marginal_determinant_information::expected>(m.view, law, x, Hi, V, 0,
                                                                                             acc3);
    });
    INFO(msg);
    CHECK(msg.find("no expected information") != std::string::npos);
  }

  CHECK_NOTHROW(le::assemble_row_model<censored_distribs>(m, x, le::row_quantity::observed_information, a));
  REQUIRE(static_cast<int>(a.information.size()) == I);
  for (double v : a.information) CHECK(std::isfinite(v));
}
