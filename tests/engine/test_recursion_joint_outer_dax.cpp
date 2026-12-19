// Tests for the order-3 and order-4 outer passes and the Laplace marginal criterion of gas_joint
// recursive row models (Student t, nu = 5): mpmath reference (nested and crossed routes), central
// finite differences, K = 1 identity with gas_pq, nested vs crossed and scratch vs stack route
// agreement, and the marginal criterion against central differences on a simulated panel with a random intercept.
// Host code: the kernels are launched by the library's functions.
// This unit: the DAX-shaped models with a scaled joint score (distrib index 2, Student t: dax_distribs).

#include "recursion_joint_outer_common.hpp"

using namespace joint_outer_test;

TEST_CASE("engine: gas_joint with a scaled joint score against mpmath") {
  std::map<std::tuple<std::string, std::string, int, int>, double> ref;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_joint_scaled.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = detail::split_csv(line);
      ref[{c[1], c[2], std::stoi(c[3]), std::stoi(c[4])}] = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
    }
  }
  auto rel = [](double got, double r) { return std::fabs(got - r) / std::max(1.0, std::fabs(r)); };
  for (const std::string dstr : {"1", "0.5"}) {
    const double scaled_reference_bound = dstr == "1" ? scaled_reference_bound_one : scaled_reference_bound_half;
    for (const bool crossed : {false, true}) {
      const le::row_model m = le::build_row_model(dax_reference_spec(std::stod(dstr), crossed), 3, 16);
      CHECK(m.rec.crossed == crossed);
      const int N = m.n_coordinates();
      REQUIRE(N == 11);
      std::vector<double> x0(11), w1(11), w2(11), v1(11), v2(11);
      for (int c = 0; c < N; ++c) {
        x0[static_cast<std::size_t>(c)] = ref.at({"-", "x0", c, 0});
        w1[static_cast<std::size_t>(c)] = ref.at({"-", "w1", c, 0});
        w2[static_cast<std::size_t>(c)] = ref.at({"-", "w2", c, 0});
        v1[static_cast<std::size_t>(c)] = ref.at({"-", "v1", c, 0});
        v2[static_cast<std::size_t>(c)] = ref.at({"-", "v2", c, 0});
      }
      const auto va = run_list<dax_distribs>(m, x0, le::row_quantity::value);
      const auto ga = run_list<dax_distribs>(m, x0, le::row_quantity::gradient);
      const auto Ha = run_list<dax_distribs>(m, x0, le::row_quantity::observed_information);
      const std::vector<double> Hd = dense_information(m, Ha);
      double wF = rel(va.value, ref.at({dstr, "F", 0, 0})), wg = 0.0, wH = 0.0;
      for (int c = 0; c < N; ++c) wg = std::max(wg, rel(ga.gradient[static_cast<std::size_t>(c)], ref.at({dstr, "g", c, 0})));
      for (int r = 0; r < N; ++r)
        for (int c = 0; c <= r; ++c)
          wH = std::max(wH, rel(Hd[static_cast<std::size_t>(r * N + c)], ref.at({dstr, "H", r, c})));
      CHECK(wF <= scaled_reference_bound);
      CHECK(wg <= scaled_reference_bound);
      CHECK(wH <= scaled_reference_bound);

      const std::vector<double> W_dense = dense_outer_w(w1, w2);
      const le::outer_pass_layout lo{N, 2, m.view.information_size};
      const std::vector<double> out = run_outer_order4<dax_distribs>(m, x0, W_dense, {v1, v2});
      double wt = 0.0, wT = 0.0, wTT = 0.0, wq = 0.0;
      for (int c = 0; c < N; ++c) wt = std::max(wt, rel(out[static_cast<std::size_t>(lo.tau() + c)], ref.at({dstr, "tau", c, 0})));
      const int n_pos = static_cast<int>(m.information_row.size());
      for (int a = 0; a < 2; ++a)
        for (int q = 0; q < n_pos; ++q) {
          const int row = m.information_row[static_cast<std::size_t>(q)];
          const int col = m.information_column[static_cast<std::size_t>(q)];
          wT = std::max(wT, rel(out[static_cast<std::size_t>(lo.third_direction(a) + q)], ref.at({dstr, "T", a, row * N + col})));
        }
      for (int ab = 0; ab < 3; ++ab) {
        for (int c = 0; c < N; ++c)
          wTT = std::max(wTT, rel(out[static_cast<std::size_t>(lo.third_pair(ab) + c)], ref.at({dstr, "TT", ab, c})));
        wq = std::max(wq, rel(out[static_cast<std::size_t>(lo.fourth_pair(ab))], ref.at({dstr, "q", ab, 0})));
      }
      CHECK(wt <= scaled_reference_bound);
      CHECK(wT <= scaled_reference_bound);
      CHECK(wTT <= scaled_reference_bound);
      CHECK(wq <= scaled_reference_bound);
      MESSAGE("dax d=", dstr, std::string(crossed ? " crossed" : " nested"), ": F=", wF, ", g=", wg, ", H=", wH, ", tau=", wt,
              ", T=", wT, ", TT=", wTT, ", q=", wq);
    }
  }
}

TEST_CASE("engine: gas_joint with a scaled joint score, outer passes and criterion against differences") {
  const std::vector<double> x0 = {0.3, -0.4, -0.2, 0.25, 1.8, 0.1, 0.5, 0.1, 0.4, 0.05, 0.03};
  for (const double d : {1.0, 0.5}) {
    const le::row_model m = le::build_row_model(dax_reference_spec(d), 3, 16);
    check_joint_outer_differences<dax_distribs>("dax d=" + std::to_string(d), m, x0);
  }
  // criterion at d = 0.5 on a 6 x 40 panel with a random intercept on eta_0, from near the inner mode: on the
  // 2 x 5 data and on smaller panels (3 x 8, 4 x 10) the inner Newton fit fails at d = 0.5 and 1 (log nu runs
  // off), and on this panel it fails at d = 1
  const le::row_model_spec s = dax_reference_spec(0.5, false, true, "engine_recursive_joint_scaled_data.csv");
  const le::row_model mg = le::build_row_model(s, 3, 16);
  const std::vector<double> xg = {0.320, -0.432, -0.080, -0.053, 9.436, -0.0097, 0.443, 1.145, 0.966,
                                  -0.066, 1.347,  0.242,  -0.182, -0.088, 0.053,   -0.122, 0.096};
  REQUIRE(mg.n_coordinates() == static_cast<int>(xg.size()));
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  check_recursion_differences<dax_distribs>("dax d=0.5 criterion", mg, pen, hyper, {}, xg, {std::log(0.4)});
}
