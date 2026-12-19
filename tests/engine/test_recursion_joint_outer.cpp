// Tests for the order-3 and order-4 outer passes and the Laplace marginal criterion of gas_joint
// recursive row models (Student t, nu = 5): mpmath reference (nested and crossed routes), central
// finite differences, K = 1 identity with gas_pq, nested vs crossed and scratch vs stack route
// agreement, and the marginal criterion against central differences on a simulated panel with a random intercept.
// Host code: the kernels are launched by the library's functions.
// The criterion case is in test_recursion_joint_outer_criterion.cpp and the DAX cases in
// test_recursion_joint_outer_dax.cpp; the models of this unit name distrib index 0 only (recursive_distribs).

#include "recursion_joint_outer_common.hpp"

using namespace joint_outer_test;

TEST_CASE("engine: gas_joint outer passes against mpmath") {
  std::map<std::tuple<std::string, std::string, int>, double> ref_vec;
  std::map<std::tuple<std::string, std::string, int>, double> ref_tau;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_T;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_TT;
  std::map<std::tuple<std::string, std::string, int>, double> ref_q;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_joint_outer.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = detail::split_csv(line);
      const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
      const int i = std::stoi(c[3]);
      const int j = std::stoi(c[4]);
      if (c[2] == "tau") ref_tau[{c[0], c[1], i}] = v;
      else if (c[2] == "T") ref_T[{c[0], c[1], i, j}] = v;
      else if (c[2] == "TT") ref_TT[{c[0], c[1], i, j}] = v;
      else if (c[2] == "q") ref_q[{c[0], c[1], i}] = v;
      else ref_vec[{c[0], c[2], i}] = v;
    }
  }

  const x0_csv joint_x0 = read_x0_csv("engine_recursive_joint.csv");
  const std::string dstr("0");

  for (const char* model : {"j1_cross_stationary", "j3_driver_given", "j5_cross_persistence"}) {
    const std::string mname(model);
    for (const bool crossed : {false, true}) {
      const std::string rlabel = crossed ? "crossed" : "nested";
      const le::row_model_spec s = joint_reference_spec(mname, crossed);
      const le::row_model m = le::build_row_model(s, 2, 16);
      CHECK(m.rec.crossed == crossed);
      const int N = m.n_coordinates();

      std::vector<double> x0(static_cast<std::size_t>(N));
      std::vector<double> w1(static_cast<std::size_t>(N)), w2(static_cast<std::size_t>(N));
      std::vector<double> v1(static_cast<std::size_t>(N)), v2(static_cast<std::size_t>(N));
      for (int c = 0; c < N; ++c) {
        x0[static_cast<std::size_t>(c)] = joint_x0.x0.at({mname, c});
        w1[static_cast<std::size_t>(c)] = ref_vec.at({mname, "w1", c});
        w2[static_cast<std::size_t>(c)] = ref_vec.at({mname, "w2", c});
        v1[static_cast<std::size_t>(c)] = ref_vec.at({mname, "v1", c});
        v2[static_cast<std::size_t>(c)] = ref_vec.at({mname, "v2", c});
      }
      const std::vector<double> W_dense = dense_outer_w(w1, w2);
      const std::vector<std::vector<double>> dirs = {v1, v2};

      const le::outer_pass_layout lo{N, 2, m.view.information_size};
      const std::vector<double> tau3 = run_outer_tau<recursive_distribs>(m, x0, W_dense);
      REQUIRE(static_cast<int>(tau3.size()) == N);
      const std::vector<double> out = run_outer_order4<recursive_distribs>(m, x0, W_dense, dirs);
      REQUIRE(static_cast<int>(out.size()) == lo.size(4));

      double worst_tau3 = 0.0, worst_tau4 = 0.0;
      for (int c = 0; c < N; ++c) {
        const double r = ref_tau.at({mname, dstr, c});
        const double g3 = tau3[static_cast<std::size_t>(c)];
        const double g4 = out[static_cast<std::size_t>(lo.tau() + c)];
        CHECK(g3 == g4);
        const double rel3 = std::fabs(g3 - r) / std::max(1.0, std::fabs(r));
        const double rel4 = std::fabs(g4 - r) / std::max(1.0, std::fabs(r));
        worst_tau3 = std::max(worst_tau3, rel3);
        worst_tau4 = std::max(worst_tau4, rel4);
        CHECK(rel3 <= outer_reference_bound);
        CHECK(rel4 <= outer_reference_bound);
      }

      double worst_T = 0.0;
      const int n_pos = static_cast<int>(m.information_row.size());
      for (int a = 0; a < 2; ++a) {
        const int td = lo.third_direction(a);
        for (int q = 0; q < n_pos; ++q) {
          const int row = m.information_row[static_cast<std::size_t>(q)];
          const int col = m.information_column[static_cast<std::size_t>(q)];
          const double r = ref_T.at({mname, dstr, a, row * N + col});
          const double got = out[static_cast<std::size_t>(td + q)];
          const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
          worst_T = std::max(worst_T, rel);
          CHECK(rel <= outer_reference_bound);
        }
      }

      double worst_TT = 0.0;
      for (int ab = 0; ab < 3; ++ab) {
        const int tp = lo.third_pair(ab);
        for (int c = 0; c < N; ++c) {
          const double r = ref_TT.at({mname, dstr, ab, c});
          const double got = out[static_cast<std::size_t>(tp + c)];
          const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
          worst_TT = std::max(worst_TT, rel);
          CHECK(rel <= outer_reference_bound);
        }
      }

      double worst_q = 0.0;
      for (int ab = 0; ab < 3; ++ab) {
        const double r = ref_q.at({mname, dstr, ab});
        const double got = out[static_cast<std::size_t>(lo.fourth_pair(ab))];
        const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
        worst_q = std::max(worst_q, rel);
        CHECK(rel <= outer_reference_bound);
      }

      MESSAGE(mname, " d=", dstr, " ", rlabel, ": tau3=", worst_tau3, ", tau4=", worst_tau4, ", T=", worst_T,
              ", TT=", worst_TT, ", q=", worst_q);
    }
  }
}

TEST_CASE("engine: gas_joint outer passes against differences" * doctest::test_suite("slow")) {
  for (const int shape : {0, 1}) {
    std::vector<double> truth;
    const le::row_model_spec s_base = joint_simulated_spec(6, 40, shape, 7, &truth);
    for (const bool crossed : {false, true}) {
      le::row_model_spec s = s_base;
      s.reduction.recursion.force_union = crossed;
      const le::row_model m = le::build_row_model(s, 2, 16);
      CHECK(m.rec.crossed == crossed);
      const std::string label =
          "gas_joint(shape=" + std::to_string(shape) + ") " + std::string(crossed ? "crossed" : "nested");
      check_joint_outer_differences<recursive_distribs>(label, m, truth);
    }
  }
}

TEST_CASE("engine: gas_joint with K = 1 outer passes equal gas_pq") {
  const x0_csv gaspq_x0 = read_x0_csv("engine_recursive_gaspq.csv");
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}};

  for (const char* model : {"p2q1_free", "p2q2_shared_level"}) {
    const std::string mname(model);
    for (const auto& dc : d_cases) {
      const std::string dstr(dc.first);
      const double dval = dc.second;
      const le::row_model_spec s_pq = gaspq_reference_spec(mname, dval);
      le::row_model_spec s_jt = s_pq;
      const int p = s_pq.reduction.recursion.score_lags;
      const int q = s_pq.reduction.recursion.state_lags;
      s_jt.reduction.recursion.step = 2;
      s_jt.reduction.recursion.score_lags = 1;
      s_jt.reduction.recursion.state_lags = 1;
      s_jt.reduction.recursion.step_slot.clear();
      s_jt.reduction.recursion.filtered_predictors = {s_pq.reduction.recursion.state_predictor};
      s_jt.reduction.recursion.driver_predictors.clear();
      s_jt.reduction.recursion.terms.clear();
      for (int i = 0; i < p; ++i) {
        s_jt.reduction.recursion.terms.push_back(
            {0, le::row_recursion_source::score, 0, i + 1,
             s_pq.reduction.recursion.step_slot[static_cast<std::size_t>(i)]});
      }
      for (int j = 0; j < q; ++j) {
        s_jt.reduction.recursion.terms.push_back(
            {0, le::row_recursion_source::level, 0, j + 1,
             s_pq.reduction.recursion.step_slot[static_cast<std::size_t>(p + j)]});
      }
      if (s_pq.reduction.recursion.level_slot >= 0) {
        s_jt.reduction.recursion.level_slots = {s_pq.reduction.recursion.level_slot};
      }
      s_jt.reduction.recursion.level_slot = -1;
      if (s_pq.reduction.recursion.start == le::row_recursion_start::free) {
        s_jt.reduction.recursion.start_slots = {s_pq.reduction.recursion.start_slot};
      }
      s_jt.reduction.recursion.start_slot = -1;

      const le::row_model m_pq = le::build_row_model(s_pq, 2, 16);
      const le::row_model m_jt = le::build_row_model(s_jt, 2, 16);
      const int N = m_pq.n_coordinates();
      REQUIRE(m_jt.n_coordinates() == N);
      REQUIRE(m_jt.information_row == m_pq.information_row);
      REQUIRE(m_jt.information_column == m_pq.information_column);

      std::vector<double> x0(static_cast<std::size_t>(N));
      for (int c = 0; c < N; ++c) x0[static_cast<std::size_t>(c)] = gaspq_x0.x0.at({mname, c});
      std::vector<double> w1, w2, v1, v2;
      make_w_vectors(N, w1, w2);
      make_v_vectors(N, v1, v2);
      const std::vector<double> W_dense = dense_outer_w(w1, w2);
      const std::vector<std::vector<double>> dirs = {v1, v2};

      const std::vector<double> tau_pq = run_outer_tau<recursive_distribs>(m_pq, x0, W_dense);
      const std::vector<double> tau_jt = run_outer_tau<recursive_distribs>(m_jt, x0, W_dense);
      REQUIRE(tau_jt.size() == tau_pq.size());
      double worst3 = 0.0;
      for (std::size_t i = 0; i < tau_pq.size(); ++i) {
        const double rel = std::fabs(tau_jt[i] - tau_pq[i]) / std::max(1.0, std::fabs(tau_pq[i]));
        worst3 = std::max(worst3, rel);
        CHECK(rel <= identity_bound);
      }

      const std::vector<double> out_pq = run_outer_order4<recursive_distribs>(m_pq, x0, W_dense, dirs);
      const std::vector<double> out_jt = run_outer_order4<recursive_distribs>(m_jt, x0, W_dense, dirs);
      REQUIRE(out_jt.size() == out_pq.size());
      double worst4 = 0.0;
      for (std::size_t i = 0; i < out_pq.size(); ++i) {
        const double rel = std::fabs(out_jt[i] - out_pq[i]) / std::max(1.0, std::fabs(out_pq[i]));
        worst4 = std::max(worst4, rel);
        CHECK(rel <= identity_bound);
      }

      MESSAGE("gas_joint(K=1) vs gas_pq outer ", mname, " d=", dstr, ": order3=", worst3, ", order4=", worst4);
    }
  }
}

TEST_CASE("engine: gas_joint outer nested and crossed routes agree, scratch equals stack") {
  for (const int shape : {0, 1}) {
    std::vector<double> truth;
    const le::row_model_spec s_nested = joint_simulated_spec(6, 40, shape, 7, &truth);
    le::row_model_spec s_crossed = s_nested;
    s_crossed.reduction.recursion.force_union = true;

    const le::row_model m_nested = le::build_row_model(s_nested, 2, 16);
    const le::row_model m_crossed = le::build_row_model(s_crossed, 2, 16);
    CHECK(!m_nested.rec.crossed);
    CHECK(m_crossed.rec.crossed);
    REQUIRE(m_nested.view.information_size == m_crossed.view.information_size);

    const int N = m_nested.n_coordinates();
    const int n_pos = m_nested.view.information_size;
    std::map<std::pair<int, int>, int> crossed_pos;
    for (int q = 0; q < n_pos; ++q)
      crossed_pos[{m_crossed.information_row[static_cast<std::size_t>(q)],
                   m_crossed.information_column[static_cast<std::size_t>(q)]}] = q;
    std::vector<int> nested_to_crossed(static_cast<std::size_t>(n_pos));
    for (int q = 0; q < n_pos; ++q) {
      const auto it = crossed_pos.find({m_nested.information_row[static_cast<std::size_t>(q)],
                                        m_nested.information_column[static_cast<std::size_t>(q)]});
      REQUIRE(it != crossed_pos.end());
      nested_to_crossed[static_cast<std::size_t>(q)] = it->second;
    }

    const std::vector<double> x = perturbed_point(truth);
    std::vector<double> w1, w2, v1, v2;
    make_w_vectors(N, w1, w2);
    make_v_vectors(N, v1, v2);
    const std::vector<double> W_dense = dense_outer_w(w1, w2);
    const std::vector<std::vector<double>> dirs = {v1, v2};

    const std::vector<double> stack_nested = run_outer_order4<recursive_distribs>(m_nested, x, W_dense, dirs);
    if constexpr (on_host) {
      CHECK(m_nested.view.outer_route_taken == le::row_accumulator_route::stack);
    } else {
      MESSAGE(std::string("m_nested order 4 normal route="), static_cast<int>(m_nested.view.outer_route_taken));
    }

    const std::vector<double> stack_crossed = run_outer_order4<recursive_distribs>(m_crossed, x, W_dense, dirs);
    if constexpr (on_host) {
      CHECK(m_crossed.view.outer_route_taken == le::row_accumulator_route::stack);
    } else {
      MESSAGE(std::string("m_crossed order 4 normal route="), static_cast<int>(m_crossed.view.outer_route_taken));
    }

    const le::outer_pass_layout lo{N, 2, n_pos};
    REQUIRE(static_cast<int>(stack_nested.size()) == lo.size(4));
    REQUIRE(static_cast<int>(stack_crossed.size()) == lo.size(4));
    double worst_route = 0.0;
    auto check_pair = [&](double vn, double vc) {
      const double rel = std::fabs(vc - vn) / std::max(1.0, std::fabs(vn));
      worst_route = std::max(worst_route, rel);
      CHECK(rel <= route_bound);
    };
    for (int c = 0; c < N; ++c)
      check_pair(stack_nested[static_cast<std::size_t>(lo.tau() + c)],
                 stack_crossed[static_cast<std::size_t>(lo.tau() + c)]);
    for (int a = 0; a < 2; ++a) {
      const int td = lo.third_direction(a);
      for (int q = 0; q < n_pos; ++q)
        check_pair(stack_nested[static_cast<std::size_t>(td + q)],
                   stack_crossed[static_cast<std::size_t>(td + nested_to_crossed[static_cast<std::size_t>(q)])]);
    }
    for (int ab = 0; ab < 3; ++ab) {
      const int tp = lo.third_pair(ab);
      for (int c = 0; c < N; ++c)
        check_pair(stack_nested[static_cast<std::size_t>(tp + c)],
                   stack_crossed[static_cast<std::size_t>(tp + c)]);
      check_pair(stack_nested[static_cast<std::size_t>(lo.fourth_pair(ab))],
                 stack_crossed[static_cast<std::size_t>(lo.fourth_pair(ab))]);
    }

    std::vector<double> scratch_nested, scratch_crossed;
    {
      forced_scratch_guard guard;
      scratch_nested = run_outer_order4<recursive_distribs>(m_nested, x, W_dense, dirs);
      CHECK(m_nested.view.outer_route_taken == le::row_accumulator_route::scratch);
      scratch_crossed = run_outer_order4<recursive_distribs>(m_crossed, x, W_dense, dirs);
      CHECK(m_crossed.view.outer_route_taken == le::row_accumulator_route::scratch);
    }

    REQUIRE(scratch_nested.size() == stack_nested.size());
    REQUIRE(scratch_crossed.size() == stack_crossed.size());
    double worst_scratch_nested = 0.0, worst_scratch_crossed = 0.0;
    for (std::size_t i = 0; i < stack_nested.size(); ++i) {
      // not ==: the outer passes add through a ScatterView, whose thread reduction order differs between RangePolicy
      // (stack) and TeamPolicy (scratch)
      const double rn = std::fabs(scratch_nested[i] - stack_nested[i]) / std::max(1.0, std::fabs(stack_nested[i]));
      const double rc = std::fabs(scratch_crossed[i] - stack_crossed[i]) / std::max(1.0, std::fabs(stack_crossed[i]));
      worst_scratch_nested = std::max(worst_scratch_nested, rn);
      worst_scratch_crossed = std::max(worst_scratch_crossed, rc);
      CHECK(rn <= route_bound);
      CHECK(rc <= route_bound);
    }
    MESSAGE("gas_joint outer (shape=", shape, ") nested vs crossed max rel: ", worst_route,
            ", scratch vs stack nested: ", worst_scratch_nested, ", crossed: ", worst_scratch_crossed);
  }
}
