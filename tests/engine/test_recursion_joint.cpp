// Tests for the gas_joint multi-level score-driven recursive step (Student t, nu = 5, and negbin2):
// mpmath reference (F, g, H on nested and crossed routes), central finite differences and host twin,
// inner fit from row_model_start_values, K = 1 identity with gas_pq, zero cross loadings identity,
// constant covariate vs level identity, nested vs crossed route agreement, scratch vs stack route equality,
// level paths against recursion_path, and build/outer refusals.
// Host code: the kernels are launched by the library's functions.
// The cases whose models name distrib index 0 only are in test_recursion_joint_fit.cpp; this unit runs the
// reference models, which also name negbin2 (joint_inner_distribs).

#include "recursion_joint_common.hpp"

using namespace joint_test;

TEST_CASE("engine: gas_joint against mpmath") {
  const reference_csv ref = read_reference_csv("engine_recursive_joint.csv");
  const std::string dstr("0");
  struct case_t {
    const char* name;
    bool test_crossed;
  };
  const case_t cases[] = {
      {"j1_cross_stationary", true}, {"j2_lags_free_level", true},   {"j3_driver_given", false},
      {"j4_exog_free", true},        {"j5_cross_persistence", false}, {"j6_negbin2", false},
  };

  for (const auto& cs : cases) {
    const std::string mname(cs.name);
    const int n_routes = cs.test_crossed ? 2 : 1;
    for (int r_idx = 0; r_idx < n_routes; ++r_idx) {
      const bool crossed = r_idx == 1;
      const std::string rlabel = crossed ? "crossed" : "nested";
      const le::row_model_spec s = joint_reference_spec(mname, crossed);
      const le::row_model m = le::build_row_model(s, 2, 16);
      CHECK(m.rec.crossed == crossed);
      const int N = m.n_coordinates();
      const std::vector<double> x0 = read_x0(ref, mname, N);

      const auto v_asm = run_joint<joint_inner_distribs>(m, x0, le::row_quantity::value);
      const auto g_asm = run_joint<joint_inner_distribs>(m, x0, le::row_quantity::gradient);
      const auto H_asm = run_joint<joint_inner_distribs>(m, x0, le::row_quantity::observed_information);
      const std::vector<double> H_dense = dense_information(m, H_asm);

      const double rF = ref.F.at({mname, dstr});
      const double err_F = std::fabs(v_asm.value - rF) / std::max(1.0, std::fabs(rF));
      CHECK(err_F <= reference_bound);

      double err_g = 0.0;
      for (int c = 0; c < N; ++c) {
        const double r = ref.g.at({mname, dstr, c});
        err_g =
            std::max(err_g, std::fabs(g_asm.gradient[static_cast<std::size_t>(c)] - r) / std::max(1.0, std::fabs(r)));
      }
      CHECK(err_g <= reference_bound);

      double err_H = 0.0;
      for (int row = 0; row < N; ++row) {
        for (int col = 0; col <= row; ++col) {
          const double r = ref.H.at({mname, dstr, row, col});
          const double got = H_dense[static_cast<std::size_t>(row) * N + col];
          err_H = std::max(err_H, std::fabs(got - r) / std::max(1.0, std::fabs(r)));
        }
      }
      CHECK(err_H <= reference_bound);

      MESSAGE(mname, " ", rlabel, ": F=", err_F, ", g=", err_g, ", H=", err_H);
    }
  }
}

TEST_CASE("engine: gas_joint zero cross loadings") {
  const reference_csv ref = read_reference_csv("engine_recursive_joint.csv");
  const le::row_model_spec s_full = joint_reference_spec("j1_cross_stationary");
  le::row_model_spec s_red = s_full;
  s_red.n_global = 8;
  s_red.reduction.recursion.terms.pop_back();  // drop e5
  s_red.reduction.recursion.terms.pop_back();  // drop e4

  const le::row_model m_full = le::build_row_model(s_full, 2, 16);
  const le::row_model m_red = le::build_row_model(s_red, 2, 16);

  std::vector<double> x_full = read_x0(ref, "j1_cross_stationary", m_full.n_coordinates());
  x_full[8] = 0.0;
  x_full[9] = 0.0;
  const std::vector<double> x_red(x_full.begin(), x_full.begin() + 8);

  const auto v_full = run_joint<joint_inner_distribs>(m_full, x_full, le::row_quantity::value);
  const auto v_red = run_joint<joint_inner_distribs>(m_red, x_red, le::row_quantity::value);
  CHECK(v_full.value == v_red.value);

  const auto g_full = run_joint<joint_inner_distribs>(m_full, x_full, le::row_quantity::gradient);
  const auto g_red = run_joint<joint_inner_distribs>(m_red, x_red, le::row_quantity::gradient);
  for (int c = 0; c < 8; ++c) {
    CHECK(g_full.gradient[static_cast<std::size_t>(c)] == g_red.gradient[static_cast<std::size_t>(c)]);
  }
}

TEST_CASE("engine: gas_joint constant covariate equals a level") {
  const reference_csv ref = read_reference_csv("engine_recursive_joint.csv");
  const le::row_model_spec s_lev = joint_reference_spec("j2_lags_free_level");
  le::row_model_spec s_exog = s_lev;
  const int omega0_slot = s_exog.reduction.recursion.level_slots[0];
  s_exog.reduction.recursion.level_slots[0] = -1;
  s_exog.reduction.recursion.n_exog = 1;
  s_exog.reduction.recursion.exog.assign(s_exog.y.size(), 1.0);
  s_exog.reduction.recursion.exog_terms = {{0, 0, omega0_slot}};

  const le::row_model m_lev = le::build_row_model(s_lev, 2, 16);
  const le::row_model m_exog = le::build_row_model(s_exog, 2, 16);
  const int N = m_lev.n_coordinates();
  REQUIRE(m_exog.n_coordinates() == N);
  const std::vector<double> x0 = read_x0(ref, "j2_lags_free_level", N);

  const auto v_lev = run_joint<joint_inner_distribs>(m_lev, x0, le::row_quantity::value);
  const auto v_exog = run_joint<joint_inner_distribs>(m_exog, x0, le::row_quantity::value);
  CHECK(v_exog.value == v_lev.value);

  const auto g_lev = run_joint<joint_inner_distribs>(m_lev, x0, le::row_quantity::gradient);
  const auto g_exog = run_joint<joint_inner_distribs>(m_exog, x0, le::row_quantity::gradient);
  REQUIRE(g_exog.gradient.size() == g_lev.gradient.size());
  for (std::size_t i = 0; i < g_lev.gradient.size(); ++i) CHECK(g_exog.gradient[i] == g_lev.gradient[i]);

  const auto ho_lev = dense_information(m_lev, run_joint<joint_inner_distribs>(m_lev, x0, le::row_quantity::observed_information));
  const auto ho_exog = dense_information(m_exog, run_joint<joint_inner_distribs>(m_exog, x0, le::row_quantity::observed_information));
  REQUIRE(ho_exog.size() == ho_lev.size());
  for (std::size_t i = 0; i < ho_lev.size(); ++i) CHECK(ho_exog[i] == ho_lev[i]);

  const auto he_lev = dense_information(m_lev, run_joint<joint_inner_distribs>(m_lev, x0, le::row_quantity::expected_information));
  const auto he_exog = dense_information(m_exog, run_joint<joint_inner_distribs>(m_exog, x0, le::row_quantity::expected_information));
  REQUIRE(he_exog.size() == he_lev.size());
  for (std::size_t i = 0; i < he_lev.size(); ++i) CHECK(he_exog[i] == he_lev[i]);
}

TEST_CASE("engine: gas_joint level paths") {
  const reference_csv ref = read_reference_csv("engine_recursive_joint.csv");
  const held_student student_inst =
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0);
  const ld::negbin2_distrib nb_inst{1.0, 1.0};

  for (const char* model : {"j1_cross_stationary", "j2_lags_free_level", "j3_driver_given", "j4_exog_free",
                            "j5_cross_persistence", "j6_negbin2"}) {
    const std::string mname(model);
    const le::row_model_spec s = joint_reference_spec(mname);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const std::vector<double> x0 = read_x0(ref, mname, m.n_coordinates());

    const std::vector<double> p0 = le::recursion_path<joint_inner_distribs>(m, x0);
    const auto paths = m.distrib == 0 ? run_level_paths(m, student_inst, x0) : run_level_paths(m, nb_inst, x0);
    REQUIRE(static_cast<int>(paths.size()) == m.rec.n_levels);
    REQUIRE(paths[0].size() == p0.size());
    for (std::size_t t = 0; t < p0.size(); ++t) CHECK(paths[0][t] == p0[t]);
  }
}

TEST_CASE("engine: gas_joint refusals") {
  const le::row_model_spec base = joint_reference_spec("j1_cross_stationary");
  const int L = le::build_row_model(base, 2, 16).view.n_local();
  const int n = static_cast<int>(base.y.size());

  // 0 filtered_predictors
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors.clear();
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // > 4 filtered_predictors
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors = {0, 1, 0, 1, 0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // filtered_predictors + driver_predictors exceeds n_predictors
  {
    le::row_model_spec s = base;
    s.reduction.recursion.driver_predictors = {0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // filtered_predictor out of [0, R)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors = {0, 2};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // repeated predictor in filtered_predictors
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors = {0, 0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // driver_predictor out of [0, R)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors = {0};
    s.reduction.recursion.driver_predictors = {2};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // driver_predictor repeats a filtered_predictor
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors = {0};
    s.reduction.recursion.driver_predictors = {0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // state_predictor != filtered_predictors[0]
  {
    le::row_model_spec s = base;
    s.reduction.recursion.state_predictor = 1;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // non-empty step_value
  {
    le::row_model_spec s = base;
    s.reduction.recursion.step_value = {0, 1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // non-empty step_slot
  {
    le::row_model_spec s = base;
    s.reduction.recursion.step_slot = {4, 5};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // score_lags != 1
  {
    le::row_model_spec s = base;
    s.reduction.recursion.score_lags = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // state_lags != 1
  {
    le::row_model_spec s = base;
    s.reduction.recursion.state_lags = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // level_slot != -1
  {
    le::row_model_spec s = base;
    s.reduction.recursion.level_slot = 0;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // start_slot != -1
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_slot = 0;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // empty terms
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms.clear();
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // > 16 terms
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms.clear();
    for (int i = 0; i < 17; ++i) {
      s.reduction.recursion.terms.push_back({i % 2, le::row_recursion_source::score, 0, (i / 2) + 1, 4});
    }
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // term target out of [0, K)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].target = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // invalid term source_kind
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].source_kind = static_cast<le::row_recursion_source>(2);
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // level-source term source_index out of [0, K)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[1].source_index = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // score-source term source_index out of [0, K + J)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].source_index = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // term lag outside 1..8
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].lag = 0;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].lag = 9;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // term slot out of [0, L)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].slot = L;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // duplicate (target, source_kind, source_index, lag)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms.push_back(s.reduction.recursion.terms[0]);
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // a level targeted by no term
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms = {{0, le::row_recursion_source::score, 0, 1, 4},
                                   {0, le::row_recursion_source::level, 0, 1, 5}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // total state dimension exceeds 8
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].lag = 5;
    s.reduction.recursion.terms[2].lag = 4;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // level_slots wrong size
  {
    le::row_model_spec s = base;
    s.reduction.recursion.level_slots = {-1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // level_slots entry out of [-1, L)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.level_slots = {L, -1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // non-empty level slot with stationary start
  {
    le::row_model_spec s = base;
    s.reduction.recursion.level_slots = {0, -1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // free start with start_slots wrong size
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slots = {0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // free start with start_slots entry out of [0, L)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slots = {0, L};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // free start with non-empty start_given
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slots = {0, 1};
    s.reduction.recursion.start_given = {0.0, 0.0, 0.0, 0.0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // non-free start with non-empty start_slots
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_slots = {0, 1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // stationary start with non-empty start_given
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_given = {0.0, 0.0, 0.0, 0.0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // given start with wrong start_given size (needs n_series * K)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start = le::row_recursion_start::given;
    s.reduction.recursion.start_given = {0.0, 0.0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // negative n_exog
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = -1;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // exog wrong size
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog = {1.0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // non-finite exog value
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog.assign(static_cast<std::size_t>(n), 0.0);
    s.reduction.recursion.exog[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // > 16 exog_terms
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog.assign(static_cast<std::size_t>(n), 0.0);
    s.reduction.recursion.exog_terms.assign(17, {0, 0, 0});
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // exog term level out of [0, K)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog.assign(static_cast<std::size_t>(n), 0.0);
    s.reduction.recursion.exog_terms = {{2, 0, 0}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // exog term covariate out of [0, n_exog)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog.assign(static_cast<std::size_t>(n), 0.0);
    s.reduction.recursion.exog_terms = {{0, 1, 0}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // exog term slot out of [0, L)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog.assign(static_cast<std::size_t>(n), 0.0);
    s.reduction.recursion.exog_terms = {{0, 0, L}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
}
