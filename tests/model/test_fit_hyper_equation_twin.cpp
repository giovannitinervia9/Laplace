// Fits with an equation on a hyperparameter of effects, against equivalent models written without it.
#include "hyper_equation_fit_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace hyper_equation_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

constexpr double bound_criterion = 1e-10;
constexpr double bound_estimate = 5e-5;
constexpr double bound_error = 5e-5;
constexpr double bound_ic = 1e-5;
constexpr double bound_student_criterion = 1e-10;

// Poisson counts for subjects in groups: arrivals before time 1 of a process with rate exp(0.2 + 0.3 x + b).
struct poisson_subjects {
  numbers y, x;
  std::vector<int> g, group;
  labels subject_names, group_names;
  std::vector<numbers> indicator;
  lm::data_table table;

  poisson_subjects(std::uint64_t seed, const numbers& sd_of_group, int subjects_of_group, int rows_of_subject) {
    et::rng r(seed);
    const std::size_t groups = sd_of_group.size();
    for (std::size_t j = 0; j < groups; ++j) group_names.push_back(std::string(1, static_cast<char>('A' + j)));
    indicator.resize(groups);
    int s = 0;
    for (std::size_t j = 0; j < groups; ++j) {
      for (int k = 0; k < subjects_of_group; ++k, ++s) {
        subject_names.push_back("s" + std::to_string(s));
        const double b = sd_of_group[j] * r.norm();
        numbers xs(static_cast<std::size_t>(rows_of_subject));
        double mean_x = 0.0;
        for (int m = 0; m < rows_of_subject; ++m) {
          xs[static_cast<std::size_t>(m)] = r.norm();
          mean_x += xs[static_cast<std::size_t>(m)];
        }
        mean_x /= static_cast<double>(rows_of_subject);
        for (double& v : xs) v -= mean_x;
        for (int m = 0; m < rows_of_subject; ++m) {
          const double xi = xs[static_cast<std::size_t>(m)];
          const double rate = std::exp(0.2 + 0.3 * xi + b);
          double t = 0.0;
          int arrivals = 0;
          for (;;) {
            t -= std::log(r.unif()) / rate;
            if (t > 1.0) break;
            ++arrivals;
          }
          g.push_back(s);
          group.push_back(static_cast<int>(j));
          x.push_back(xi);
          y.push_back(static_cast<double>(arrivals));
          for (std::size_t q = 0; q < groups; ++q) indicator[q].push_back(q == j ? 1.0 : 0.0);
        }
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("g", g, subject_names);
    table.add_factor("group", group, group_names);
    for (std::size_t j = 0; j < groups; ++j) table.add_column("in_" + group_names[j], indicator[j]);
  }

  poisson_subjects(const poisson_subjects&) = delete;
  poisson_subjects& operator=(const poisson_subjects&) = delete;
};

poisson_subjects poisson_table(std::uint64_t seed, const numbers& sd_of_group, int subjects_of_group,
                               int rows_of_subject) {
  return poisson_subjects(seed, sd_of_group, subjects_of_group, rows_of_subject);
}

// Rows of one group, with the subject factor re-indexed to its own levels.
lm::data_table group_subset_table(const numbers& y, const std::vector<int>& g, const std::vector<int>& group,
                                  int which_group) {
  numbers y_sub;
  std::vector<int> g_sub;
  labels names;
  std::vector<int> remap;
  for (std::size_t i = 0; i < y.size(); ++i) {
    if (group[i] != which_group) continue;
    const auto old = static_cast<std::size_t>(g[i]);
    if (old >= remap.size()) remap.resize(old + 1, -1);
    if (remap[old] < 0) {
      remap[old] = static_cast<int>(names.size());
      names.push_back("s" + std::to_string(old));
    }
    y_sub.push_back(y[i]);
    g_sub.push_back(remap[old]);
  }
  lm::data_table t;
  t.add_column("y", std::move(y_sub));
  t.add_factor("g", std::move(g_sub), std::move(names));
  return t;
}

// Two groups with Student t(5) subject effects.
struct student_grouped_subjects {
  numbers y;
  std::vector<int> g, group;
  labels subject_names, group_names;
  std::vector<numbers> indicator;
  lm::data_table table;

  student_grouped_subjects(std::uint64_t seed, const numbers& sd_of_group, int subjects_of_group, int rows_of_subject,
                           double noise) {
    et::rng r(seed);
    const std::size_t groups = sd_of_group.size();
    for (std::size_t j = 0; j < groups; ++j) group_names.push_back(std::string(1, static_cast<char>('A' + j)));
    indicator.resize(groups);
    int s = 0;
    for (std::size_t j = 0; j < groups; ++j) {
      for (int k = 0; k < subjects_of_group; ++k, ++s) {
        subject_names.push_back("s" + std::to_string(s));
        double chi = 0.0;
        for (int df = 0; df < 5; ++df) {
          const double z = r.norm();
          chi += z * z;
        }
        const double b = sd_of_group[j] * r.norm() / std::sqrt(chi / 5.0);
        for (int m = 0; m < rows_of_subject; ++m) {
          g.push_back(s);
          group.push_back(static_cast<int>(j));
          y.push_back(0.5 + b + noise * r.norm());
          for (std::size_t q = 0; q < groups; ++q) indicator[q].push_back(q == j ? 1.0 : 0.0);
        }
      }
    }
    table.add_column("y", y);
    table.add_factor("g", g, subject_names);
    table.add_factor("group", group, group_names);
    for (std::size_t j = 0; j < groups; ++j) table.add_column("in_" + group_names[j], indicator[j]);
  }

  student_grouped_subjects(const student_grouped_subjects&) = delete;
  student_grouped_subjects& operator=(const student_grouped_subjects&) = delete;
};

void compare_information_criteria(const lm::fitted_model& a, const lm::fitted_model& b) {
  const lm::result_table ica = a.information_criterion_table();
  const lm::result_table icb = b.information_criterion_table();
  REQUIRE(ica.row_count() == icb.row_count());
  for (std::size_t row = 0; row < ica.row_count(); ++row) {
    const std::string& crit = ica.text("criterion")[row];
    REQUIRE(crit == icb.text("criterion")[row]);
    for (const lm::result_column& col : ica.columns()) {
      const auto* va_col = std::get_if<numbers>(&col.values);
      if (va_col == nullptr) continue;
      const double va = (*va_col)[row];
      const double vb = icb.numbers(col.name)[row];
      CHECK(std::isnan(va) == std::isnan(vb));
      if (!std::isnan(va) && !std::isnan(vb)) check_close("ic " + crit + " " + col.name, va, vb, bound_ic);
    }
  }
}

void compare_twin_fits(const lm::fitted_model& f, const lm::fitted_model& twin, bool has_sigma) {
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(twin.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f.criterion().value, twin.criterion().value, bound_criterion);

  const lm::result_table& h = f.hyper_table();
  const lm::result_table& ht = twin.hyper_table();
  const std::size_t rA = row_of_label(f, "in_A");
  const std::size_t rB = row_of_label(f, "in_B");
  const std::size_t tA = row_of(ht, {{"term", "a"}});
  const std::size_t tB = row_of(ht, {{"term", "b"}});
  CHECK(h.text("name")[rA] == "sd[1]");
  CHECK(h.text("name")[rB] == "sd[1]");
  check_close("sd in_A estimate vs free_estimate", h.numbers("estimate")[rA], h.numbers("free_estimate")[rA],
              bound_estimate);
  check_close("sd in_B estimate vs free_estimate", h.numbers("estimate")[rB], h.numbers("free_estimate")[rB],
              bound_estimate);
  check_close("sd in_A free_estimate", h.numbers("free_estimate")[rA], ht.numbers("free_estimate")[tA], bound_estimate);
  check_close("sd in_B free_estimate", h.numbers("free_estimate")[rB], ht.numbers("free_estimate")[tB], bound_estimate);
  check_close("sd in_A free_standard_error", h.numbers("free_standard_error")[rA], ht.numbers("free_standard_error")[tA],
              bound_error);
  check_close("sd in_B free_standard_error", h.numbers("free_standard_error")[rB], ht.numbers("free_standard_error")[tB],
              bound_error);

  for (const std::string& label : labels{"intercept", "x"}) {
    check_close("mu " + label + " estimate", coefficient(f, "mu", label), coefficient(twin, "mu", label), bound_estimate);
    check_close("mu " + label + " standard_error", coefficient(f, "mu", label, "standard_error"),
                coefficient(twin, "mu", label, "standard_error"), bound_error);
  }
  if (has_sigma) {
    check_close("sigma estimate", constant(f, "sigma"), constant(twin, "sigma"), bound_estimate);
    check_close("sigma standard_error", constant(f, "sigma", "standard_error"), constant(twin, "sigma", "standard_error"),
                bound_error);
  }
  compare_information_criteria(f, twin);
}

lm::model_description two_block_twin_model(const std::string& law) {
  lm::model_description m;
  auto a = m.effects("a", {.by = "g", .size = 1});
  auto b = m.effects("b", {.by = "g", .size = 1});
  m.response("y", lm::named_distrib(law));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + a[1] * lm::column("in_A") +
                      b[1] * lm::column("in_B");
  return m;
}

}  // namespace

TEST_CASE("equation of a hyperparameter: twin Gaussian response") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B")), d.table, tight);
  const lm::fitted_model twin = lm::fit(two_block_twin_model("gaussian1"), d.table, tight);
  print_fit("twin gaussian", f);
  compare_twin_fits(f, twin, true);
}

TEST_CASE("equation of a hyperparameter: twin Poisson response") {
  const poisson_subjects d = poisson_table(12, {0.4, 0.9}, 30, 6);
  const lm::fitted_model f =
      lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B"), "poisson"), d.table, tight);
  const lm::fitted_model twin = lm::fit(two_block_twin_model("poisson"), d.table, tight);
  print_fit("twin poisson", f);
  compare_twin_fits(f, twin, false);
}

TEST_CASE("equation of a hyperparameter: intercept plus indicator against two indicators") {
  const grouped_subjects d(13, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f_int =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  const lm::fitted_model f_ind =
      lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B")), d.table, tight);
  print_fit("twin intercept vs indicators", f_int);
  CHECK(f_int.certificate().state == lm::certificate_state::converged);
  CHECK(f_ind.certificate().state == lm::certificate_state::converged);

  check_close("criterion", f_int.criterion().value, f_ind.criterion().value, bound_criterion);

  const lm::result_table& h_int = f_int.hyper_table();
  const lm::result_table& h_ind = f_ind.hyper_table();
  const std::size_t r0 = row_of_label(f_int, "intercept");
  const std::size_t r1 = row_of_label(f_int, "in_B");
  const std::size_t rA = row_of_label(f_ind, "in_A");
  const std::size_t rB = row_of_label(f_ind, "in_B");
  const double u0 = h_int.numbers("free_estimate")[r0];
  const double u1 = h_int.numbers("free_estimate")[r1];
  check_close("u0 against in_A", u0, h_ind.numbers("free_estimate")[rA], bound_estimate);
  check_close("u0 + u1 against in_B", u0 + u1, h_ind.numbers("free_estimate")[rB], bound_estimate);
  check_close("error of u0 against in_A", h_int.numbers("free_standard_error")[r0],
              h_ind.numbers("free_standard_error")[rA], bound_error);

  numbers v(f_int.data().u.size(), 0.0);
  REQUIRE(v.size() >= 2);
  v[0] = 1.0;
  v[1] = 1.0;
  const double se_B = h_ind.numbers("free_standard_error")[rB];
  check_close("variance of u0 + u1 against se(in_B)^2", variance_of(f_int, v), se_B * se_B, bound_error);
}

TEST_CASE("equation of a hyperparameter: factor of three groups against indicators") {
  const grouped_subjects d(14, {0.3, 0.8, 1.5}, 30, 6, 0.5);
  const lm::fitted_model f_fac =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("group")), d.table, tight);
  const lm::fitted_model f_ind =
      lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B") + lm::linear_term("in_C")), d.table, tight);
  print_fit("twin factor", f_fac);
  CHECK(f_fac.certificate().state == lm::certificate_state::converged);
  CHECK(f_ind.certificate().state == lm::certificate_state::converged);

  check_close("criterion", f_fac.criterion().value, f_ind.criterion().value, bound_criterion);
  CHECK(f_fac.hyper_table().row_count() == 3);
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) {
    const lm::result_table& h = f_fac.hyper_table();
    for (std::size_t i = 0; i < h.row_count(); ++i)
      std::printf("  factor label[%zu] = %s\n", i, h.text("label")[i].c_str());
  }
}

TEST_CASE("equation of a hyperparameter: two groups apart, Gaussian and Student t effects") {
  {
    const grouped_subjects d(15, {0.4, 0.9}, 30, 6, 0.5);
    const lm::term_sum groups = lm::linear_term("in_A") + lm::linear_term("in_B");

    lm::model_description joint;
    auto u = joint.effects("u", {.by = "g", .size = 1});
    u.hyper("sd") = groups;
    joint.response("y", lm::named_distrib("gaussian1"));
    joint.parameter("mu") = groups + u[1];
    joint.parameter("sigma") = groups;

    lm::model_description single;
    single.response("y", lm::named_distrib("gaussian1"));
    single.parameter("mu") = lm::intercept_term() + lm::random_term("g", {"1"});
    single.parameter("sigma") = lm::intercept_term();

    const lm::data_table tA = group_subset_table(d.y, d.g, d.group, 0);
    const lm::data_table tB = group_subset_table(d.y, d.g, d.group, 1);

    const lm::fitted_model f = lm::fit(joint, d.table, tight);
    const lm::fitted_model fA = lm::fit(single, tA, tight);
    const lm::fitted_model fB = lm::fit(single, tB, tight);
    print_fit("twin apart gaussian", f);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    CHECK(fA.certificate().state == lm::certificate_state::converged);
    CHECK(fB.certificate().state == lm::certificate_state::converged);

    check_close("gaussian criterion sum", f.criterion().value, fA.criterion().value + fB.criterion().value,
                bound_criterion);
    const lm::result_table& h = f.hyper_table();
    const lm::result_table& hA = fA.hyper_table();
    const lm::result_table& hB = fB.hyper_table();
    const std::size_t rA = row_of_label(f, "in_A");
    const std::size_t rB = row_of_label(f, "in_B");
    check_close("gaussian sd in_A estimate", h.numbers("free_estimate")[rA], hA.numbers("free_estimate")[0],
                bound_estimate);
    check_close("gaussian sd in_B estimate", h.numbers("free_estimate")[rB], hB.numbers("free_estimate")[0],
                bound_estimate);
    check_close("gaussian sd in_A error", h.numbers("free_standard_error")[rA], hA.numbers("free_standard_error")[0],
                bound_error);
    check_close("gaussian sd in_B error", h.numbers("free_standard_error")[rB], hB.numbers("free_standard_error")[0],
                bound_error);
  }

  {
    const student_grouped_subjects d(16, {0.4, 0.9}, 60, 6, 0.5);
    const lm::term_sum groups = lm::linear_term("in_A") + lm::linear_term("in_B");

    lm::model_description joint;
    auto u = joint.effects("u", {.by = "g", .size = 1});
    u.law(lm::named_distrib("student_t1"));
    u.hyper("sigma") = groups;
    u.hyper("nu") = groups;
    joint.response("y", lm::named_distrib("gaussian1"));
    joint.parameter("mu") = groups + u[1];
    joint.parameter("sigma") = groups;

    lm::model_description single;
    single.response("y", lm::named_distrib("gaussian1"));
    single.parameter("mu") =
        lm::intercept_term() + lm::random_term("g", {"1"}, {.law = lm::named_distrib("student_t1")});
    single.parameter("sigma") = lm::intercept_term();

    const lm::data_table tA = group_subset_table(d.y, d.g, d.group, 0);
    const lm::data_table tB = group_subset_table(d.y, d.g, d.group, 1);

    const lm::fitted_model f = lm::fit(joint, d.table, tight);
    const lm::fitted_model fA = lm::fit(single, tA, tight);
    const lm::fitted_model fB = lm::fit(single, tB, tight);
    print_fit("twin apart student_t1", f);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    CHECK(fA.certificate().state == lm::certificate_state::converged);
    CHECK(fB.certificate().state == lm::certificate_state::converged);

    check_close("student_t1 criterion sum", f.criterion().value, fA.criterion().value + fB.criterion().value,
                bound_student_criterion);
    const lm::result_table& h = f.hyper_table();
    const lm::result_table& hA = fA.hyper_table();
    const lm::result_table& hB = fB.hyper_table();
    for (const std::string& param : labels{"sigma", "nu"}) {
      const std::size_t rA = row_of(h, {{"name", param}, {"label", "in_A"}});
      const std::size_t rB = row_of(h, {{"name", param}, {"label", "in_B"}});
      const std::size_t sA = row_of(hA, {{"name", param}});
      const std::size_t sB = row_of(hB, {{"name", param}});
      check_close("student_t1 " + param + " in_A estimate", h.numbers("free_estimate")[rA],
                  hA.numbers("free_estimate")[sA], bound_estimate);
      check_close("student_t1 " + param + " in_B estimate", h.numbers("free_estimate")[rB],
                  hB.numbers("free_estimate")[sB], bound_estimate);
      check_close("student_t1 " + param + " in_A error", h.numbers("free_standard_error")[rA],
                  hA.numbers("free_standard_error")[sA], bound_error);
      check_close("student_t1 " + param + " in_B error", h.numbers("free_standard_error")[rB],
                  hB.numbers("free_standard_error")[sB], bound_error);
    }
  }
}
