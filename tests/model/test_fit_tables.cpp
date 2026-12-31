// result_table, and the tables of a fit: names, standard errors on the natural scale, shared hyperparameters.
#include "fit_common.hpp"

using namespace fit_test;

TEST_CASE("result table: its columns by name and by kind") {
  const lm::result_table t({{"name", labels{"a", "b"}}, {"value", numbers{1.0, 2.0}}});
  CHECK(t.row_count() == 2);
  CHECK(t.text("name")[1] == "b");
  CHECK(t.numbers("value")[0] == 1.0);
  CHECK(lm::result_table().row_count() == 0);
  CHECK(error_of([&] { (void)t.numbers("valu"); }).code() == code::unknown_name);
  CHECK(error_of([&] { (void)t.numbers("name"); }).code() == code::wrong_kind);
  CHECK(error_of([&] { (void)t.text("value"); }).code() == code::wrong_kind);
  CHECK(error_of([] { lm::result_table({{"a", numbers{1.0}}, {"a", numbers{1.0}}}); }).code() == code::duplicate_name);
  CHECK(error_of([] { lm::result_table({{"a", numbers{1.0}}, {"b", numbers{}}}); }).code() == code::length_mismatch);
}

// A loop over f().columns() destroys the table before its first pass in C++20: a temporary gives its columns by value.
TEST_CASE("result table: the columns of a temporary outlive it") {
  using table = lm::result_table;
  static_assert(std::is_same_v<decltype(std::declval<table&>().columns()), const std::vector<lm::result_column>&>);
  static_assert(std::is_same_v<decltype(std::declval<const table&>().text("a")), const labels&>);
  static_assert(std::is_same_v<decltype(std::declval<const table&>().numbers("a")), const numbers&>);
  static_assert(std::is_same_v<decltype(std::declval<table>().columns()), std::vector<lm::result_column>>);
  static_assert(std::is_same_v<decltype(std::declval<table>().text("a")), labels>);
  static_assert(std::is_same_v<decltype(std::declval<table>().numbers("a")), numbers>);
  const auto made = [] { return table({{"name", labels{"a", "b"}}, {"value", numbers{1.0, 2.0}}}); };
  std::string names;
  for (const lm::result_column& c : made().columns()) names += c.name + " ";
  for (const std::string& s : made().text("name")) names += s;
  CHECK(names == "name value ab");
  double sum = 0.0;
  for (const double v : made().numbers("value")) sum += v;
  CHECK(sum == 3.0);
}

TEST_CASE("fit: the columns of the tables, and the standard errors on the natural scale") {
  et::rng r(31);
  numbers y, x;
  std::vector<int> g, h;
  numbers a, b;
  for (int k = 0; k < 12; ++k) a.push_back(0.7 * r.norm()), b.push_back(0.7 * r.norm());
  for (int i = 0; i < 144; ++i) {
    g.push_back(i % 12), h.push_back(i / 12);
    y.push_back(a[static_cast<std::size_t>(g.back())] + b[static_cast<std::size_t>(h.back())] + 0.5 * r.norm());
  }
  labels gs, hs;
  for (int k = 0; k < 12; ++k) gs.push_back("g" + std::to_string(k)), hs.push_back("h" + std::to_string(k));
  lm::data_table t;
  t.add_column("y", y);
  t.add_factor("g", g, gs);
  t.add_factor("h", h, hs);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::random_term("g") + lm::random_term("h");
  const lm::fitted_model f = lm::fit(m, t);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  labels names;
  for (const auto& c : f.coefficient_table().columns()) names.push_back(c.name);
  CHECK(names == labels{"equation", "term", "label", "estimate", "standard_error", "covariance", "role", "state",
                        "held_because"});
  names.clear();
  for (const auto& c : f.hyper_table().columns()) names.push_back(c.name);
  CHECK(names == labels{"equation", "term", "part", "name", "of_term", "label", "estimate", "standard_error", "free_estimate",
                        "free_standard_error", "state", "shared_name"});
  const auto& hyper = f.hyper_table();
  REQUIRE(hyper.row_count() == 2);
  for (std::size_t k = 0; k < 2; ++k) {
    // the free scale of a standard deviation is its logarithm
    CHECK(hyper.numbers("estimate")[k] == doctest::Approx(std::exp(hyper.numbers("free_estimate")[k])).epsilon(1e-15));
    CHECK(hyper.numbers("standard_error")[k] ==
          doctest::Approx(hyper.numbers("estimate")[k] * hyper.numbers("free_standard_error")[k]).epsilon(1e-14));
  }
  CHECK(constant(f, "sigma") == doctest::Approx(std::exp(coefficient(f, "sigma", "intercept"))).epsilon(1e-15));
  CHECK(constant(f, "sigma", "standard_error") ==
        doctest::Approx(constant(f, "sigma") * coefficient(f, "sigma", "intercept", "standard_error")).epsilon(1e-14));
  const auto& c = f.coefficient_table();
  CHECK(c.text("role")[row_of(c, {{"equation", "sigma"}})] == "on_criterion");
  CHECK(c.text("role")[row_of(c, {{"label", "g[g3]"}})] == "integrated");
}
