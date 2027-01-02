// The parameters of vector laws (laplace::model::described_parameters with the names of the coordinates) against
// tables written by hand: each law, each structure, held copies, the copula of the design's model, and every refusal.
#include "catalogue_common.hpp"
#include "refusal_common.hpp"

#include <doctest/doctest.h>

#include <string>
#include <vector>

using namespace catalogue_test;
using code = lm::model_error_code;
using names = std::vector<std::string>;

namespace {

// one line per parameter: its text, then the bare name
std::string table_text(const lm::distrib_description& law, const names& coordinates) {
  std::string text;
  for (const lm::described_parameter& p : lm::described_parameters(law, coordinates)) {
    CHECK(p.extent == lm::parameter_extent::one);
    text += parameter_text(p) + (p.bare_name.empty() ? "" : " | " + p.bare_name) + "\n";
  }
  return text;
}

// the names alone, separated by blanks
std::string name_list(const lm::distrib_description& law, const names& coordinates) {
  std::string text;
  for (const lm::described_parameter& p : lm::described_parameters(law, coordinates))
    text += (text.empty() ? "" : " ") + p.name;
  return text;
}

std::string gaussian_names(const lm::structure_description& s, const names& coordinates) {
  return name_list(lm::mvgaussian_distrib(s), coordinates);
}

const std::string means_ab =
    "a.mu: -inf to inf, identity; a: mean | mu\n"
    "b.mu: -inf to inf, identity; b: mean | mu\n";
const std::string scales_ab =
    "sd[a]: 0 to inf, log; a: scale, the standard deviation if the law is Gaussian | sd\n"
    "sd[b]: 0 to inf, log; b: scale, the standard deviation if the law is Gaussian | sd\n";
const std::string correlation_ab = "correlation: -1 to 1, atanh; correlation of a and b\n";

}  // namespace

TEST_CASE("vector law: Gaussian and Student t with standard deviations and a correlation") {
  // no structure: standard deviations with a free correlation
  CHECK(table_text(lm::mvgaussian_distrib(), {"a", "b"}) == means_ab + scales_ab + correlation_ab);
  CHECK(lm::described_parameters(lm::mvgaussian_distrib(), {"a", "b", "c"}) ==
        lm::described_parameters(lm::mvgaussian_distrib(lm::scaled_structure(lm::unstructured_correlation())),
                                 {"a", "b", "c"}));
  CHECK(table_text(lm::mvstudent_distrib(lm::diagonal_structure()), {"a", "b"}) ==
        "a.mu: -inf to inf, identity; a: location | mu\n"
        "b.mu: -inf to inf, identity; b: location | mu\n" +
            scales_ab + "nu: 0 to inf, log; degrees of freedom, common to the coordinates\n");
  CHECK(gaussian_names(lm::scaled_structure(lm::ar1_correlation()), {"a"}) == "a.mu sd[a]");
  // the location is that of the catalogue, and nothing of the matrix is one
  for (const auto& p : lm::described_parameters(lm::mvstudent_distrib(), {"a", "b", "c"}))
    CHECK(p.location == (p.bare_name == "mu"));
}

TEST_CASE("vector law: correlations") {
  // of two coordinates: one number, on the scale of the structure
  for (const auto& s : {lm::unstructured_correlation(), lm::ar1_correlation(), lm::toeplitz_correlation()})
    CHECK(table_text(lm::mvgaussian_distrib(s), {"a", "b"}) == means_ab + correlation_ab);
  CHECK(table_text(lm::mvgaussian_distrib(lm::compound_symmetry_correlation()), {"a", "b"}) ==
        means_ab + "correlation: -1 to 1, bounded(-1, 1); correlation of a and b\n");
  CHECK(table_text(lm::mvgaussian_distrib(lm::graph_correlation({{2, 1}})), {"a", "b"}) ==
        means_ab +
            "correlation[1]: -inf to inf, identity; free coordinate for b and a, not their correlation | correlation\n");
  CHECK(table_text(lm::mvgaussian_distrib(lm::graph_correlation({})), {"a", "b"}) == means_ab);

  // of several
  const auto tail = [](const lm::structure_description& s) {
    const std::string text = table_text(lm::mvgaussian_distrib(s), {"a", "b", "c"});
    return text.substr(text.find("correlation"));
  };
  CHECK(tail(lm::ar1_correlation()) ==
        "correlation: -1 to 1, atanh; correlation of two consecutive coordinates\n");
  CHECK(tail(lm::compound_symmetry_correlation()) ==
        "correlation: -0.5 to 1, bounded(-0.5, 1); correlation of any two coordinates\n");
  CHECK(tail(lm::toeplitz_correlation()) ==
        "correlation[1]: -inf to inf, identity; free coordinate: the atanh of the partial autocorrelation at "
        "distance 1 | correlation\n"
        "correlation[2]: -inf to inf, identity; free coordinate: the atanh of the partial autocorrelation at "
        "distance 2 | correlation\n");
  CHECK(tail(lm::unstructured_correlation()) ==
        "correlation[1]: -inf to inf, identity; free coordinate for b and a, not their correlation | correlation\n"
        "correlation[2]: -inf to inf, identity; free coordinate for c and a, not their correlation | correlation\n"
        "correlation[3]: -inf to inf, identity; free coordinate for c and b, not their correlation | correlation\n");
  // the numbers of a graph do not depend on the order in which its pairs are given
  CHECK(tail(lm::graph_correlation({{2, 3}, {1, 2}})) ==
        "correlation[1]: -inf to inf, identity; free coordinate for b and a, not their correlation | correlation\n"
        "correlation[2]: -inf to inf, identity; free coordinate for c and b, not their correlation | correlation\n");
}

TEST_CASE("vector law: covariance without restrictions and factors") {
  CHECK(table_text(lm::mvgaussian_distrib(lm::unstructured_structure()), {"a", "b"}) ==
        means_ab +
            "covariance[1]: -inf to inf, identity; free coordinate of the factor of the matrix, for a | covariance\n"
            "covariance[2]: -inf to inf, identity; free coordinate of the factor of the matrix, for b and a | "
            "covariance\n"
            "covariance[3]: -inf to inf, identity; free coordinate of the factor of the matrix, for b | covariance\n");
  CHECK(table_text(lm::mvgaussian_distrib(lm::factor_structure(1)), {"a", "b"}) ==
        means_ab +
            "loading[a,1]: 0 to inf, log; loading of a on factor 1 | loading\n"
            "loading[b,1]: -inf to inf, identity; loading of b on factor 1 | loading\n"
            "unique_sd[a]: 0 to inf, log; a: scale of what the factors leave | unique_sd\n"
            "unique_sd[b]: 0 to inf, log; b: scale of what the factors leave | unique_sd\n");
}

TEST_CASE("vector law: shares") {
  const std::string text = table_text(lm::multinomial_distrib(), {"car", "bus", "train"});
  CHECK(text ==
        "mu[car]: 0 to 1, alr; car: probability of the label | mu\n"
        "mu[bus]: 0 to 1, alr; bus: probability of the label | mu\n");
  CHECK(table_text(lm::dirichlet_distrib(), {"a", "b"}) ==
        "mu[a]: 0 to 1, alr; a: mean share of the label | mu\n"
        "phi: 0 to inf, log; precision, the sum of the concentrations phi mu\n");
}

TEST_CASE("vector law: copula") {
  // the design's model 4.12
  CHECK(table_text(lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("gamma1"),
                                       lm::named_distrib("weibull")},
                                      lm::ar1_correlation()),
                   {"cost", "stay", "time"}) ==
        "cost.mu: -inf to inf, identity; cost: mean\n"
        "cost.sigma: 0 to inf, log; cost: standard deviation\n"
        "stay.mu: 0 to inf, log; stay: mean\n"
        "stay.phi: 0 to inf, log; stay: dispersion: the variance is phi mu^2\n"
        "time.m: 0 to inf, log; time: mean\n"
        "time.sigma: 0 to inf, log; time: shape, the exponent of the cumulative hazard\n"
        "correlation: -1 to 1, atanh; correlation of two consecutive coordinates\n");
  // a parameter is held in its margin or in the copula, by its whole name
  const auto t = lm::named_distrib("student_t1");
  CHECK(name_list(lm::copula_distrib({lm::named_distrib("student_t1").hold("nu", 5.0), t},
                                     lm::unstructured_correlation()).hold("b.mu", 0.0),
                  {"a", "b"}) == "a.mu a.sigma b.sigma b.nu correlation");
}

TEST_CASE("vector law: Student t copula") {
  // the degrees of freedom of the copula are the last parameter, and those of a margin have its name before them
  const auto t = lm::named_distrib("student_t1");
  const auto law = lm::copula_distrib({lm::named_distrib("gamma1"), t}, lm::student_coupling(lm::unstructured_correlation()));
  CHECK(table_text(law, {"stay", "cost"}) ==
        "stay.mu: 0 to inf, log; stay: mean\n"
        "stay.phi: 0 to inf, log; stay: dispersion: the variance is phi mu^2\n"
        "cost.mu: -inf to inf, identity; cost: location, the median\n"
        "cost.sigma: 0 to inf, log; cost: scale, not the standard deviation\n"
        "cost.nu: 0 to inf, log; cost: degrees of freedom\n"
        "correlation: -1 to 1, atanh; correlation of stay and cost\n"
        "nu: 0 to inf, log; degrees of freedom of the copula\n");
  auto held = law;
  CHECK(name_list(held.hold("nu", 5.0), {"stay", "cost"}) ==
        "stay.mu stay.phi cost.mu cost.sigma cost.nu correlation");
  CHECK(name_list(lm::copula_distrib({t, t, t}, lm::student_coupling(lm::unstructured_correlation())), {"a", "b", "c"}) ==
        "a.mu a.sigma a.nu b.mu b.sigma b.nu c.mu c.sigma c.nu correlation[1] correlation[2] correlation[3] nu");
}

TEST_CASE("vector law: settings on one copy and on the bare name") {
  const names abc = {"a", "b", "c"};
  CHECK(name_list(lm::mvgaussian_distrib().hold("mu", 0.0), abc) ==
        "sd[a] sd[b] sd[c] correlation[1] correlation[2] correlation[3]");
  CHECK(name_list(lm::mvgaussian_distrib().hold("correlation", 0.0).hold("sd[b]", 1.0), abc) ==
        "a.mu b.mu c.mu sd[a] sd[c]");
  // the setting of one copy goes before that of the bare name
  CHECK(name_list(lm::mvgaussian_distrib(lm::diagonal_structure()).hold("sd", 1.0).hyper("sd[c]", lm::estimate_value()),
                  abc) == "a.mu b.mu c.mu sd[c]");
}

TEST_CASE("vector law: components repeat the whole table") {
  const auto table = lm::described_parameters(lm::mvgaussian_distrib().mixture(2), {"a", "b"});
  REQUIRE(table.size() == 11);
  CHECK(table[4].name == "correlation");
  CHECK(table[4].component == 1);
  CHECK(table[5].name == "a.mu");
  CHECK(table[5].component == 2);
  CHECK(table[10].role == lm::described_parameter_role::component_weight);
}

TEST_CASE("vector law: refusals of the coordinates") {
  const auto refused = [](code c, const std::string& text, const lm::distrib_description& law, const names& n) {
    check_refused(c, "", text, [&] { lm::described_parameters(law, n); });
  };
  refused(code::missing_statement,
          "`mvgaussian` is the law of a vector: its parameters need the names of the coordinates",
          lm::mvgaussian_distrib(), {});
  refused(code::length_mismatch, "`multinomial` needs at least two coordinates", lm::multinomial_distrib(), {"a"});
  refused(code::empty_name, "`mvgaussian`: a coordinate has the empty name", lm::mvgaussian_distrib(), {"a", ""});
  refused(code::duplicate_name, "`mvgaussian`: the coordinate `a` is given twice", lm::mvgaussian_distrib(),
          {"a", "b", "a"});
  refused(code::length_mismatch, "`gamma1` is the law of one number, and 2 coordinates are given",
          lm::named_distrib("gamma1"), {"a", "b"});
  CHECK(lm::described_parameters(lm::named_distrib("gamma1"), {"y"}) ==
        lm::described_parameters(lm::named_distrib("gamma1")));
}

TEST_CASE("vector law: refusals of a structure") {
  const auto refused = [](code c, const std::string& text, const lm::structure_description& s) {
    check_refused(c, "", text, [&] { lm::described_parameters(lm::mvgaussian_distrib(s), {"a", "b", "c"}); });
  };
  refused(code::unknown_name,
          "there is no structure `ridge`; the structures are `scaled`, `diagonal`, `factor`, `unstructured`, "
          "`common_scale`, `scaled_identity` and the correlations",
          {.name = "ridge"});
  const std::string levels = " is a structure of the levels of a grouping, not of the coordinates of a vector";
  refused(code::not_applicable, "`random_walk`" + levels, lm::random_walk_structure(1));
  refused(code::not_applicable, "`known_precision`" + levels, lm::known_precision("Q"));
  refused(code::not_applicable,
          "`diagonal` is not a correlation; the correlations are `ar1_correlation`, `graph_correlation`, "
          "`toeplitz_correlation`, `unstructured_correlation`, `compound_symmetry_correlation`",
          lm::scaled_structure(lm::diagonal_structure()));
  refused(code::missing_statement, "scaled_structure: one correlation is needed", {.name = "scaled"});
  refused(code::invalid_number, "factor_structure: 4 factors for 3 coordinates", lm::factor_structure(4));
  refused(code::invalid_number, "graph_correlation: (1, 4) is not a pair of two of the 3 coordinates",
          lm::graph_correlation({{1, 4}}));
  refused(code::invalid_number, "graph_correlation: (2, 2) is not a pair of two of the 3 coordinates",
          lm::graph_correlation({{2, 2}}));
  refused(code::contradictory_statement, "graph_correlation: the pair (2, 1) is given twice",
          lm::graph_correlation({{1, 2}, {2, 1}}));
}

TEST_CASE("vector law: refusals of margins, properties and names") {
  const auto g = lm::named_distrib("gaussian1");
  const auto refused = [](code c, const std::string& column, const std::string& text,
                          const lm::distrib_description& law) {
    return check_refused(c, column, text, [&] { lm::described_parameters(law, {"a", "b"}); });
  };
  refused(code::length_mismatch, "", "`copula` has 3 margins for 2 coordinates",
          lm::copula_distrib({g, g, g}, lm::ar1_correlation()));
  refused(code::length_mismatch, "", "`copula` has 0 margins for 2 coordinates", lm::named_distrib("copula"));
  auto uncoupled = lm::copula_distrib({g, g}, lm::ar1_correlation());
  uncoupled.coupling.reset();
  refused(code::missing_statement, "", "`copula`: the correlation is missing", uncoupled);
  refused(code::unknown_name, "", "there is no copula `clayton`; the copulas are `gaussian` and `student`",
          lm::copula_distrib({g, g}, lm::coupling_description{"clayton", lm::ar1_correlation()}));
  refused(code::not_applicable, "b",
          "`copula`: the margin of `b`, `mvgaussian`, is a law of several numbers, and a margin takes a law of one",
          lm::copula_distrib({g, lm::mvgaussian_distrib()}, lm::ar1_correlation()));
  refused(code::not_applicable, "b",
          "`copula`: the margin of `b`, `ordinal`, is a law of categories, which a margin does not take. With two "
          "categories, take `bernoulli`",
          lm::copula_distrib({g, lm::named_distrib("ordinal")}, lm::ar1_correlation()));
  refused(code::not_applicable, "b",
          "`copula`: the margin of `b`, `gamma1`, has a point of mass, and a Student t copula joins laws without one. Take "
          "the Gaussian copula",
          lm::copula_distrib({g, lm::named_distrib("gamma1").adjusted_at(0)}, lm::student_coupling(lm::ar1_correlation())));
  refused(code::unsupported_combination, "b",
          "`copula`: the margin of `b`, `gamma1`, has other points of mass than that of `a`, and two margins with the same "
          "law have the same points, in the same order, in this version. Give both margins the same points, or take "
          "another law for one of them",
          lm::copula_distrib({lm::named_distrib("gamma1").adjusted_at(0), lm::named_distrib("gamma1").adjusted_at(3)},
                             lm::ar1_correlation()));
  refused(code::not_applicable, "b",
          "`copula`: the margin of `b`, `gamma1`, has components, which a margin does not take. Leave them out",
          lm::copula_distrib({g, lm::named_distrib("gamma1").mixture(2)}, lm::ar1_correlation()));
  refused(code::not_applicable, "b",
          "`copula`: the margin of `b`, `binomial`, needs `size`, a number for each row, which a margin does not take in "
          "this version. With one trial for each row, take `bernoulli`",
          lm::copula_distrib({g, lm::named_distrib("binomial")}, lm::ar1_correlation()));
  refused(code::not_applicable, "b",
          "`copula`: the margin of `b`, `betabinom`, needs `size`, a number for each row, which a margin does not take in "
          "this version. With one trial for each row, take `bernoulli`",
          lm::copula_distrib({g, lm::named_distrib("betabinom")}, lm::ar1_correlation()));
  refused(code::not_applicable, "b",
          "`copula`: the margin of `b`, `poisson`, is discrete, and a Student t copula joins continuous laws only. Take "
          "the Gaussian copula",
          lm::copula_distrib({g, lm::named_distrib("poisson")}, lm::student_coupling(lm::ar1_correlation())));
  const std::string scalar_only =
      "`mvgaussian` is the law of a vector: a transformation, a truncation and a point of mass are properties of the "
      "law of one number";
  refused(code::not_applicable, "", scalar_only, lm::mvgaussian_distrib().adjusted_at(0));
  refused(code::not_applicable, "", scalar_only, lm::mvgaussian_distrib().truncated({.from = 0.0}));
  refused(code::not_applicable, "", scalar_only, lm::mvgaussian_distrib().transformed(lm::log_map()));
  const auto error = refused(code::unknown_name, "",
                             "`mvgaussian` has no parameter `nu`; its parameters are `mu`, `sd`, `a.mu`, `b.mu`, "
                             "`sd[a]`, `sd[b]`, `correlation`",
                             lm::mvgaussian_distrib().hold("nu", 4.0));
  CHECK(error.place().parameter == "nu");
}

TEST_CASE("vector law: names of precision, power exponential and graph inverse copula parameters") {
  const names ab = {"a", "b"};
  const names abc = {"a", "b", "c"};
  const auto check_of_matrix = [](const lm::distrib_description& law, const names& coords) {
    for (const auto& p : lm::described_parameters(law, coords)) {
      const bool non_matrix =
          p.bare_name == "mu" || p.name == "nu" || p.name == "beta" || p.name.find('.') != std::string::npos;
      CHECK(p.of_matrix == !non_matrix);
    }
  };

  const auto g2 = lm::mvgaussian2_distrib();
  CHECK(name_list(g2, ab) == "a.mu b.mu root_precision[a] root_precision[b] precision_correlation");
  check_of_matrix(g2, ab);

  const auto g2u = lm::mvgaussian2_distrib(lm::unstructured_structure());
  CHECK(name_list(g2u, ab) == "a.mu b.mu precision[1] precision[2] precision[3]");
  check_of_matrix(g2u, ab);

  const auto t2 = lm::mvstudent2_distrib(lm::scaled_identity_structure());
  CHECK(name_list(t2, ab) == "a.mu b.mu root_precision nu");
  check_of_matrix(t2, ab);

  const auto pe = lm::mvpowerexp_distrib(lm::common_scale_structure(lm::ar1_correlation()));
  CHECK(name_list(pe, ab) == "a.mu b.mu sd correlation beta");
  check_of_matrix(pe, ab);

  const auto g = lm::named_distrib("gaussian1");
  const auto cop = lm::copula_distrib(
      {g, g, g}, lm::gaussian_coupling(lm::correlation_inverse_structure(lm::graph_correlation({{1, 2}, {2, 3}}))));
  CHECK(name_list(cop, abc) ==
        "a.mu a.sigma b.mu b.sigma c.mu c.sigma precision_correlation[1] precision_correlation[2]");
  check_of_matrix(cop, abc);

  const auto chain = lm::correlation_inverse_structure(lm::graph_correlation({{1, 2}, {2, 3}}));
  const auto student = lm::copula_distrib({g, g, g}, lm::student_coupling(chain));
  CHECK(name_list(student, abc) ==
        "a.mu a.sigma b.mu b.sigma c.mu c.sigma precision_correlation[1] precision_correlation[2] nu");
  check_of_matrix(student, abc);

  const auto deviations = lm::mvgaussian2_distrib(lm::scaled_structure(chain));
  CHECK(name_list(deviations, abc) ==
        "a.mu b.mu c.mu sd[a] sd[b] sd[c] precision_correlation[1] precision_correlation[2]");
  check_of_matrix(deviations, abc);
  const auto common = lm::mvstudent2_distrib(lm::common_scale_structure(chain));
  CHECK(name_list(common, abc) == "a.mu b.mu c.mu sd precision_correlation[1] precision_correlation[2] nu");
  check_of_matrix(common, abc);
}

TEST_CASE("vector law: refusals of correlation_inverse and common_scale") {
  const auto g = lm::named_distrib("gaussian1");
  const auto scaled = [](lm::structure_description r) {
    return lm::scaled_structure(lm::correlation_inverse_structure(std::move(r)));
  };
  check_refused(code::not_applicable, "",
                "`mvstudent`: the scales over `correlation_inverse` are standard deviations only in a law whose matrix is "
                "a precision. Use `mvstudent2`",
                [&] { lm::described_parameters(lm::mvstudent_distrib(scaled(lm::graph_correlation({{1, 2}}))), {"a", "b"}); });
  check_refused(code::unsupported_combination, "",
                "`mvgaussian2`: the inverse of its correlation takes the structure `graph_correlation` only. Without "
                "zeros, give the correlation itself",
                [&] { lm::described_parameters(lm::mvgaussian2_distrib(scaled(lm::ar1_correlation())), {"a", "b"}); });
  check_refused(code::unsupported_combination, "",
                "`copula`: the inverse of its correlation takes the structure `graph_correlation` only. Without "
                "zeros, give the correlation itself",
                [&] {
                  lm::described_parameters(
                      lm::copula_distrib({g, g}, lm::gaussian_coupling(
                                                     lm::correlation_inverse_structure(lm::ar1_correlation()))),
                      {"a", "b"});
                });
  check_refused(code::missing_statement, "", "common_scale_structure: one correlation is needed", [&] {
    lm::described_parameters(lm::mvgaussian_distrib({.name = "common_scale"}), {"a", "b", "c"});
  });
}
