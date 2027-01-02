// The source file of a unit of compiled laws, for who compiles it without CMake. cmake/law_units.cmake writes the units of
// a build; tests/model/test_law_unit_source.cpp compares the two.
#include <laplace/model/law_plugin.hpp>

#include <laplace/model/model_error.hpp>

#include "name_list.hpp"

#include <algorithm>
#include <iterator>
#include <string_view>
#include <utility>
#include <vector>

namespace laplace::model {
namespace {

using detail_names::quoted;

constexpr std::string_view continuous_laws[] = {
    "beta",     "cauchy",     "chisq",      "exponential", "gamma1",      "gamma2",     "gaussian1", "gaussian2",
    "gaussian3", "gumbel",    "invgauss",   "laplace1",    "laplace2",    "logistic",   "lognormal1", "lognormal2",
    "powerexp", "pseudohuber", "skewnormal", "skewt",      "student_t1",  "student_t2", "vonmises",  "weibull"};
constexpr std::string_view discrete_laws[] = {"bernoulli", "betabinom", "binomial", "geometric",
                                              "negbin1",   "negbin2",   "pig",      "poisson"};
constexpr std::string_view laws_of_shares[] = {"multinomial", "dirichlet", "ordinal"};

// the headers of the vector laws with a structure, by the names of the catalogue
constexpr std::pair<std::string_view, std::string_view> structured_laws[] = {
    {"mvgaussian", "mvgaussian1"},   {"mvstudent", "mvstudent_t1"},  {"mvpowerexp", "mvpowerexp1"},
    {"mvgaussian2", "mvgaussian2"},  {"mvstudent2", "mvstudent_t2"}, {"mvpowerexp2", "mvpowerexp2"}};
constexpr std::pair<std::string_view, std::string_view> structures[] = {
    {"unstructured", "unstructured_pdmat<laplace::bijector::log_cholesky_bijector>"},
    {"scaled", "unit_diagonal_scaled_pdmat<laplace::pdmat::unstructured_corr_pdmat>"},
    {"scaledidentity", "scaled_identity_pdmat"},
    {"diagonal", "diagonal_pdmat"},
    {"factor", "factor_analytic_pdmat"},
    {"scaledar1", "unit_diagonal_scaled_pdmat<laplace::pdmat::ar1_pdmat>"},
    {"scaledcompound", "unit_diagonal_scaled_pdmat<laplace::pdmat::compound_symmetry_pdmat>"},
    {"scaledtoeplitz", "unit_diagonal_scaled_pdmat<laplace::pdmat::toeplitz_pdmat>"},
    {"scaledgraph", "unit_diagonal_scaled_pdmat<laplace::pdmat::graph_pdmat>"},
    {"scaledinversegraph",
     "unit_diagonal_scaled_pdmat<laplace::pdmat::unit_diagonal_inverse_pdmat<laplace::pdmat::graph_pdmat>>"}};
constexpr std::pair<std::string_view, std::string_view> correlations[] = {{"unstructured", "unstructured_corr_pdmat"},
                                                                          {"ar1", "ar1_pdmat"},
                                                                          {"compound_symmetry", "compound_symmetry_pdmat"},
                                                                          {"toeplitz", "toeplitz_pdmat"},
                                                                          {"graph", "graph_pdmat"},
                                                                          {"inversegraph", "unit_diagonal_inverse_pdmat<laplace::pdmat::graph_pdmat>"}};

template <std::size_t N>
bool contains(const std::string_view (&names)[N], std::string_view name) {
  return std::ranges::find(names, name) != std::end(names);
}

// the second of the pair whose first is `name`, or nothing
template <std::size_t N>
std::string_view value_of(const std::pair<std::string_view, std::string_view> (&pairs)[N], std::string_view name) {
  for (const auto& [key, value] : pairs)
    if (key == name) return value;
  return {};
}

std::string law_type(std::string_view law) { return "laplace::distrib::" + std::string(law) + "_distrib"; }

std::string include_line(const std::string& header) { return "#include <laplace/" + header + ".hpp>\n"; }

[[noreturn]] void no_such_unit(const std::string& unit) {
  throw model_error(model_error_code::unknown_name, {.unit = unit}, "there is no unit " + quoted(unit),
                    "A unit is named <law>-<kind>, for example `poisson-latent2`");
}

std::vector<std::string_view> split_at_hyphens(std::string_view text) {
  std::vector<std::string_view> parts;
  for (std::size_t from = 0;;) {
    const std::size_t at = text.find('-', from);
    parts.push_back(text.substr(from, at - from));
    if (at == std::string_view::npos) return parts;
    from = at + 1;
  }
}

std::string points_of_mass_type(const std::string& law, std::string_view kind, int count) {
  std::string type = "laplace::distrib::atom_mixture_distrib<" + law;
  for (int k = 0; k < count; ++k) type += ", laplace::distrib::atom_mode::" + std::string(kind);
  return type + ">";
}

// The margin of a copula in the name of a unit: `gamma1`, `gamma1_adjusted` or `gamma1_adjusted2`.
struct margin_points {
  std::string_view law, kind;
  int count = 0;
};
margin_points points_of_margin(std::string_view part) {
  const char last = part.empty() ? ' ' : part.back();
  const bool numbered = last >= '2' && last <= '6';
  const std::string_view name = numbered ? part.substr(0, part.size() - 1) : part;
  for (const std::string_view kind : {"adjusted", "inflated"})
    if (name.size() > kind.size() && name.ends_with(kind) && name[name.size() - kind.size() - 1] == '_')
      return {name.substr(0, name.size() - kind.size() - 1), kind, numbered ? last - '0' : 1};
  return {part, {}, 0};
}

std::string copula_source(const std::string& unit, std::vector<std::string_view> parts) {
  const bool censored = parts[0] == "censored_gaussian_copula";
  if (censored) parts[0] = "gaussian_copula";
  const bool inverse = parts[1] == "inversegraph";  // the matrix of the scores is then a precision
  const std::string scores = std::string(parts[0] == "gaussian_copula" ? "mvgaussian" : "mvstudent_t") + (inverse ? "2" : "1");
  const std::string correlation(value_of(correlations, parts[1]));
  if (correlation.empty() || parts.size() < 3) no_such_unit(unit);
  std::string includes = include_line("model/register_copula") + "\n" + include_line("distrib/" + scores) +
                         include_line("pdmat/" + (inverse ? "graph" : std::string(parts[1]))) +
                         (inverse ? include_line("pdmat/unit_diagonal_inverse") : "");
  std::string type = law_type(scores) + "<laplace::pdmat::" + correlation + ">", names;
  for (std::size_t i = 2; i < parts.size(); ++i) {
    const margin_points points = points_of_margin(parts[i]);
    const bool gaussian = parts[0] == "gaussian_copula", continuous = contains(continuous_laws, points.law);
    const bool discrete = contains(discrete_laws, points.law) && points.law != "binomial" && points.law != "betabinom";
    if (!(continuous || (gaussian && discrete)) || (points.count > 0 && !gaussian) ||
        (continuous && points.kind == "inflated"))
      no_such_unit(unit);
    includes += include_line("distrib/" + std::string(points.law));
    type += ", " + (points.count > 0 ? points_of_mass_type(law_type(points.law), points.kind, points.count)
                                     : law_type(points.law));
    names += (i > 2 ? ", \"" : "\"") + std::string(points.law);
    for (int k = 0; k < points.count; ++k) names += (k > 0 ? ", " : " (") + std::string(points.kind);
    names += points.count > 0 ? ")\"" : "\"";
  }
  return includes + "\nLAPLACE_LAW_FORM_RECORD(\"" + unit + "\")\nnamespace {\n" +
         "[[maybe_unused]] const bool entered = laplace::model::enter_copula_form<" +
         (censored ? "laplace::distrib::mv_censored_distrib<" : "") + "laplace::distrib::elliptical_copula_distrib<" + type +
         (censored ? ">" : "") + ">, laplace::engine::distrib_list>({" + names + "});\n}\n";
}

struct unit_type {
  std::string type;  // empty: there is no such kind for the law
  std::string list = "distrib_list";
};

// the type of a law of one number; `count` is the number at the end of the kind, or 0
unit_type univariate_type(std::string_view law, std::string_view kind, int count) {
  const std::string d = law_type(law);
  const bool continuous = contains(continuous_laws, law), angle = law == "vonmises";
  if (count > 0) {
    const std::string mixture = "laplace::distrib::finite_mixture_distrib<" + d + ", " + std::to_string(count) + ">";
    if (count < 2 || count > 6) return {};
    if (kind == "mixture") return {mixture};
    if (kind == "latent") return {mixture, "latent_class_distrib_list"};
    if (kind == "regime" && count <= 4) return {mixture, "hidden_chain_distrib_list"};
    if (kind == "adjusted" || (kind == "inflated" && !continuous)) return {points_of_mass_type(d, kind, count)};
    return {};
  }
  if (kind == "plain") return {d};
  if (kind == "smooth") return {d, "smooth_distrib_list"};
  if (kind == "response" && continuous) return {d, "response_distrib_list"};
  if (kind == "recursion") return {d, "recursive_distrib_list"};
  if (kind == "windowed" && !angle)
    return {"laplace::distrib::censored_distrib<laplace::distrib::unit_truncated_distrib<" + d + ">>"};
  if (kind == "truncated" && !angle) return {"laplace::distrib::truncated_distrib<" + d + ">"};
  if (kind == "transformed" && continuous && !angle) return {"laplace::distrib::transformed_distrib<" + d + ">"};
  if (kind == "adjusted" || (kind == "inflated" && !continuous)) return {points_of_mass_type(d, kind, 1)};
  return {};
}

}  // namespace

std::string law_unit_source(const std::string& unit) {
  const std::string first_line = "// The unit " + unit + " of Laplace, for a library of compiled laws.\n";
  const std::vector<std::string_view> parts = split_at_hyphens(unit);
  if (parts.size() < 2) no_such_unit(unit);
  if (parts[0] == "gaussian_copula" || parts[0] == "student_copula" || parts[0] == "censored_gaussian_copula") return first_line + copula_source(unit, parts);
  if (parts.size() != 2 || parts[1].empty()) no_such_unit(unit);

  const std::string_view law = parts[0], kind = parts[1];
  std::string header(law), includes;
  unit_type t;
  if (const std::string_view numbered = value_of(structured_laws, law); !numbered.empty()) {
    header = numbered;
    // the scales over the inverse are standard deviations only where the matrix is a precision
    if (const std::string_view matrix = value_of(structures, kind);
        !matrix.empty() && (kind != "scaledinversegraph" || law.ends_with('2')))
      t.type = law_type(numbered) + "<laplace::pdmat::" + std::string(matrix) + ">";
    if (kind != "unstructured" && kind != "scaled") includes = include_line("model/register_structures");
  } else if (contains(laws_of_shares, law)) {
    if (kind == "plain") t.type = law_type(law);
  } else if (contains(continuous_laws, law) || contains(discrete_laws, law)) {
    if (kind == "breakpoint")
      throw model_error(model_error_code::not_applicable, {.unit = unit},
                        "a library of compiled laws does not add the fit of random break-points for a law",
                        "The unit " + quoted(unit) + " goes in LAPLACE_LAW_UNITS when Laplace itself is built");
    const char last = kind.back();
    const bool numbered = last >= '0' && last <= '9';
    t = univariate_type(law, numbered ? kind.substr(0, kind.size() - 1) : kind, numbered ? last - '0' : 0);
    if (numbered && last == '0') t.type.clear();
  }
  if (t.type.empty()) no_such_unit(unit);
  return first_line + include_line(law == "ordinal" ? "model/register_ordinal" : "model/register_law") + includes + "\n" +
         include_line("distrib/" + header) + "\nLAPLACE_REGISTER_LAW_AS(\"" + unit + "\", enter_law_form, \"" +
         std::string(law) + "\", " + t.type + ", laplace::engine::" + t.list + ")\n";
}

}  // namespace laplace::model
