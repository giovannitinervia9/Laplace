// The law of a block of coefficients from its description: the penalty type it is reduced to, and the names, domains,
// links and settings of its hyperparameters.
#include <laplace/model/block_laws.hpp>

#include "../map_values.hpp"
#include "../structure_parameters.hpp"
#include "../validate_checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {
namespace {

using detail_names::listed_names;
using detail_names::number_text;
using detail_names::quoted;
using detail_structure::infinity;

using code = model_error_code;
using hyper_table = std::vector<block_hyperparameter>;

// ---------------------------------------------------------------- the names of the laws

struct known_law {
  block_law_form form;
  std::string type;            // the name in laplace/distrib/ or laplace/penalty/
  bool kinks = false;          // the penalty has kinks: its hyperparameters are not estimated
  bool takes_location = true;  // false for the ready penalty laws, which are centred at zero, and where the mean is a hyperparameter
};

const std::map<std::string, known_law>& known_laws() {
  using enum block_law_form;
  static const std::map<std::string, known_law> laws = {
      {"mvgaussian", {elliptical, "mvgaussian1"}},
      {"mvgaussian2", {elliptical, "mvgaussian2"}},
      {"mvstudent", {elliptical, "mvstudent_t1"}},
      {"mvstudent2", {elliptical, "mvstudent_t2"}},
      {"mvpowerexp", {elliptical, "mvpowerexp1", true}},
      {"mvpowerexp2", {elliptical, "mvpowerexp2", true}},
      {"group_lasso", {elliptical, "mvpowerexp1", true, false}},
      {"quadratic", {quadratic, "mvgaussian2", false, false}},
      {"ridge", {independent, "gaussian1", false, false}},
      {"lasso", {independent, "laplace2", true, false}},
      {"elastic_net", {independent, "enet", true, false}},
      {"scad", {nonconvex, "scad", true, false}},
      {"mcp", {nonconvex, "mcp", true, false}},
      {"cauchy", {independent, "cauchy"}},
      {"enet", {independent, "enet", true}},
      {"gaussian1", {independent, "gaussian1"}},
      {"gaussian2", {independent, "gaussian2"}},
      {"gaussian3", {independent, "gaussian3"}},
      {"gumbel", {independent, "gumbel"}},
      {"laplace1", {independent, "laplace1", true}},
      {"laplace2", {independent, "laplace2", true}},
      {"logistic", {independent, "logistic"}},
      {"powerexp", {independent, "powerexp", true}},
      {"pseudohuber", {independent, "pseudohuber"}},
      {"skewnormal", {independent, "skewnormal"}},
      {"student_t1", {independent, "student_t1"}},
      {"student_t2", {independent, "student_t2"}}};
  return laws;
}

// The laws of a positive variable u, each with the law of the coefficient b = log(u). They are not in known_laws(), whose
// names are laws on the whole real line.
const std::map<std::string, known_law>& positive_laws() {
  using enum block_law_form;
  static const std::map<std::string, known_law> laws = {{"exponential", {independent, "log_gamma1", false, false}},
                                                        {"gamma1", {independent, "log_gamma1", false, false}},
                                                        {"lognormal1", {independent, "gaussian2", false, false}},
                                                        {"weibull", {independent, "log_weibull", false, false}}};
  return laws;
}

const known_law& find_law(const distrib_description& law) {
  if (positive_laws().contains(law.name) && law.transformation && *law.transformation != log_map())
    throw model_error(code::unsupported_combination, {},
                      quoted(law.name) + " is the law of an effect as it is or transformed by `log`, and here the map is " +
                          quoted(law.transformation->name),
                      "Leave the map out, or give `log`: the exponential of the effect has then the law " + quoted(law.name));
  if (const auto at = positive_laws().find(law.name); at != positive_laws().end()) return at->second;
  if (law.name == "gamma2" || law.name == "lognormal2") {
    const std::string same = law.name == "gamma2" ? "gamma1" : "lognormal1";
    throw model_error(code::unsupported_combination, {},
                      quoted(law.name) + " cannot be the law of an effect: its variance depends on its mean on the scale of the search",
                      "Give " + quoted(same) + ", the same law with other parameters");
  }
  if (law.name == "invgauss")
    throw model_error(code::unsupported_combination, {},
                      "`invgauss` cannot be the law of an effect: the law of its logarithm is not in this version",
                      "Give `gamma1`, `lognormal1` or `weibull`");
  const auto at = known_laws().find(law.name);
  if (at != known_laws().end()) return at->second;
  const std::string others = "; the laws of a block are " + listed_names(block_law_names(), law.name);
  if (!distrib_catalogue().contains(law.name))
    throw model_error(code::unknown_name, {}, "there is no law " + quoted(law.name) + others);
  const distrib_catalogue_entry& e = distrib_catalogue().entry(law.name);
  std::string reason = "it has no compiled penalty";
  if (e.takes_margins) reason = "coefficients joined by a copula have no compiled penalty";
  else if (e.kind == distrib_value_kind::discrete) reason = "it is discrete";
  else if (e.support_lower != -infinity || e.support_upper != infinity || !e.support_upper_field.empty())
    reason = "it is not a law on the whole real line";
  throw model_error(code::unsupported_combination, {},
                    quoted(law.name) + " cannot be the law of a block: " + reason + others);
}

// ---------------------------------------------------------------- the hyperparameters of a matrix

block_hyperparameter law_parameter(const distrib_parameter& p) {
  block_hyperparameter h;
  static_cast<distrib_parameter&>(h) = p;
  h.outer_map = p.default_link;
  return h;
}

block_hyperparameter one_scale(std::string name, std::string meaning, map_description outer_map) {
  distrib_parameter p{std::move(name), 0.0, infinity, false, log_map(), std::move(meaning)};
  block_hyperparameter h = law_parameter(p);
  h.outer_map = std::move(outer_map);
  return h;
}

// Every correlation of two coordinates is one number, and that of the autoregression has its atanh as parameter.
structure_description lowered_correlation(const structure_description& s, std::size_t size) {
  return size == 2 && (s.name != "graph_correlation" || !s.edges.empty()) ? ar1_correlation() : s;
}

void add_block_correlation(std::vector<described_parameter>& table, structure_description& s,
                           const std::vector<std::string>& coordinates) {
  if (s.name == "graph_correlation" && coordinates.size() > static_cast<std::size_t>(detail_validate::graph_limit))
    throw model_error(code::capacity_exceeded,
                      {.capacity = exceeded_capacity("graph_coordinates", coordinates.size(),
                                                     detail_validate::graph_limit)},
                      "a graph correlation has at most " + std::to_string(detail_validate::graph_limit) +
                          " coordinates, and here there are " + std::to_string(coordinates.size()));
  // the parameters of the logarithm are named like those of the unrestricted correlation
  std::vector<described_parameter> list;
  detail_structure::add_correlation(list, s.name == "matrix_log_correlation" ? unstructured_correlation() : s, coordinates);
  const structure_description lowered = lowered_correlation(s, coordinates.size());
  if (lowered.name != s.name) {  // the parameters are those of the structure that is compiled
    list.clear();
    detail_structure::add_correlation(list, lowered, coordinates);
  }
  table.insert(table.end(), list.begin(), list.end());
  s = lowered;
}

const structure_description& only_correlation(const structure_description& s) {
  if (s.correlation.size() != 1)
    throw model_error(code::missing_statement, {}, quoted(s.name) + ": one correlation is needed");
  return s.correlation.front();
}

bool is_correlation(const std::string& name) { return name.ends_with("_correlation"); }

// The parameters of the matrix in the order of laplace/pdmat/; `s` becomes the structure that is compiled.
std::vector<described_parameter> matrix_parameters(structure_description& s, const std::vector<std::string>& coordinates) {
  std::vector<described_parameter> table;
  const std::size_t size = coordinates.size();
  if ((is_correlation(s.name) || s.name == "correlation_inverse") && size < 2)
    throw model_error(code::not_applicable, {},
                      quoted(s.name) + " has no parameter with one coordinate: the variance is fixed",
                      "Use the structure `scaled` over it, which adds a scale");
  if (s.name == "scaled" || s.name == "common_scale") {
    structure_description correlation = only_correlation(s);
    if (s.name == "scaled")
      detail_structure::add_scales(table, "sd", "scale, the standard deviation if the law is Gaussian", coordinates);
    else
      detail_structure::add_common_scale(table);
    if (correlation.name == "correlation_inverse") {
      structure_description inner = only_correlation(correlation);
      const std::size_t first = table.size();
      add_block_correlation(table, inner, coordinates);
      for (std::size_t k = first; k < table.size(); ++k)
        table[k].meaning += ", in the correlation that the structure starts from";
      // with one coordinate there is only the scale: any correlation without parameters does
      correlation.correlation.front() = size == 1 ? unstructured_correlation() : std::move(inner);
      s.correlation.front() = std::move(correlation);
    } else {
      add_block_correlation(table, correlation, coordinates);
      if (size == 1) s = diagonal_structure();
      else s.correlation.front() = std::move(correlation);
    }
  } else if (s.name == "correlation_inverse") {
    structure_description correlation = only_correlation(s);
    add_block_correlation(table, correlation, coordinates);
    for (described_parameter& p : table) p.meaning += ", in the correlation that the structure starts from";
    s.correlation.front() = std::move(correlation);
  } else if (s.name == "matrix_log") {
    detail_structure::add_structure(table, unstructured_structure(), coordinates);
    std::size_t k = 0;
    for (std::size_t i = 0; i < size; ++i)
      for (std::size_t j = 0; j <= i; ++j)
        table[k++].meaning = "free coordinate: the entry of the logarithm of the matrix for " + coordinates[i] +
                             (i == j ? "" : " and " + coordinates[j]);
  } else if (is_correlation(s.name)) {
    add_block_correlation(table, s, coordinates);
  } else {
    detail_structure::add_structure(table, s, coordinates);
  }
  return table;
}

// ---------------------------------------------------------------- the settings

void check_value(const distrib_description& law, const block_hyperparameter& h, double v) {
  if (v > h.lower && v < h.upper) return;
  throw model_error(code::invalid_number, {.parameter = h.name},
                    quoted(h.name) + " of " + quoted(law.name) + " cannot be " + number_text(v) +
                        ": its values lie strictly between " + number_text(h.lower) + " and " + number_text(h.upper));
}

void apply_settings(const distrib_description& law, bool kinks, hyper_table& table) {
  for (block_hyperparameter& h : table) {
    auto at = law.parameters.find(h.name);
    if (at == law.parameters.end() && !h.bare_name.empty()) at = law.parameters.find(h.bare_name);
    if (at != law.parameters.end()) h.setting = at->second;
    else if (kinks)
      throw model_error(code::missing_statement, {.parameter = h.name},
                        quoted(h.name) + " of " + quoted(law.name) + " has no value: the penalty has kinks, its "
                                                                     "hyperparameters are not estimated in this version "
                                                                     "and have no default value",
                        "Hold it, or give candidate values and a rule that chooses among them");
    if (kinks && h.setting.state == hyper_state::estimate)
      throw model_error(code::unsupported_combination, {.parameter = h.name},
                        quoted(h.name) + " of " + quoted(law.name) + " cannot be estimated in this version",
                        "Hold it, or give candidate values and a rule that chooses among them");
    const std::size_t count = h.setting.values.size();
    const int grids = h.setting.grid.has_value() + h.setting.data_grid.has_value();
    const bool fits = h.setting.state == hyper_state::estimate ? count == 0
                      : h.setting.state == hyper_state::hold   ? count == 1
                                                               : grids + (count > 0) == 1;
    if (!fits)
      throw model_error(code::missing_statement, {.parameter = h.name},
                        quoted(h.name) + " of " + quoted(law.name) +
                            ": a held value is one number, and candidates are a list or a grid");
    for (const double v : h.setting.values) check_value(law, h, v);
    if (h.setting.grid) {
      check_value(law, h, h.setting.grid->from);
      check_value(law, h, h.setting.grid->to);
    }
  }
}

// The held location, one number per row of the law; empty when it is zero.
std::vector<double> location_of(const distrib_description& law, bool elliptical, std::size_t rows,
                                const std::vector<std::string>& coordinates) {
  std::vector<double> location(rows, 0.0);
  const auto read = [&](const std::string& name, std::size_t from, std::size_t to) {
    const auto at = law.parameters.find(name);
    if (at == law.parameters.end()) return;
    if (at->second.state != hyper_state::hold || at->second.values.size() != 1)
      throw model_error(code::not_applicable, {.parameter = name},
                        quoted(name) + " of " + quoted(law.name) +
                            " is the location of a block of coefficients, which can only be held",
                        "Put what is common to the coefficients in the equation");
    const double v = at->second.values.front();
    if (!(v > -infinity && v < infinity))
      throw model_error(code::invalid_number, {.parameter = name},
                        quoted(name) + " of " + quoted(law.name) + " must be finite");
    std::fill(location.begin() + static_cast<std::ptrdiff_t>(from), location.begin() + static_cast<std::ptrdiff_t>(to), v);
  };
  read("mu", 0, rows);
  if (elliptical)
    for (std::size_t c = 0; c < rows; ++c) read(coordinates[c] + ".mu", c, c + 1);
  if (std::ranges::all_of(location, [](double v) { return v == 0.0; })) location.clear();
  return location;
}

[[noreturn]] void refuse_name(const distrib_description& law, const std::string& name, const std::vector<std::string>& names) {
  throw model_error(code::unknown_name, {.parameter = name},
                    quoted(law.name) + " has no parameter " + quoted(name) +
                        (names.empty() ? " here: it has none" : "; its parameters are " + listed_names(names, name)));
}

void check_setting_names(const distrib_description& law, bool takes_location, bool elliptical,
                         const hyper_table& table, const std::vector<std::string>& coordinates) {
  std::vector<std::string> names;
  const auto add = [&](const std::string& name) {
    if (!name.empty() && std::ranges::find(names, name) == names.end()) names.push_back(name);
  };
  if (takes_location) add("mu");
  if (takes_location && elliptical)
    for (const std::string& c : coordinates) add(c + ".mu");
  for (const block_hyperparameter& h : table) {
    add(h.bare_name);
    add(h.name);
  }
  for (const auto& [name, setting] : law.parameters)
    if (std::ranges::find(names, name) == names.end()) refuse_name(law, name, names);
}

// Gives the parameters the links of the description. The engine takes any map for a parameter of a law of one number; the
// search moves the free coordinate over the whole real line.
void apply_links(const distrib_description& law, bool takes_location, block_law_form form, hyper_table& table) {
  for (const auto& [name, link] : law.links) {
    if (std::ranges::any_of(table, [&](const block_hyperparameter& h) { return h.name == name || h.bare_name == name; })) continue;
    if (takes_location && (name == "mu" || name.ends_with(".mu")))
      throw model_error(code::not_applicable, {.parameter = name},
                        quoted(name) + " of " + quoted(law.name) +
                            " is the location of a block of coefficients, which can only be held, and takes no link");
    std::vector<std::string> names;
    for (const block_hyperparameter& h : table) names.push_back(h.name);
    refuse_name(law, name, names);
  }
  for (block_hyperparameter& h : table) {
    auto at = law.links.find(h.name);
    if (at == law.links.end() && !h.bare_name.empty()) at = law.links.find(h.bare_name);
    if (at == law.links.end()) continue;
    const map_description& link = at->second;
    const std::string of = quoted(h.name) + " of " + quoted(law.name);
    if (h.location && link == h.default_link) continue;
    if (h.location || (form != block_law_form::independent && form != block_law_form::nonconvex))
      throw model_error(code::unsupported_combination, {.parameter = h.name},
                        of + ": the law takes it on the scale of " + quoted(h.default_link.name) + ", and no other link",
                        "Leave the link out");
    detail_maps::check_map(link);
    const auto [lower, upper] = detail_maps::map_domain(link);
    if (lower != h.lower || upper != h.upper)
      throw model_error(code::not_applicable, {.parameter = h.name},
                        "the link " + quoted(link.name) + " of " + of + " is defined on " +
                            detail_validate::value_interval{lower, upper}.text() + ", and the values of " + quoted(h.name) +
                            " are " + detail_validate::value_interval{h.lower, h.upper}.text(),
                        "Choose a link with the domain of the parameter, or leave it out");
    if (detail_maps::map_value(link, lower) != -infinity || detail_maps::map_value(link, upper) != infinity)
      throw model_error(code::not_applicable, {.parameter = h.name},
                        "the link " + quoted(link.name) + " of " + of +
                            " does not go from minus infinity to infinity, and the search needs that",
                        "Use " + quoted(h.default_link.name) + ", or leave the link out");
    h.default_link = h.outer_map = link;
    h.link_given = true;
  }
}

// ---------------------------------------------------------------- one law

void check_properties(const distrib_description& law, const known_law& known) {
  if ((law.transformation && !positive_laws().contains(law.name)) || law.truncation || !law.atoms.empty() || law.components)
    throw model_error(code::unsupported_combination, {},
                      quoted(law.name) + ": the law of a block takes no transformation, truncation, point of mass or "
                                         "components in this version");
  if (law.structure && (known.form != block_law_form::elliptical || law.name == "group_lasso"))
    throw model_error(code::not_applicable, {}, quoted(law.name) + " takes no structure");
}

struct one_law {
  block_law_entry entry;
  hyper_table hyperparameters;
  int difference_order = 0;
  int matrices = 0;
};

one_law describe_one(const distrib_description& law, const std::vector<std::string>& coordinates,
                     int difference_order, int matrices) {
  using enum block_law_form;
  const known_law& known = find_law(law);
  check_properties(law, known);
  one_law r{{known.form, known.type, {}, {}, {}}, {}, difference_order, 0};
  hyper_table& table = r.hyperparameters;

  if (law.name == "group_lasso") {
    r.entry.structure = scaled_identity_structure();
    r.entry.constants = {0.5};
    table.push_back(one_scale("sigma", "scale: the penalty of a group is its norm over 2 sigma", identity_map()));
  } else if (law.name == "quadratic") {
    if (matrices < 1)
      throw model_error(code::invalid_number, {}, "`quadratic`: at least one matrix is needed");
    r.matrices = matrices;
    for (int k = 1; k <= matrices; ++k) {
      const std::string label = matrices == 1 ? "" : "[" + std::to_string(k) + "]";
      table.push_back(one_scale("lambda" + label, "weight of the matrix in the precision", identity_map()));
      if (matrices > 1) table.back().bare_name = "lambda";
      table.back().start = block_start_rule::trace_ratio;
    }
  } else if (known.form == elliptical) {
    r.entry.structure = law.structure.value_or(scaled_structure(unstructured_correlation()));
    const std::string name = r.entry.structure.name;
    if (name == "random_walk" || name == "known_precision") {
      if (law.name != "mvgaussian")
        throw model_error(code::not_applicable, {}, quoted(name) + " is a structure of `mvgaussian` only");
      if (name == "random_walk") {
        if (difference_order != 0)
          throw model_error(code::contradictory_statement, {},
                            "`random_walk` is already the law of the differences: no order of differences is given with it");
        r.difference_order = r.entry.structure.order;
        r.entry = {independent, "gaussian1", {}, {}, {}};
        table.push_back(one_scale("sd", "standard deviation of the differences", log_map()));
      } else {
        r.entry = {quadratic, "mvgaussian2", {}, {}, {}};
        r.matrices = 1;
        // the engine keeps the logarithm of the weight of the matrix, 1 / sd^2
        table.push_back(one_scale("sd", "scale: the precision is the matrix over sd^2", affine_map(0.0, -2.0)));
      }
    } else {
      const bool inverse_scales = detail_block::scales_an_inverse(r.entry.structure);
      if (inverse_scales && !known.type.ends_with('2'))
        throw model_error(code::not_applicable, {},
                          quoted(law.name) + ": the scales over `correlation_inverse` are standard deviations only in a law "
                                             "whose matrix is a precision",
                          "Use " + quoted(law.name + "2"));
      std::vector<described_parameter> matrix = matrix_parameters(r.entry.structure, coordinates);
      if (known.type.ends_with('2')) detail_structure::name_as_precision(matrix, inverse_scales);
      for (described_parameter& p : matrix) {
        block_hyperparameter h;
        static_cast<described_parameter&>(h) = std::move(p);
        h.outer_map = identity_map();  // the parameters of a matrix are free already
        table.push_back(std::move(h));
      }
      if (known.type.starts_with("mvstudent"))
        table.push_back(law_parameter({"nu", 0.0, infinity, false, log_map(), "degrees of freedom, common to the coordinates"}));
      if (known.kinks)
        table.push_back(law_parameter({"beta", 0.0, infinity, false, log_map(),
                                       "shape: 1 gives the Gaussian, 1/2 the exponential of minus half the norm"}));
    }
  } else if (known.form == nonconvex) {
    const bool scad = known.type == "scad";
    table.push_back(law_parameter({"lambda", 0.0, infinity, false, log_map(), "rate, the slope of the penalty at zero"}));
    if (scad)
      table.push_back(law_parameter({"a", 1.0, infinity, false, lower_bounded_map(1.0),
                                     "shape: the penalty bends between the distances lambda and a lambda"}));
    else
      table.push_back(law_parameter({"gamma", 0.0, infinity, false, log_map(),
                                     "concavity: the penalty bends up to the distance gamma lambda"}));
  } else if (positive_laws().contains(law.name)) {
    for (const distrib_parameter& p : distrib_catalogue().entry(law.name).parameters) table.push_back(law_parameter(p));
    table.front().outer_map = identity_map();  // the law of b = log(u) has the parameter m = log(mu), or mu for `lognormal1`
    if (law.name == "exponential") r.entry.constants = {1.0};  // a gamma with phi = 1
  } else {
    for (const distrib_parameter& p : distrib_catalogue().entry(known.type).parameters)
      if (!p.location) table.push_back(law_parameter(p));
  }

  const bool vector = known.form == elliptical;
  const bool centred = known.takes_location && r.matrices == 0;
  check_setting_names(law, centred, vector && r.entry.form == elliptical, table, coordinates);
  apply_links(law, centred, r.entry.form, table);
  apply_settings(law, known.kinks, table);
  if (centred && r.difference_order >= 0 && static_cast<std::size_t>(r.difference_order) < coordinates.size())
    r.entry.location = location_of(law, r.entry.form == elliptical,
                                   coordinates.size() - static_cast<std::size_t>(r.difference_order), coordinates);
  return r;
}

// ---------------------------------------------------------------- the block

// The laws of the coordinates joined by a Gaussian law of their normal scores.
void join_laws(const block_description& block, block_law_table& t) {
  constexpr std::size_t limit = 16;  // that of laplace/penalty/normal_score_penalty.hpp
  const std::size_t size = t.coordinates.size();
  if (block.laws.size() < 2)
    throw model_error(code::missing_statement, {}, "a coupling joins one law per coordinate, of at least two coordinates");
  if (size > limit)
    throw model_error(code::capacity_exceeded, {.capacity = exceeded_capacity("coupled_coordinates", size, limit)},
                      "a coupling joins at most " + std::to_string(limit) + " coordinates, and here there are " +
                          std::to_string(size));
  if (!t.weights.empty())
    throw model_error(code::unsupported_combination, {}, "weights and a coupling together have no compiled penalty");
  for (const distrib_description& law : block.laws)
    if (const known_law& known = find_law(law); known.kinks || known.form != block_law_form::independent)
      throw model_error(code::unsupported_combination, {},
                        quoted(law.name) + " cannot be joined by a coupling: its density has a kink",
                        "Use a smooth law, such as `logistic` or `student_t1`");
  for (const block_law_entry& e : t.laws)
    if (!e.constants.empty())
      throw model_error(code::unsupported_combination, {}, "`exponential` cannot be joined by a coupling in this version",
                        "Give `gamma1` with `phi` held at 1, the same law");
  structure_description s = *block.score_correlation;
  if (!is_correlation(s.name))
    throw model_error(code::not_applicable, {},
                      "a coupling of coefficients takes a correlation, and " + quoted(s.name) + " is not one");
  hyper_table table;
  for (described_parameter& p : matrix_parameters(s, t.coordinates)) {
    block_hyperparameter h;
    static_cast<described_parameter&>(h) = std::move(p);
    h.meaning += block.student_coupling ? ", between Student t scores" : ", between normal scores";
    h.outer_map = identity_map();  // the parameters of a matrix are free already
    h.law = -1;
    table.push_back(std::move(h));
  }
  if (block.student_coupling) {
    block_hyperparameter nu;
    static_cast<described_parameter&>(nu) =
        described_parameter{{"nu", 0.0, std::numeric_limits<double>::infinity(), false, log_map(), "degrees of freedom of the copula"}};
    nu.outer_map = log_map();
    nu.law = -1;
    table.push_back(std::move(nu));
  }
  // for the sentences of the checks
  distrib_description coupling = named_distrib(block.student_coupling ? "student_coupling" : "gaussian_coupling");
  coupling.parameters = block.correlation_settings;
  check_setting_names(coupling, false, true, table, t.coordinates);
  apply_settings(coupling, false, table);
  std::ranges::move(table, std::back_inserter(t.hyperparameters));
  t.score_correlation = std::move(s);
}

void check_block(const block_description& block) {
  const std::size_t size = block.coordinates.size();
  if (size == 0) throw model_error(code::missing_statement, {}, "a block needs the names of its coordinates");
  std::set<std::string> seen;
  for (const std::string& c : block.coordinates)
    if (!seen.insert(c).second)
      throw model_error(code::duplicate_name, {}, "the block has two coordinates " + quoted(c));
  if (block.laws.size() != 1 && block.laws.size() != size)
    throw model_error(code::length_mismatch, {},
                      "a block takes one law, or one per coordinate: here there are " +
                          std::to_string(block.laws.size()) + " laws and " + std::to_string(size) + " coordinates");
  if (!block.weights.empty() && block.weights.size() != size)
    throw model_error(code::length_mismatch, {},
                      "a block takes one weight per coordinate: here there are " +
                          std::to_string(block.weights.size()) + " weights and " + std::to_string(size) + " coordinates");
  for (const double w : block.weights)
    if (!(w > 0.0 && w < infinity))
      throw model_error(code::invalid_number, {}, "the weights of a block must be positive, and one is " + number_text(w));
  if (block.difference_order < 0 || block.difference_order > 3)
    throw model_error(code::invalid_number, {},
                      "the order of the differences is " + std::to_string(block.difference_order) +
                          ": the compiled ones are 1, 2 and 3, and 0 is the law of the coefficients themselves");
}

// What the maps are compiled for: a law of independent coordinates, not weighted and differenced together.
void check_map(const block_description& block, const one_law& r) {
  const std::string& name = block.laws.front().name;
  if (positive_laws().contains(name) && (r.difference_order > 0 || !block.weights.empty()))
    throw model_error(code::unsupported_combination, {},
                      quoted(name) + (block.laws.front().transformation ? " transformed by `log`" : "") +
                          " is the law of the coefficients themselves, and takes no " +
                          (r.difference_order > 0 ? "differences" : "weights"));
  const bool separable = r.entry.form == block_law_form::independent || r.entry.form == block_law_form::nonconvex;
  if (!separable && (r.difference_order > 0 || !block.weights.empty()))
    throw model_error(code::unsupported_combination, {},
                      quoted(name) + (r.difference_order > 0 ? " on differences" : " with weights") +
                          " has no compiled penalty: they need a law of independent coordinates, such as `ridge` or "
                          "`lasso`");
  if (r.difference_order > 0 && !block.weights.empty())
    throw model_error(code::unsupported_combination, {},
                      quoted(name) + ": weights and differences together have no compiled penalty");
  if (r.difference_order > 3)
    throw model_error(code::invalid_number, {},
                      "`random_walk` of order " + std::to_string(r.difference_order) + ": the compiled ones are 1, 2 and 3");
  if (static_cast<std::size_t>(r.difference_order) >= block.coordinates.size())
    throw model_error(code::invalid_number, {},
                      "differences of order " + std::to_string(r.difference_order) + " need at least " +
                          std::to_string(r.difference_order + 1) + " coordinates, and the block has " +
                          std::to_string(block.coordinates.size()));
}

// A grid from the data starts at the strength that sets every coefficient to zero: the law must have one, and the penalty
// must have its kink where the coefficients are zero.
void check_data_grids(const block_description& block, const block_law_table& t) {
  static const std::map<std::string, std::string> strengths = {{"lasso", "lambda"},       {"elastic_net", "lambda"},
                                                               {"scad", "lambda"},        {"mcp", "lambda"},
                                                               {"group_lasso", "sigma"},  {"laplace1", "sigma"},
                                                               {"laplace2", "lambda"},    {"enet", "lambda"}};
  for (const block_hyperparameter& h : t.hyperparameters) {
    if (!h.setting.data_grid) continue;
    const std::string& law = block.laws[static_cast<std::size_t>(std::max(h.law, 0))].name;
    const auto strength = strengths.find(law);
    std::string why;
    if (t.laws.size() > 1) why = "each coordinate of the block has a law of its own";
    else if (strength == strengths.end()) why = "no strength of this law sets the coefficients to zero";
    else if (strength->second != h.name) why = "it is not the strength of the law, which is " + quoted(strength->second);
    else if (t.difference_order > 0) why = "the law is on differences, and does not set the coefficients to zero";
    else if (!t.laws.front().location.empty()) why = "the law is centred at a value that is not zero";
    if (!why.empty())
      throw model_error(code::not_applicable, {.parameter = h.name},
                        quoted(h.name) + " of " + quoted(law) + " takes no grid from the data: " + why,
                        "Give the candidates as numbers");
  }
}

}  // namespace

std::vector<std::string> block_law_names() {
  std::vector<std::string> names;
  for (const auto& [name, law] : known_laws()) names.push_back(name);
  return names;
}

std::string why_no_points(const block_law_table& t) {
  if (t.coordinates.size() > 2)
    return "it has " + std::to_string(t.coordinates.size()) + " effects for each level, and the points integrate one or two";
  if (!t.weights.empty() || t.matrices > 0 || t.difference_order > 0) return "it is not the law of the effects of a level";
  // `mvgaussian` with standard deviations, and with a correlation or without, is `gaussian1` for each effect, joined by a
  // Gaussian copula
  const auto takes = [](const block_law_entry& e) {
    if (e.law == "mvgaussian1") {
      const std::string& s = e.structure.name;
      return s == "diagonal" || s == "scaled_identity" ||
             ((s == "scaled" || s == "common_scale") && !detail_block::scales_an_inverse(e.structure));
    }
    const auto smooth = [&](const auto& l) { return l.second.type == e.law && !l.second.kinks; };
    return e.form == block_law_form::independent && ((e.law == "log_gamma1" && e.constants.empty()) || e.law == "log_weibull" || std::ranges::any_of(known_laws(), smooth));
  };
  if (std::ranges::all_of(t.laws, takes)) return {};
  if (std::ranges::any_of(t.laws, [](const block_law_entry& e) { return e.law == "log_gamma1" && !e.constants.empty(); }))
    return "the points do not take the law `exponential` in this version: `gamma1` with `phi` held at 1 is the same law";
  return "the points take effects with a smooth law of one number, such as `gaussian1` or `student_t1`, separate or joined by a "
         "coupling, or `mvgaussian` over standard deviations and a correlation";
}

void check_shared_hyperparameters(const block_hyperparameter& a, const block_hyperparameter& b) {
  if (a.lower == b.lower && a.upper == b.upper && a.default_link == b.default_link && a.outer_map == b.outer_map) return;
  throw model_error(code::unsupported_combination, {.parameter = b.name},
                    quoted(a.name) + " and " + quoted(b.name) +
                        " cannot be one hyperparameter: their laws read it on different scales");
}

block_law_table describe_block_law(const block_description& block) {
  check_block(block);
  block_law_table t{block.coordinates, {}, {}, 0, block.weights, 0};
  if (block.laws.size() == 1) {
    one_law r = describe_one(block.laws.front(), block.coordinates, block.difference_order, block.matrices);
    check_map(block, r);
    t.laws.push_back(std::move(r.entry));
    t.hyperparameters = std::move(r.hyperparameters);
    t.difference_order = r.difference_order;
    t.matrices = r.matrices;
  } else {
    if (block.difference_order != 0)
      throw model_error(code::unsupported_combination, {}, "differences take one law, not one per coordinate");
    for (std::size_t c = 0; c < block.coordinates.size(); ++c) {
      const std::string& label = block.coordinates[c];
      const block_law_form form = find_law(block.laws[c]).form;
      if (form != block_law_form::independent && form != block_law_form::nonconvex)
        throw model_error(code::not_applicable, {},
                          quoted(block.laws[c].name) + " is the law of a whole block, not of the coordinate " +
                              quoted(label));
      one_law r = describe_one(block.laws[c], {label}, 0, 0);
      t.laws.push_back(std::move(r.entry));
      for (block_hyperparameter& h : r.hyperparameters) {
        h.name = label + "." + h.name;
        h.meaning = label + ": " + h.meaning;
        h.law = static_cast<int>(c);
        t.hyperparameters.push_back(std::move(h));
      }
    }
  }
  if (block.score_correlation) join_laws(block, t);
  for (std::size_t a = 0; a < t.hyperparameters.size(); ++a)
    for (std::size_t b = a + 1; b < t.hyperparameters.size(); ++b)
      if (!t.hyperparameters[a].setting.shared_name.empty() &&
          t.hyperparameters[a].setting.shared_name == t.hyperparameters[b].setting.shared_name)
        check_shared_hyperparameters(t.hyperparameters[a], t.hyperparameters[b]);
  check_data_grids(block, t);
  return t;
}

bool has_student_coupling(const block_law_table& table) {
  return table.score_correlation && !table.hyperparameters.empty() && table.hyperparameters.back().law < 0 &&
         table.hyperparameters.back().name == "nu";
}

block_law_table score_law_of_block(const block_law_table& table) {
  if (!table.score_correlation) throw std::logic_error("score_law_of_block: the laws of the block are not joined");
  block_law_table t;
  t.coordinates = table.coordinates;
  t.laws.push_back({.form = block_law_form::elliptical, .law = has_student_coupling(table) ? "mvstudent_t1" : "mvgaussian1",
                    .structure = *table.score_correlation});
  for (const block_hyperparameter& h : table.hyperparameters)
    if (h.law < 0) t.hyperparameters.push_back(h), t.hyperparameters.back().law = 0;
  return t;
}

}  // namespace laplace::model
