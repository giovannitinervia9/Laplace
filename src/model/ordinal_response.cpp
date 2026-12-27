// The ordinal law in a model: see ordinal_response.hpp.
#include "ordinal_response.hpp"

#include "name_list.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

namespace laplace::model::detail_ordinal {

namespace {

using detail_names::quoted;

// a term of an equation, and whether a named value holds it: the equations that read the value share its coefficients
struct leaf {
  const model_term* term;
  bool shared;
};

const term_sum* equation_of(const model_content& m, const described_parameter& p) {
  auto at = m.parameters.find(p.name);
  if (at == m.parameters.end()) at = m.parameters.find(p.bare_name);
  return at != m.parameters.end() && at->second.equation.terms ? &*at->second.equation.terms : nullptr;
}

void collect(const model_content& m, const term_sum& sum, bool shared, std::set<std::string>& open,
             std::vector<leaf>& out) {
  for (const model_term& t : sum.terms) {
    if (const auto* v = std::get_if<value_content>(&t.content)) {
      const auto at = m.values.find(v->value);
      if (at == m.values.end() || !open.insert(v->value).second) continue;
      collect(m, at->second, true, open, out);
      open.erase(v->value);
    } else {
      out.push_back({&t, shared});
    }
  }
}

std::vector<leaf> leaves_of(const model_content& m, const described_parameter& p) {
  static const model_term constant{intercept_content{}};
  const term_sum* eq = equation_of(m, p);
  if (!eq) return {{&constant, false}};
  std::set<std::string> open;
  std::vector<leaf> out;
  collect(m, *eq, false, open, out);
  return out;
}

// Whether the other equation has the same number in its place: the term of a value that it reads too, or the same
// column, coordinate or parameter.
bool in_common(const leaf& t, const std::vector<leaf>& other) {
  if (t.shared) return std::ranges::any_of(other, [&](const leaf& o) { return o.term == t.term; });
  const bool by_value = std::holds_alternative<offset_content>(t.term->content) ||
                        std::holds_alternative<block_coordinate_content>(t.term->content) ||
                        std::holds_alternative<parameter_value_content>(t.term->content) ||
                        std::holds_alternative<recursion_level_content>(t.term->content);
  if (!by_value) return false;
  return std::ranges::any_of(other, [&](const leaf& o) { return *o.term == *t.term; });
}

// Whether a term has mean zero or is zero at the start, so that it does not set two thresholds apart in every row.
bool without_level(const model_term& t) {
  if (const auto* l = std::get_if<linear_content>(&t.content)) return l->options.coding != factor_coding::full;
  return std::holds_alternative<smooth_content>(t.content) ||
         std::holds_alternative<tensor_smooth_content>(t.content) ||
         std::holds_alternative<random_content>(t.content) || std::holds_alternative<penalized_content>(t.content);
}

bool is_cumulative_ordinal(const model_content& m) {
  return m.distrib && is_ordinal(*m.distrib) && options_of(*m.distrib).type == ordinal_comparison::cumulative;
}

std::vector<const described_parameter*> law_parameters_of(const std::vector<described_parameter>& table) {
  std::vector<const described_parameter*> out;
  for (const described_parameter& p : table)
    if (p.role == described_parameter_role::law) out.push_back(&p);
  return out;
}

}  // namespace

std::vector<described_parameter> comparison_parameters(const distrib_parameter& entry, const distrib_description& law,
                                                       const std::vector<std::string>& categories) {
  const ordinal_options o = options_of(law);
  if (!law.reference.empty())
    throw model_error(model_error_code::not_applicable, {},
                      "the categories of `ordinal` are ordered, so it takes no reference");
  if (categories.size() < 2)
    throw model_error(model_error_code::length_mismatch, {},
                      "`ordinal` needs at least two categories, and the response has " +
                          std::to_string(categories.size()));
  const std::string& link_name = o.link.name;
  const bool valid_link = o.link.numbers.empty() &&
                          (link_name == "logit" || link_name == "probit" || link_name == "cauchit" ||
                           link_name == "cloglog" || link_name == "loglog");
  if (!valid_link)
    throw model_error(model_error_code::not_applicable, {},
                      "`ordinal` has the links `logit`, `probit`, `cauchit`, `cloglog` and `loglog`, not " +
                          quoted(link_name));

  std::vector<described_parameter> out;
  out.reserve(categories.size() - 1);
  for (std::size_t k = 0; k + 1 < categories.size(); ++k) {
    described_parameter copy{entry};
    copy.name = entry.name + "[" + std::to_string(k + 1) + "]";
    copy.bare_name = entry.name;
    copy.extent = parameter_extent::one;
    copy.default_link = o.link;
    copy.on_link_scale = true;
    const std::string& a = categories[k];
    const std::string& b = categories[k + 1];
    switch (o.type) {
      case ordinal_comparison::cumulative:
        copy.meaning = o.reverse ? "P(response > " + a + ")" : "P(response <= " + a + ")";
        break;
      case ordinal_comparison::adjacent:
        copy.meaning = o.reverse ? "P(response = " + b + " | " + a + " or " + b + ")"
                                 : "P(response = " + a + " | " + a + " or " + b + ")";
        break;
      case ordinal_comparison::sequential:
        copy.meaning = o.reverse ? "P(response > " + a + " | " + a + " or higher)"
                                 : "P(response = " + a + " | " + a + " or higher)";
        break;
    }
    out.push_back(std::move(copy));
  }
  return out;
}

std::optional<threshold_gap> smallest_threshold_gap(const distrib_description& law,
                                                    const std::vector<double>& predictors, std::size_t comparisons) {
  if (!is_ordinal(law)) return std::nullopt;
  const ordinal_options o = options_of(law);
  if (o.type != ordinal_comparison::cumulative || comparisons < 2) return std::nullopt;
  const std::size_t n_rows = predictors.size() / comparisons;
  std::optional<threshold_gap> best;
  for (std::size_t i = 0; i < n_rows; ++i) {
    const double* eta = predictors.data() + i * comparisons;
    for (std::size_t k = 1; k < comparisons; ++k) {
      const double diff = o.reverse ? eta[k - 1] - eta[k] : eta[k] - eta[k - 1];
      if (!std::isfinite(diff)) continue;
      if (!best || diff < best->value) best = threshold_gap{i, k, diff};
    }
  }
  return best;
}

void check_threshold_start(const distrib_description& law, const std::vector<std::string>& categories,
                           const std::vector<std::int64_t>& rows, const std::vector<double>& predictors) {
  if (categories.size() < 2) return;
  const std::optional<threshold_gap> g = smallest_threshold_gap(law, predictors, categories.size() - 1);
  if (!g || g->value > 0.0) return;
  const std::int64_t row = rows[g->row] + 1;
  throw model_error(model_error_code::missing_statement, {.row = row},
                    "at the start the probability of the category " + quoted(categories[g->category]) +
                        " is not positive in row " + std::to_string(row) +
                        ": the thresholds on its two sides are not in order",
                    "Give each comparison a constant, or other starting values in the option `starts`");
}

void check_threshold_equations(const model_content& m, const std::vector<described_parameter>& table) {
  if (!is_cumulative_ordinal(m)) return;
  const std::vector<const described_parameter*> params = law_parameters_of(table);
  const auto has_setting = [&](const described_parameter& p) {
    return m.distrib->parameters.contains(p.name) ||
           (!p.bare_name.empty() && m.distrib->parameters.contains(p.bare_name));
  };
  const auto separates = [](const std::vector<leaf>& from, const std::vector<leaf>& against) {
    return std::ranges::any_of(from,
                               [&](const leaf& t) { return !in_common(t, against) && !without_level(*t.term); });
  };
  for (std::size_t k = 0; k + 1 < params.size(); ++k) {
    const described_parameter& a = *params[k];
    const described_parameter& b = *params[k + 1];
    if (has_setting(a) || has_setting(b)) continue;
    const std::vector<leaf> la = leaves_of(m, a);
    const std::vector<leaf> lb = leaves_of(m, b);
    if (!separates(la, lb) && !separates(lb, la))
      throw model_error(model_error_code::not_identified, {.parameter = b.name},
                        "nothing sets the thresholds of " + quoted(a.name) + " and " + quoted(b.name) +
                            " apart, and the category between them would have probability zero",
                        "Give each comparison a constant of its own");
  }
}

std::optional<std::string> separate_coefficients_remark(const model_content& m,
                                                        const std::vector<described_parameter>& table) {
  if (!is_cumulative_ordinal(m)) return std::nullopt;
  const std::vector<const described_parameter*> params = law_parameters_of(table);
  if (params.size() < 2) return std::nullopt;
  std::vector<std::vector<leaf>> all;
  all.reserve(params.size());
  for (const described_parameter* p : params) all.push_back(leaves_of(m, *p));
  const auto has_separate = [](const std::vector<leaf>& from, const std::vector<leaf>& against) {
    return std::ranges::any_of(from, [&](const leaf& t) {
      return !in_common(t, against) && !std::holds_alternative<intercept_content>(t.term->content);
    });
  };
  for (std::size_t i = 0; i < all.size(); ++i)
    for (std::size_t j = i + 1; j < all.size(); ++j)
      if (has_separate(all[i], all[j]) || has_separate(all[j], all[i]))
        return "The comparisons of the ordinal law have coefficients of their own besides the constants: the "
               "thresholds are in order in the rows of the fit, and can cross in new ones, where the probabilities "
               "of the categories do not exist.";
  return std::nullopt;
}

std::optional<std::string> meeting_thresholds_text(const distrib_description& law,
                                                   const std::vector<std::string>& categories,
                                                   const std::vector<std::int64_t>& rows,
                                                   const std::vector<double>& predictors) {
  if (categories.size() < 2) return std::nullopt;
  const std::optional<threshold_gap> g = smallest_threshold_gap(law, predictors, categories.size() - 1);
  if (!g || !(g->value < 1e-6)) return std::nullopt;
  const std::int64_t row = rows[g->row] + 1;
  return "The thresholds on the two sides of the category " + quoted(categories[g->category]) + " almost meet in row " +
         std::to_string(row) +
         ": its probability goes to zero there. Coefficients in common between the comparisons, or the category "
         "joined to the one beside it, avoid this.";
}

}  // namespace laplace::model::detail_ordinal
