// validate(), the coefficients that no data can tell apart because two terms of an equation contain the same function.
//
// A penalty decides between two terms wherever it acts. What is left is the part of each term that no penalty reaches:
// the columns of linear_term() and, of a smooth, the functions on which its operator is zero. They are products of
// powers of columns and of waves, so two terms are compared by the names of these functions, without reading the data.
// The constant is not compared: check_sum() refuses a second one, and the lowering takes it out of the smooths.
#include "name_list.hpp"
#include "shared_rules.hpp"
#include "validate_checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <tuple>

namespace laplace::model::detail_validate {

using detail_names::number_text;
using detail_names::quoted;

namespace {

// a product: the power of each factor, by the text of the factor; empty for the constant
using free_function = std::map<std::string, int>;

free_function product(free_function a, const free_function& b) {
  for (const auto& [factor, power] : b) a[factor] += power;
  return a;
}

std::string text(const free_function& f) {
  std::string t;
  for (const auto& [factor, power] : f)
    t += (t.empty() ? "" : " * ") + factor + (power > 1 ? "^" + std::to_string(power) : "");
  return t;
}

std::string joined(const std::vector<std::string>& parts) {
  std::string t;
  for (const std::string& p : parts) t += (t.empty() ? "" : ", ") + p;
  return t;
}

bool is_derivative(const smooth_margin& m) { return !m.penalty || m.penalty->kind == smooth_penalty_kind::derivative; }

// The order of the derivative in the penalty; when it is not said, the one that the lowering takes.
int derivative_order(const smooth_margin& m) {
  if (m.penalty) return m.penalty->order;
  if (m.basis == smooth_basis::fourier) return 2;
  const int highest = m.dimension.value_or(4) - 1;
  return std::min(2, m.degree.value_or(m.basis == smooth_basis::legendre ? highest : std::min(3, highest)));
}

// How many powers of its column a curve has without a penalty, the constant included; a periodic basis has no other.
int free_powers(const smooth_margin& m) {
  if (!is_derivative(m)) return 0;
  return m.basis == smooth_basis::cyclic || m.basis == smooth_basis::fourier ? 1 : derivative_order(m);
}

std::vector<free_function> free_functions(const smooth_margin& m, const std::string& column) {
  std::vector<free_function> f;
  if (free_powers(m) > 0 || (m.penalty && m.penalty->kind == smooth_penalty_kind::harmonic)) f.emplace_back();
  for (int k = 1; k < free_powers(m); ++k) f.push_back({{quoted(column), k}});
  // a wave is in a Fourier basis when a whole number of its periods makes one of the basis; splines only approach it
  if (!is_derivative(m) && m.basis == smooth_basis::fourier && m.period)
    for (int j = 1; j <= m.penalty->harmonics; ++j) {
      const double turns = j * *m.period / m.penalty->period;
      if (turns == std::round(turns) && turns <= (m.dimension.value_or(11) - 1) / 2)
        f.push_back({{"waves of period " + number_text(m.penalty->period / j) + " in " + quoted(column), 1}});
    }
  return f;
}

smooth_margin margin_of(const smooth_options& o) {
  return {o.basis, o.dimension, o.degree, o.penalty, o.period, o.origin};
}

bool holds_any(const model_term& t) { return !t.held_values.empty() || !t.held_coefficients.empty(); }

// the statements that make two smooths the same curve: all but the settings of the hyperparameters
bool same_smooth(const model_term& a, const model_term& b) {
  const auto bare = [](const model_term& t) {
    auto content = t.content;
    if (auto* s = std::get_if<smooth_content>(&content)) s->options.hyper.clear();
    if (auto* s = std::get_if<tensor_smooth_content>(&content)) s->options.hyper.clear();
    return content;
  };
  const bool smooth = std::holds_alternative<smooth_content>(a.content) ||
                      std::holds_alternative<tensor_smooth_content>(a.content);
  return smooth && bare(a) == bare(b);
}

// The free functions of a smooth or tensor smooth, with whether each came from multiplying its constant by `by`.
std::vector<std::pair<free_function, bool>> smooth_free_functions(const model_term& t, const data_table* data) {
  std::vector<free_function> f{{}};
  std::string by;
  if (const auto* s = std::get_if<smooth_content>(&t.content)) {
    f = free_functions(margin_of(s->options), s->column);
    by = s->options.by;
  } else if (const auto* surface = std::get_if<tensor_smooth_content>(&t.content)) {
    std::vector<smooth_margin> margins = surface->options.margins;
    margins.resize(surface->columns.size());
    for (std::size_t m = 0; m < margins.size(); ++m) {
      std::vector<free_function> wider;
      for (const free_function& left : f)
        for (const free_function& right : free_functions(margins[m], surface->columns[m]))
          wider.push_back(product(left, right));
      f = std::move(wider);
    }
    by = surface->options.by;
  } else {
    return {};
  }
  // The curves of the levels of a factor contain the one that is the same in all of them. Without data the column may
  // be a factor or a number.
  if (!by.empty() && (!data || !data->has_column(by))) return {};
  const bool number = !by.empty() && data->kind(by) == column_kind::numeric;
  std::vector<std::pair<free_function, bool>> out;
  for (const free_function& one : f)
    out.emplace_back(number ? product(one, {{quoted(by), 1}}) : one, number && one.empty());
  return out;
}

}  // namespace

void model_check::check_shared_functions(const std::vector<const model_term*>& given, const check_place& at) {
  std::vector<const model_term*> terms;  // each once: a value read twice has one set of coefficients
  for (const model_term* t : given)
    if (std::ranges::find(terms, t) == terms.end()) terms.push_back(t);

  for (const model_term* t : terms) {
    const auto* s = std::get_if<smooth_content>(&t->content);
    if (!s || holds_any(*t) || !data_ || !data_->has_column(s->column) ||
        data_->kind(s->column) != column_kind::numeric)
      continue;
    const bool with_effect = std::ranges::any_of(terms, [&](const model_term* other) {
      const auto* linear = std::get_if<linear_content>(&other->content);
      return linear && !holds_any(*other) && std::ranges::find(linear->columns, s->options.by) != linear->columns.end();
    });
    check_place one = at;
    one.term = term_identifier(*t);
    one.where += ", term " + quoted(one.term);
    on_rows_.push_back([=, this] { check_free_powers(*s, with_effect, one); });
  }

  const auto both = [](const model_term* a, const model_term* b) {
    return quoted(term_identifier(*a)) + " and " + quoted(term_identifier(*b));
  };
  std::set<const model_term*> repeated;
  for (std::size_t j = 0; j < terms.size(); ++j)
    for (std::size_t i = 0; i < j; ++i) {
      if (repeated.contains(terms[i]) || repeated.contains(terms[j])) continue;
      if (same_smooth(*terms[i], *terms[j])) {
        repeated.insert(terms[j]);
        refuse(model_error_code::not_identified, at,
               both(terms[i], terms[j]) + " are the same smooth: the data cannot divide the curve between them",
               "Keep one of them");
        continue;
      }
      const auto* a = std::get_if<random_content>(&terms[i]->content);
      const auto* b = std::get_if<random_content>(&terms[j]->content);
      if (!a || !b || a->grouping != b->grouping || a->options.law != b->options.law) continue;
      for (const std::string& column : a->columns)
        if (std::ranges::find(b->columns, column) != b->columns.end())
          refuse(model_error_code::not_identified, at,
                 both(terms[i], terms[j]) + " both give each level of " + quoted(a->grouping) +
                     " an effect that multiplies " + quoted(column) + ", with the same law: the data cannot divide "
                     "the variance between them",
                 "Keep " + quoted(column) + " in one of them");
    }

  struct carrier {
    std::size_t term;
    bool set_apart;  // a column, or the constant of a curve that the column multiplies: the lowering keeps one of them
  };
  std::map<free_function, std::vector<carrier>> carriers;
  for (std::size_t i = 0; i < terms.size(); ++i) {
    const model_term& t = *terms[i];
    if (const auto* linear = std::get_if<linear_content>(&t.content)) {
      if (!t.held_values.empty()) continue;
      for (const std::string& column : linear->columns)
        if (!t.held_coefficients.contains(column) &&
            (!data_ || (data_->has_column(column) && data_->kind(column) == column_kind::numeric)))
          carriers[{{quoted(column), 1}}].push_back({i, true});
      continue;
    }
    if (holds_any(t) || repeated.contains(&t)) continue;
    for (const auto& [whole, set_apart] : smooth_free_functions(t, data_))
      if (!whole.empty()) carriers[whole].push_back({i, set_apart});
  }

  // one refusal for each set of terms, with all the functions that they share
  std::map<std::vector<std::size_t>, std::vector<std::string>> shared;
  for (const auto& [f, who] : carriers) {
    if (who.size() < 2 || std::ranges::all_of(who, &carrier::set_apart)) continue;
    std::vector<std::size_t> which;
    for (const carrier& c : who)
      if (which.empty() || which.back() != c.term) which.push_back(c.term);
    if (which.size() > 1) shared[which].push_back(text(f));
  }
  for (const auto& [which, functions] : shared) {
    std::vector<std::string> names, linear;
    for (const std::size_t i : which) {
      names.push_back(quoted(term_identifier(*terms[i])));
      if (std::holds_alternative<linear_content>(terms[i]->content)) linear.push_back(names.back());
    }
    const bool one = functions.size() == 1;
    refuse(model_error_code::not_identified, at,
           joined(functions) + (one ? " enters" : " enter") + " more than once without a penalty, in " + joined(names),
           (linear.empty() ? "Leave " + std::string(one ? "it" : "them") + " to one term, and give"
                           : "Take " + joined(functions) + " out of " + joined(linear) + ", or give") +
               " the smooths" + (linear.empty() ? " among the others" : "") +
               " `derivative_penalty(1)`, in each margin of a surface: it leaves only the constant of a curve "
               "without a penalty");
  }
}

void model_check::record_free_coefficients(const std::vector<const model_term*>& terms, const check_place& at) {
  if (std::ranges::none_of(m_.blocks, [](const auto& b) { return detail_shared::is_flat(b.second); })) return;
  const bool has_constant = std::ranges::any_of(terms, [&](const model_term* t) {
    if (std::holds_alternative<intercept_content>(t->content)) return true;
    const auto* linear = std::get_if<linear_content>(&t->content);
    if (!linear || linear->options.coding != factor_coding::full) return false;
    return std::ranges::any_of(linear->columns, [&](const std::string& column) {
      return !data_ || (data_->has_column(column) && data_->kind(column) == column_kind::factor);
    });
  });

  for (const model_term* t : terms) {
    const std::string key = std::to_string(reinterpret_cast<std::uintptr_t>(t));
    if (std::holds_alternative<intercept_content>(t->content)) {
      if (!holds_any(*t)) free_coefficients_[key][{at.where, {}}] += 1.0;
    } else if (const auto* linear = std::get_if<linear_content>(&t->content)) {
      if (!t->held_values.empty()) continue;
      for (const std::string& column : linear->columns) {
        if (t->held_coefficients.contains(column)) continue;
        if (!data_ || (data_->has_column(column) && data_->kind(column) == column_kind::numeric))
          free_coefficients_[key + "|" + column][{at.where, {{quoted(column), 1}}}] += 1.0;
        else if (linear->options.coding == factor_coding::full && data_->has_column(column) &&
                 data_->kind(column) == column_kind::factor)
          free_coefficients_[key + "|" + column][{at.where, {}}] += 1.0;
      }
    } else if (std::holds_alternative<smooth_content>(t->content) ||
               std::holds_alternative<tensor_smooth_content>(t->content)) {
      if (holds_any(*t)) continue;
      for (const auto& one : smooth_free_functions(*t, data_)) {
        if (one.first.empty() && has_constant) continue;
        free_coefficients_[key + "|" + text(one.first)][{at.where, one.first}] += 1.0;
      }
    } else if (const auto* c = std::get_if<block_coordinate_content>(&t->content)) {
      const auto found = m_.blocks.find(c->block);
      if (found == m_.blocks.end() || !detail_shared::is_flat(found->second)) continue;
      const coefficient_block& b = found->second;
      const int copy = c->copy == 0 ? 1 : c->copy;
      const std::string label = (b.copies > 1 ? "copy[" + std::to_string(copy) + "], " : "") + c->coordinate;
      if (b.held_coefficients.contains(label)) continue;
      free_function f;
      for (const std::string& m : c->multipliers) f[quoted(m)] += 1;
      free_coefficients_["block " + c->block + "|" + label][{at.where, std::move(f)}] += c->subtracted ? -1.0 : 1.0;
    }
  }
}

void model_check::check_flat_blocks() {
  if (free_coefficients_.empty()) return;
  using entry_key = std::pair<std::string, free_function>;
  using coeff_vector = std::map<entry_key, double>;
  struct basis_vector {
    entry_key pivot;
    double pivot_value = 0.0;
    coeff_vector entries;
  };
  std::vector<basis_vector> kept;
  const auto reduce_and_keep = [&](coeff_vector v) {
    for (auto it = v.begin(); it != v.end();)
      it = std::fabs(it->second) < 1e-9 ? v.erase(it) : std::next(it);
    for (const basis_vector& b : kept) {
      const auto at = v.find(b.pivot);
      if (at == v.end()) continue;
      const double factor = at->second / b.pivot_value;
      for (const auto& [k, val] : b.entries) {
        double& entry = v[k];
        entry -= factor * val;
        if (std::fabs(entry) < 1e-9) v.erase(k);
      }
    }
    if (v.empty()) return false;
    auto best = v.begin();
    for (auto it = v.begin(); it != v.end(); ++it)
      if (std::fabs(it->second) > std::fabs(best->second)) best = it;
    kept.push_back({best->first, best->second, std::move(v)});
    return true;
  };

  for (const auto& [key, vec] : free_coefficients_)
    if (!key.starts_with("block ")) reduce_and_keep(vec);
  for (const auto& [key, vec] : free_coefficients_) {
    if (!key.starts_with("block ")) continue;
    if (reduce_and_keep(vec)) continue;
    const std::size_t sep = key.find('|');
    const std::string block = key.substr(6, sep - 6);
    const std::string label = key.substr(sep + 1);
    std::vector<std::string> functions;
    for (const auto& item : vec) {
      const std::string name = item.first.second.empty() ? "the constant" : text(item.first.second);
      if (std::ranges::find(functions, name) == functions.end()) functions.push_back(name);
    }
    const std::string list = joined(functions);
    refuse(model_error_code::not_identified, {"block " + quoted(block)},
           "its coefficient " + quoted(label) +
               " has no penalty, and the data cannot tell it from the other coefficients of " + list,
           "Take " + list + " out of the other terms");
  }
}

void model_check::check_free_powers(const smooth_content& c, bool with_effect, const check_place& at) {
  const int order = free_powers(margin_of(c.options));
  const std::string& by = c.options.by;
  if (order < 2 || (!by.empty() && !data_->has_column(by))) return;
  const bool levels = !by.empty() && data_->kind(by) == column_kind::factor;
  // the curve of a level has no constant, so one power less is free unless the factor gives the level its own
  const int needed = levels && !with_effect ? order - 1 : order;
  const std::vector<double>& x = numbers(c.column);
  const std::vector<double>* w = by.empty() ? nullptr : &numbers(by);
  std::map<double, std::set<double>> values;  // by level; one set without a factor
  for (const std::int64_t row : kept_) {
    const auto i = static_cast<std::size_t>(row);
    if (levels || !w || (*w)[i] != 0.0) values[levels ? (*w)[i] : 0.0].insert(x[i]);
  }
  for (const auto& [level, seen] : values) {
    const auto count = static_cast<int>(seen.size());
    if (count >= needed || (by.empty() && count < 2)) continue;  // one value in all the rows: check_varies()
    const std::string label = levels ? data_->labels(by)[static_cast<std::size_t>(level)] : "";
    return refuse(model_error_code::not_identified, at,
                  "column " + quoted(c.column) + " has " + std::to_string(count) + (count == 1 ? " value" : " values") +
                      (levels           ? " in the level " + quoted(label) + " of " + quoted(by)
                       : by.empty()     ? ""
                                        : " where " + quoted(by) + " is not zero") +
                      ", and a curve whose penalty is on the derivative of order " + std::to_string(order) +
                      " needs at least " + std::to_string(needed),
                  "Give it `derivative_penalty(" + std::to_string(count) + ")`", {.column = c.column, .level = label});
  }
}

}  // namespace laplace::model::detail_validate
