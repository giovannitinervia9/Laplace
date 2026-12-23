#pragma once

// Ready-made nonlinear curves for laplace::engine, each one a formula text for add_formula_node,
// written so that neither the value nor its derivatives cancel. Host only.

#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/pointwise_node.hpp>
#include <laplace/engine/row_model.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_nodes_curves
 * \brief Selects one of the ready-made nonlinear curves in nonlinear_model_table().
 *
 * Each curve's parameters can be fed by any linear predictor (including smooth, random, and
 * penalized terms) or by an earlier node.
 *
 * \see nonlinear_model_entry, nonlinear_model_table(), add_nonlinear_model(), \ref engine
 */
enum class nonlinear_model_kind {
  logistic3,
  logistic4,
  richards5,
  gompertz,
  weibull_growth,
  michaelis_menten,
  hill,
  asymptotic_exponential,
  von_bertalanffy,
  biexponential,
  compartment1,
  gamma_pulse
};

/**
 * \ingroup engine_nodes_curves
 * \brief Description of one natural parameter of a nonlinear curve.
 *
 * \see nonlinear_model_entry, nonlinear_model_default_links(), \ref engine
 */
struct nonlinear_model_parameter {
  std::string name;     ///< parameter identifier in the curve's formula
  bool positive;        ///< true when the parameter is positive and defaults to the log link
  std::string meaning;  ///< plain-text description of the parameter's role
};

/**
 * \ingroup engine_nodes_curves
 * \brief Specification of one ready-made nonlinear curve in nonlinear_model_table().
 *
 * Holds the curve's enumerator, name, cancellation-free formula text in its natural parameters,
 * parameter metadata in the order expected by add_nonlinear_model(), required data columns, and
 * whether the formula also reads `log_t` computed from the last data column via
 * nonlinear_model_log_time().
 *
 * \see nonlinear_model_kind, nonlinear_model_table(), nonlinear_model(), add_nonlinear_model(), \ref engine
 */
struct nonlinear_model_entry {
  nonlinear_model_kind kind;
  std::string name;                                  ///< the enumerator's name
  std::string formula;                               ///< formula text in the natural parameters
  std::vector<nonlinear_model_parameter> parameters; ///< parameters in the order of `values` of add_nonlinear_model()
  std::vector<std::string> data;                     ///< data columns the caller provides, in order
  bool reads_log_time;                               ///< true when the formula also reads `log_t` from the last column
};

/**
 * \ingroup engine_nodes_curves
 * \brief Returns the static table of all ready-made nonlinear curves, in the order of nonlinear_model_kind.
 *
 * \return Const reference to the function-local vector of nonlinear_model_entry records.
 * \see nonlinear_model(), nonlinear_model_kind, \ref engine
 */
inline const std::vector<nonlinear_model_entry>& nonlinear_model_table() {
  static const std::vector<nonlinear_model_entry> table = {
      {
          nonlinear_model_kind::logistic3,
          "logistic3",
          "A * plogis((t - xm) / s)",
          {
              {"A", false, "plateau"},
              {"xm", false, "the t of half the plateau"},
              {"s", true, "scale: the rise from 5 to 95 per cent takes 5.9 s"},
          },
          {"t"},
          false,
      },
      {
          nonlinear_model_kind::logistic4,
          "logistic4",
          "L * plogis((xm - t) / s) + A * plogis((t - xm) / s)",
          {
              {"L", false, "level before the rise"},
              {"A", false, "level after it"},
              {"xm", false, "the t halfway between them"},
              {"s", true, "scale"},
          },
          {"t"},
          false,
      },
      {
          nonlinear_model_kind::richards5,
          "richards5",
          "A * exp(-softplus(log(nu) - (t - xm) / s) / nu) - L * expm1(-softplus(log(nu) - (t - xm) / s) / nu)",
          {
              {"L", false, "level before the rise"},
              {"A", false, "level after it"},
              {"xm", false, "inflection"},
              {"s", true, "scale"},
              {"nu", true, "asymmetry: 1 is the logistic, the limit 0 the Gompertz"},
          },
          {"t"},
          false,
      },
      {
          nonlinear_model_kind::gompertz,
          "gompertz",
          "A * pgumbel((t - xm) / s)",
          {
              {"A", false, "plateau"},
              {"xm", false, "inflection, where the curve is A/e"},
              {"s", true, "scale"},
          },
          {"t"},
          false,
      },
      {
          nonlinear_model_kind::weibull_growth,
          "weibull_growth",
          "L * exp(-exp(h * (log_t - log(b)))) + A * pcloglog(h * (log_t - log(b)))",
          {
              {"L", false, "value at t = 0"},
              {"A", false, "plateau"},
              {"b", true, "the t at which 63 per cent of the change is done"},
              {"h", true, "shape"},
          },
          {"t"},
          true,
      },
      {
          nonlinear_model_kind::michaelis_menten,
          "michaelis_menten",
          "A * x / (K + x)",
          {
              {"A", false, "plateau"},
              {"K", true, "the x of half the plateau"},
          },
          {"x"},
          false,
      },
      {
          nonlinear_model_kind::hill,
          "hill",
          "L * plogis(h * (log(K) - log_t)) + A * plogis(h * (log_t - log(K)))",
          {
              {"L", false, "value at x = 0"},
              {"A", false, "plateau"},
              {"K", true, "the x halfway"},
              {"h", true, "slope"},
          },
          {"x"},
          true,
      },
      {
          nonlinear_model_kind::asymptotic_exponential,
          "asymptotic_exponential",
          "L * exp(-r * t) - A * expm1(-r * t)",
          {
              {"L", false, "value at t = 0"},
              {"A", false, "plateau"},
              {"r", true, "rate"},
          },
          {"t"},
          false,
      },
      {
          nonlinear_model_kind::von_bertalanffy,
          "von_bertalanffy",
          "-A * expm1(-r * (t - t0))",
          {
              {"A", false, "plateau"},
              {"r", true, "rate"},
              {"t0", false, "the t at which the curve is 0"},
          },
          {"t"},
          false,
      },
      {
          nonlinear_model_kind::biexponential,
          "biexponential",
          "A1 * exp(-r1 * t) + A2 * exp(-r2 * t)",
          {
              {"A1", false, "first amplitude"},
              {"r1", true, "first rate"},
              {"A2", false, "second amplitude"},
              {"r2", true, "second rate"},
          },
          {"t"},
          false,
      },
      {
          nonlinear_model_kind::compartment1,
          "compartment1",
          "D * ka / V * t * exp(-Cl / V * t) * exprel((Cl / V - ka) * t)",
          {
              {"ka", true, "absorption rate"},
              {"Cl", true, "clearance"},
              {"V", true, "volume of distribution"},
          },
          {"D", "t"},
          false,
      },
      {
          nonlinear_model_kind::gamma_pulse,
          "gamma_pulse",
          "A * exp(h * (1 + log_t - log(tm) - t / tm))",
          {
              {"A", false, "height of the peak"},
              {"tm", true, "time of the peak"},
              {"h", true, "shape, larger is narrower"},
          },
          {"t"},
          true,
      },
  };
  return table;
}

/**
 * \ingroup engine_nodes_curves
 * \brief Returns the table entry for `kind`.
 *
 * Throws `std::invalid_argument` if `kind` does not name an entry of nonlinear_model_table().
 *
 * \param kind Nonlinear curve selector.
 * \return Const reference to the corresponding nonlinear_model_entry.
 * \see nonlinear_model_table(), nonlinear_model_kind, \ref engine
 */
inline const nonlinear_model_entry& nonlinear_model(nonlinear_model_kind kind) {
  const auto& table = nonlinear_model_table();
  const int idx = static_cast<int>(kind);
  if (idx < 0 || static_cast<std::size_t>(idx) >= table.size())
    throw std::invalid_argument("nonlinear_model: unknown nonlinear_model_kind (" + std::to_string(idx) + ")");
  return table[static_cast<std::size_t>(idx)];
}

/**
 * \ingroup engine_nodes_curves
 * \brief Returns the default parameter links for `kind`: `log` for positive parameters and `identity` otherwise.
 *
 * \param kind Nonlinear curve selector.
 * \return Vector of `bijector::scalar_bijector`, one per parameter in the order of `nonlinear_model(kind).parameters`.
 * \see nonlinear_model(), nonlinear_model_formula(), add_nonlinear_model(), \ref engine
 */
inline std::vector<bijector::scalar_bijector> nonlinear_model_default_links(nonlinear_model_kind kind) {
  const auto& entry = nonlinear_model(kind);
  std::vector<bijector::scalar_bijector> links;
  links.reserve(entry.parameters.size());
  for (const auto& p : entry.parameters) {
    links.push_back(bijector::scalar_bijector{p.positive ? bijector::scalar_bijector_map::log
                                                         : bijector::scalar_bijector_map::identity});
  }
  return links;
}

/**
 * \ingroup engine_nodes_curves
 * \brief Computes the `log_t` data column for curves with `reads_log_time == true`.
 *
 * Returns \f$\log t_i\f$ for \f$t_i > 0\f$ and \f$-10^5\f$ for \f$t_i = 0\f$. At \f$t = 0\f$ the
 * weights \f$\exp(-10^5 h)\f$ underflow to 0 for \f$h > 0.0075\f$, so the curve and all its
 * derivatives take their limits, where \f$\log 0 = -\infty\f$ would give \f$0 \cdot \infty\f$.
 * Throws `std::invalid_argument` naming the index and value if any entry is negative or NaN.
 *
 * \param t Non-negative time (or dose/concentration) column.
 * \return Vector of the same length containing `log(t[i])` or `-1e5`.
 * \see add_nonlinear_model(), nonlinear_model_entry, \ref engine
 */
inline std::vector<double> nonlinear_model_log_time(const std::vector<double>& t) {
  // At t = 0 the weights exp(-1e5 h) underflow to 0 for h > 0.0075, so the curve and all its
  // derivatives take their limits, where log 0 = -inf would give 0 * inf.
  std::vector<double> out(t.size());
  for (std::size_t i = 0; i < t.size(); ++i) {
    const double v = t[i];
    if (!(v >= 0.0)) {
      throw std::invalid_argument("nonlinear_model_log_time: entry at index " + std::to_string(i) + " has value " +
                                  std::to_string(v) + " (must be >= 0)");
    }
    out[i] = (v == 0.0) ? -1e5 : std::log(v);
  }
  return out;
}

namespace detail_nonlinear {

inline bool is_ident_start(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

inline bool is_ident_cont(char c) {
  return is_ident_start(c) || (c >= '0' && c <= '9');
}

inline bool is_plain_log(const bijector::scalar_bijector& b) {
  return b.map == bijector::scalar_bijector_map::log && !b.inverted;
}

inline bool is_identity(const bijector::scalar_bijector& b) {
  return b.map == bijector::scalar_bijector_map::identity;
}

inline bool contains_name(const std::vector<std::string>& names, const std::string& target) {
  for (const auto& s : names) {
    if (s == target) return true;
  }
  return false;
}

inline bool formula_reads_identifier(const std::string& formula, const std::string& name) {
  const std::size_t n = formula.size();
  std::size_t i = 0;
  while (i < n) {
    if (is_ident_start(formula[i])) {
      std::size_t j = i + 1;
      while (j < n && is_ident_cont(formula[j])) ++j;
      if (j - i == name.size() && formula.compare(i, j - i, name) == 0) return true;
      i = j;
    } else {
      ++i;
    }
  }
  return false;
}

}  // namespace detail_nonlinear

/**
 * \ingroup engine_nodes_curves
 * \brief Rewrites a nonlinear curve's formula text for the given parameter links.
 *
 * For each parameter whose link is the plain `log` (`map == scalar_bijector_map::log && !inverted`),
 * every `log(NAME)` becomes `NAME` and every other identifier occurrence of `NAME` becomes
 * `exp(NAME)`, in a single left-to-right scan over identifiers so that substituted `NAME` tokens
 * stay bare and longer identifiers (such as `A1` or `plogis`) are never touched. Parameters with
 * any other link stay unchanged (non-identity, non-log links are applied by a preceding `link`
 * node in add_nonlinear_model()).
 *
 * Throws `std::invalid_argument` if `links.size()` does not equal the curve's parameter count.
 *
 * \param kind Nonlinear curve selector.
 * \param links Link bijector for each parameter, in the order of `nonlinear_model(kind).parameters`.
 * \return Rewritten formula text suitable for `formula::compile_formula` or add_formula_node().
 * \see nonlinear_model(), nonlinear_model_default_links(), add_nonlinear_model(), \ref engine
 */
inline std::string nonlinear_model_formula(nonlinear_model_kind kind,
                                           const std::vector<bijector::scalar_bijector>& links) {
  const auto& entry = nonlinear_model(kind);
  if (links.size() != entry.parameters.size()) {
    throw std::invalid_argument("nonlinear_model_formula: " + entry.name + ": expected " +
                                std::to_string(entry.parameters.size()) + " links, got " +
                                std::to_string(links.size()));
  }
  std::vector<std::string> log_params;
  for (std::size_t j = 0; j < entry.parameters.size(); ++j) {
    if (detail_nonlinear::is_plain_log(links[j])) log_params.push_back(entry.parameters[j].name);
  }
  if (log_params.empty()) return entry.formula;

  const std::string& f = entry.formula;
  const std::size_t n = f.size();
  std::string out;
  out.reserve(n + 32);
  std::size_t i = 0;
  while (i < n) {
    if (detail_nonlinear::is_ident_start(f[i])) {
      std::size_t j = i + 1;
      while (j < n && detail_nonlinear::is_ident_cont(f[j])) ++j;
      const std::string id = f.substr(i, j - i);
      if (id == "log" && j < n && f[j] == '(') {
        std::size_t k = j + 1;
        while (k < n && f[k] == ' ') ++k;
        if (k < n && detail_nonlinear::is_ident_start(f[k])) {
          std::size_t m = k + 1;
          while (m < n && detail_nonlinear::is_ident_cont(f[m])) ++m;
          std::size_t p = m;
          while (p < n && f[p] == ' ') ++p;
          if (p < n && f[p] == ')') {
            const std::string inner = f.substr(k, m - k);
            if (detail_nonlinear::contains_name(log_params, inner)) {
              out += inner;
              i = p + 1;
              continue;
            }
          }
        }
      }
      if (detail_nonlinear::contains_name(log_params, id)) {
        out += "exp(";
        out += id;
        out += ')';
      } else {
        out += id;
      }
      i = j;
    } else {
      out.push_back(f[i]);
      ++i;
    }
  }
  return out;
}

/**
 * \ingroup engine_nodes_curves
 * \brief Appends a ready-made nonlinear curve to `s` via add_formula_node(), returning its value index.
 *
 * Each entry `values[j]` is a model value index (a linear predictor, which may carry smooth,
 * random, or penalized terms, or the output of an earlier node) holding parameter `j` on the scale
 * of its link; `columns` gives the indices in `s.data_column` matching `nonlinear_model(kind).data`.
 * When `links` is empty, nonlinear_model_default_links(kind) is used. For any parameter whose link
 * is neither the plain `log` nor the `identity`, a `pointwise_node` of kind `link` is appended
 * first and its output feeds the formula node. When `reads_log_time` is true,
 * nonlinear_model_log_time() of the last data column in `columns` is pushed onto `s.data_column`
 * and bound as `log_t`; only data columns actually read by the formula are bound.
 *
 * Any program calling this function must link `Laplace::formula`.
 *
 * Throws `std::invalid_argument` (with message starting `add_nonlinear_model: <name>: `) if the
 * count of `values`, `columns`, or non-empty `links` is wrong, or if a column index is out of
 * range; also throws `std::invalid_argument` from nonlinear_model_log_time() if `reads_log_time`
 * is true and the last data column contains a negative or NaN entry.
 *
 * \param s Model specification to append the curve (and any auxiliary link nodes or `log_t` column) to.
 * \param kind Nonlinear curve selector.
 * \param values Model value indices carrying each parameter on the scale of its link.
 * \param columns Indices into `s.data_column` for each entry of `nonlinear_model(kind).data`.
 * \param links Optional parameter links; empty selects nonlinear_model_default_links(kind).
 * \return Value index of the appended formula node (`s.n_predictors + s.nodes.size() - 1`).
 * \see nonlinear_model(), nonlinear_model_formula(), nonlinear_model_default_links(), add_formula_node(), \ref engine
 */
inline int add_nonlinear_model(row_model_spec& s, nonlinear_model_kind kind, const std::vector<int>& values,
                               const std::vector<int>& columns,
                               const std::vector<bijector::scalar_bijector>& links = {}) {
  const auto& entry = nonlinear_model(kind);
  const std::string prefix = "add_nonlinear_model: " + entry.name + ": ";
  if (values.size() != entry.parameters.size()) {
    throw std::invalid_argument(prefix + "expected " + std::to_string(entry.parameters.size()) + " values, got " +
                                std::to_string(values.size()));
  }
  if (columns.size() != entry.data.size()) {
    throw std::invalid_argument(prefix + "expected " + std::to_string(entry.data.size()) + " data columns, got " +
                                std::to_string(columns.size()));
  }
  const std::vector<bijector::scalar_bijector> eff_links =
      links.empty() ? nonlinear_model_default_links(kind) : links;
  if (eff_links.size() != entry.parameters.size()) {
    throw std::invalid_argument(prefix + "expected " + std::to_string(entry.parameters.size()) + " links, got " +
                                std::to_string(eff_links.size()));
  }
  for (std::size_t k = 0; k < columns.size(); ++k) {
    if (columns[k] < 0 || static_cast<std::size_t>(columns[k]) >= s.data_column.size()) {
      throw std::invalid_argument(prefix + "data column index " + std::to_string(columns[k]) +
                                  " is out of range (model has " + std::to_string(s.data_column.size()) +
                                  " data columns)");
    }
  }

  std::vector<double> log_t_col;
  if (entry.reads_log_time) {
    log_t_col = nonlinear_model_log_time(s.data_column[static_cast<std::size_t>(columns.back())]);
  }

  std::vector<std::pair<std::string, int>> param_bindings;
  param_bindings.reserve(entry.parameters.size());
  for (std::size_t j = 0; j < entry.parameters.size(); ++j) {
    int val_idx = values[j];
    if (!detail_nonlinear::is_plain_log(eff_links[j]) && !detail_nonlinear::is_identity(eff_links[j])) {
      pointwise_node nd;
      nd.kind = pointwise_node_kind::link;
      nd.input[0] = values[j];
      nd.link = eff_links[j];
      s.nodes.push_back(nd);
      val_idx = s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
    }
    param_bindings.emplace_back(entry.parameters[j].name, val_idx);
  }

  std::vector<std::pair<std::string, int>> data_bindings;
  for (std::size_t k = 0; k < entry.data.size(); ++k) {
    if (detail_nonlinear::formula_reads_identifier(entry.formula, entry.data[k])) {
      data_bindings.emplace_back(entry.data[k], columns[k]);
    }
  }
  if (entry.reads_log_time) {
    const int log_t_idx = static_cast<int>(s.data_column.size());
    s.data_column.push_back(std::move(log_t_col));
    data_bindings.emplace_back("log_t", log_t_idx);
  }

  const std::string text = nonlinear_model_formula(kind, eff_links);
  return add_formula_node(s, text, param_bindings, data_bindings);
}

}  // namespace laplace::engine
