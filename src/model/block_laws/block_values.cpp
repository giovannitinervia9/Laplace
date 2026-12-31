// The hyperparameters of a block on their three scales, their starts, and the covariance that they give.
#include "structure_types.hpp"

#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/detail/mvpowerexp_common.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/log_gamma1.hpp>
#include <laplace/distrib/log_weibull.hpp>
#include <laplace/distrib/logistic.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>
#include <laplace/math/bessel_k.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/math/quadrature.hpp>
#include <laplace/model/block_penalties.hpp>

#include "../map_values.hpp"
#include "../name_list.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace laplace::model {
namespace {

using namespace detail_block;
using detail_names::number_text;
using code = model_error_code;
using bijector::scalar_bijector;

// ---------------------------------------------------------------- starts

// What a Gaussian sample of standard deviation sd and mean zero has.
distrib::distrib_sample_summary gaussian_summary(double sd) {
  distrib::distrib_sample_summary s;
  s.variance = sd * sd;
  s.upper_quartile = 0.6744897501960817 * sd;
  s.lower_quartile = -s.upper_quartile;
  s.mean_abs_dev_median = 0.7978845608028654 * sd;
  return s;
}

template <class D>
std::vector<double> law_start(double sd) {
  const auto theta = distrib::distrib_param_values(D{}.start_value(gaussian_summary(sd)));
  std::vector<double> natural;
  for (int j = 1; j < D::n_params; ++j) natural.push_back(theta[j]);
  return natural;
}

// The value whose tail on the side of a normal score has the probability of that score's own tail.
template <class D>
double value_of_score(const D& law, double score) {
  return score <= 0.0 ? distrib::distrib_quantile_from_log(law, math::log_Phi(score))
                      : distrib::distrib_quantile_from_log_upper(law, math::log_Phi(-score));
}

// The root of the generic route takes 30 ms and more, because the law has no cumulative function in closed form. Here, with
// x = sqrt(nu) and sqrt(R) z = x sinh(t), the upper tail at z is int_t^inf cosh(v) exp(-x cosh(v)) dv / (2 K_1(x)). Its
// logarithm is concave in z, so Newton's steps from the centre are past the root after the first and then fall to it.
double value_of_score(const distrib::pseudohuber_distrib& law, double score) {
  if (!(score != 0.0)) return law.mu;
  const double x = std::sqrt(law.nu), slope = std::sqrt(law.bessel_ratio()) / x;
  const double target = math::log_Phi(-std::fabs(score)) + std::log(2.0) + math::log_bessel_k_scaled(1.0, x);
  double z = 0.0;
  for (int step = 0; step < 100; ++step) {
    const double sinh_t = slope * z, cosh_t = std::hypot(1.0, sinh_t), t = std::asinh(sinh_t);
    const double end = std::acosh(cosh_t + 45.0 / x);  // exp(-45) of the integrand is left out
    const double tail =
        math::quad::gauss_legendre_quad<64>([&](double v) { return std::cosh(v) * std::exp(-x * (std::cosh(v) - cosh_t)); }, t, end);
    const double move = (std::log(tail) - x * sinh_t * sinh_t / (1.0 + cosh_t) - target) * tail / slope;
    z += move;
    if (!(std::fabs(move) > 1e-13 * z)) break;
  }
  return law.mu + std::copysign(law.sigma * z, score);
}

// The value of an effect from its normal score, by the logarithm of the nearer tail. A law whose parameters include no
// location takes `natural` as it is.
template <class D>
double law_quantile(double location, const std::vector<double>& natural, double score) {
  std::array<double, static_cast<std::size_t>(D::n_params)> theta{};
  const std::size_t first = natural.size() < theta.size() ? 1 : 0;
  if (natural.size() + first != theta.size())
    throw model_error(code::length_mismatch, {}, "effect_quantile: " + std::to_string(natural.size()) + " parameters given");
  if (first == 1) theta[0] = location;
  std::ranges::copy(natural, theta.begin() + static_cast<std::ptrdiff_t>(first));
  const D law = distrib::distrib_with_params(D{}, theta.data());
  return value_of_score(law, score);
}

// What a law of one number gives to the effects: a new law is one row of known_effect_laws().
struct effect_law_functions {
  std::vector<double> (*start)(double sd);  // the natural values, without the location, from which the search starts
  double (*quantile)(double location, const std::vector<double>& natural, double score);
  std::shared_ptr<const engine::effect_score> (*score)();
};

// The score of the engine with the quantiles above, one of which is much faster than the generic one.
template <class D>
struct score_of_law final : engine::effect_score {
  engine::effect_score_of<D> generic;
  int n_params() const override { return D::n_params; }
  double quantile(const double* theta, double z) const override {
    return value_of_score(distrib::distrib_with_params(D{}, theta), z);
  }
  void orders(const double* theta, double b, engine::effect_score_orders& out) const override { generic.orders(theta, b, out); }
};

template <class D>
std::shared_ptr<const engine::effect_score> law_score() {
  return std::make_shared<score_of_law<D>>();
}

template <class D>
constexpr effect_law_functions functions_of{law_start<D>, law_quantile<D>, law_score<D>};

const std::map<std::string, effect_law_functions>& known_effect_laws() {
  using namespace distrib;
  static const std::map<std::string, effect_law_functions> laws = {
      {"cauchy", functions_of<cauchy_distrib>},           {"gaussian1", functions_of<gaussian1_distrib>},
      {"gaussian2", functions_of<gaussian2_distrib>},     {"gaussian3", functions_of<gaussian3_distrib>},
      {"gumbel", functions_of<gumbel_distrib>},           {"logistic", functions_of<logistic_distrib>},
      {"pseudohuber", functions_of<pseudohuber_distrib>}, {"skewnormal", functions_of<skewnormal_distrib>},
      {"student_t1", functions_of<student_t1_distrib>},   {"student_t2", functions_of<student_t2_distrib>},
      {"log_gamma1", functions_of<log_gamma1_distrib>},   {"log_weibull", functions_of<log_weibull_distrib>}};
  return laws;
}

// The natural values, without the location, of a law whose parameters can be estimated.
std::vector<double> natural_start(const std::string& law, double sd) {
  const auto& laws = known_effect_laws();
  const auto at = laws.find(law);
  return at == laws.end() ? std::vector<double>{} : at->second.start(sd);
}

// ---------------------------------------------------------------- matrices

bool is_precision(const block_law_entry& e) { return e.law.ends_with('2'); }

const block_law_entry& elliptical_entry(const block_law_table& t) {
  if (t.laws.size() != 1 || t.laws.front().form != block_law_form::elliptical)
    throw model_error(code::not_applicable, {},
                      "only a law with a matrix structure has standard deviations and correlations of its own");
  return t.laws.front();
}

void check_free(const block_law_table& t, const std::vector<double>& free) {
  if (free.size() != t.hyperparameters.size())
    throw model_error(code::length_mismatch, {},
                      std::to_string(free.size()) + " free coordinates for " + std::to_string(t.hyperparameters.size()) +
                          " hyperparameters");
}

// The standard deviation of a coordinate over the scale of the law: 1 for a Gaussian. The shape of a power exponential and the
// degrees of freedom nu of a Student t are the last hyperparameter, or a constant. With nu of 2 or less the variance is infinite.
double deviation_factor(const block_law_table& t, const std::vector<double>& free) {
  const block_law_entry& e = t.laws.front();
  const bool student = e.law.starts_with("mvstudent");
  if (!student && !e.law.starts_with("mvpowerexp")) return 1.0;
  const double shape = e.constants.empty() ? hyperparameter_natural_value(t.hyperparameters.back(), free.back()) : e.constants.front();
  if (student) return shape > 2.0 ? std::sqrt(shape / (shape - 2.0)) : std::numeric_limits<double>::infinity();
  return std::sqrt(distrib::detail_mvpowerexp::covariance_factor(static_cast<int>(t.coordinates.size()), shape));
}

// The derivative of deviation_factor() in the free coordinate of the shape, when the shape is the last hyperparameter.
double deviation_factor_d1(const block_law_table& t, const std::vector<double>& free) {
  const block_law_entry& e = t.laws.front();
  const bool student = e.law.starts_with("mvstudent");
  if ((!student && !e.law.starts_with("mvpowerexp")) || !e.constants.empty()) return 0.0;
  const double shape = hyperparameter_natural_value(t.hyperparameters.back(), free.back());
  const double c = deviation_factor(t, free);
  double dc_dshape = 0.0;
  if (student) {
    if (!(shape > 2.0)) return std::numeric_limits<double>::quiet_NaN();
    dc_dshape = -c / (shape * (shape - 2.0));
  } else {
    dc_dshape = distrib::detail_mvpowerexp::covariance_factor_d1(static_cast<int>(t.coordinates.size()), shape) / (2.0 * c);
  }
  return dc_dshape * hyperparameter_natural_derivative(t.hyperparameters.back(), free.back());
}

// Writes into `free` the parameters of the matrix nearest to a packed covariance.
void read_matrix(const block_law_entry& e, int d, std::vector<double> packed, std::vector<double>& free) {
  if (is_precision(e)) {
    std::vector<double> full(static_cast<std::size_t>(d * d));
    bijector::detail_matrix_log::unpack_matrix(d, packed.data(), full.data());
    for (int j = 0; j < d; ++j) {
      std::vector<double> unit(static_cast<std::size_t>(d), 0.0);
      unit[static_cast<std::size_t>(j)] = 1.0;
      const std::vector<double> column = pdmat::detail_pdmat::spd_solve_small(d, full, unit);
      for (int i = j; i < d; ++i) packed[static_cast<std::size_t>(pdmat::packed_index(i, j))] = column[static_cast<std::size_t>(i)];
    }
  }
  with_structure(e.structure, d, [&](const auto& s) { s.params_from_matrix(packed.data(), free.data()); });
}

// Writes into `free` the parameters of the diagonal matrix with the standard deviations `sd`, or `common` where the
// structure has one scale. The scales are written and not read from a matrix, so that they are exactly those asked for,
// however far apart the units of an intercept and of a slope put them.
void start_matrix(const block_law_entry& e, const std::vector<double>& sd, double common, std::vector<double>& free) {
  const int d = static_cast<int>(sd.size());
  const std::string& name = e.structure.name;
  const double sign = is_precision(e) && !scales_an_inverse(e.structure) ? -1.0 : 1.0;
  const auto scale = [&](int i) { return sign * std::log(sd[static_cast<std::size_t>(i)]); };
  if (name == "factor") {
    // each factor gives its first coordinate half the standard deviation: with loadings of zero the criterion would
    // have no slope in them
    std::size_t k = 0;
    for (int i = 0; i < d; ++i)
      for (int j = 0; j <= i && j < e.structure.factors; ++j, ++k)
        if (i == j) free[k] = scale(i) + std::log(0.5);
    for (int i = 0; i < d; ++i) free[k++] = scale(i) + (i < e.structure.factors ? 0.5 * std::log(0.75) : 0.0);
    return;
  }
  std::vector<double> packed(static_cast<std::size_t>(pdmat::packed_size(d)), 0.0);
  for (int i = 0; i < d; ++i) packed[static_cast<std::size_t>(pdmat::packed_index(i, i))] = 1.0;
  with_structure(e.structure, d, [&](const auto& s) { s.params_from_matrix(packed.data(), free.data()); });
  if (name == "scaled_identity" || name == "common_scale") {
    free[0] = sign * std::log(common);
  } else if (name == "diagonal" || name == "scaled") {
    for (int i = 0; i < d; ++i) free[static_cast<std::size_t>(i)] = scale(i);
  } else if (name == "unstructured" || name == "matrix_log") {
    const double power = name == "matrix_log" ? 2.0 : 1.0;  // the logarithm of the matrix, or of its Cholesky factor
    for (int i = 0; i < d; ++i) free[static_cast<std::size_t>(pdmat::packed_index(i, i))] = power * scale(i);
  }
}

}  // namespace

// ---------------------------------------------------------------- the three scales

scalar_bijector scalar_bijector_of(const map_description& m) {
  using map = bijector::scalar_bijector_map;
  static const std::map<std::string, map> names = {
      {"identity", map::identity}, {"log", map::log},         {"exp", map::exp},       {"logit", map::logit},
      {"probit", map::probit},     {"cauchit", map::cauchit}, {"cloglog", map::cloglog}, {"loglog", map::loglog},
      {"inverse", map::inverse},   {"inverse_sq", map::inverse_sq}, {"sqrt", map::sqrt}, {"atanh", map::atanh},
      {"asinh", map::asinh}};
  detail_maps::check_map(m);
  if (const auto at = names.find(m.name); at != names.end()) return scalar_bijector{at->second};
  const double a = m.numbers.front();
  if (m.name == "affine") return scalar_bijector::affine(a, m.numbers[1]);
  if (m.name == "bounded") return scalar_bijector::bounded(a, m.numbers[1]);
  if (m.name == "power") return scalar_bijector::power(a);
  if (m.name == "softplus") return scalar_bijector::softplus(a);
  if (m.name == "lower_bounded") return scalar_bijector::lower_bounded(a);
  if (m.name == "upper_bounded") return scalar_bijector::upper_bounded(a);
  if (m.name == "box_cox") return scalar_bijector::box_cox(a);
  return scalar_bijector::yeo_johnson(a);
}

engine::penalty_hyperparameter engine_hyperparameter(const block_hyperparameter& h) {
  engine::penalty_hyperparameter out{scalar_bijector_of(h.outer_map)};
  // the bound of the engine on one outer step is a length on a logarithmic scale, and another link has other units
  if (h.link_given && h.outer_map.name != "log" && h.outer_map.name != "lower_bounded")
    out.max_outer_step = std::numeric_limits<double>::infinity();
  return out;
}

double hyperparameter_free_value(const block_hyperparameter& h, double natural) {
  return scalar_bijector_of(h.default_link).forward(natural);
}

double hyperparameter_natural_value(const block_hyperparameter& h, double free) {
  return scalar_bijector_of(h.default_link).inverse(free);
}

double hyperparameter_natural_derivative(const block_hyperparameter& h, double free) {
  return scalar_bijector_of(h.default_link).inverse_d1(free);
}

double hyperparameter_engine_value(const block_hyperparameter& h, double natural) {
  if (h.outer_map == h.default_link) return natural;
  return scalar_bijector_of(h.outer_map).inverse(hyperparameter_free_value(h, natural));
}

bool has_effect_quantile(const std::string& law) { return known_effect_laws().contains(law); }

double effect_quantile(const std::string& law, double location, const std::vector<double>& natural, double score) {
  const auto& laws = known_effect_laws();
  const auto at = laws.find(law);
  if (at == laws.end())
    throw model_error(code::not_applicable, {}, "the law " + detail_names::quoted(law) + " has no quantile for an effect");
  return at->second.quantile(location, natural, score);
}

std::shared_ptr<const engine::effect_score> effect_score_of_law(const std::string& law) {
  const auto& laws = known_effect_laws();
  const auto at = laws.find(law);
  if (at == laws.end())
    throw model_error(code::not_applicable, {}, "the law " + detail_names::quoted(law) + " has no normal score");
  return at->second.score();
}

score_form score_form_of(const std::vector<block_law_table>& tables) {
  score_form out;
  const auto add = [&](int table, std::size_t row, int law) {
    block_hyperparameter h = tables[static_cast<std::size_t>(table)].hyperparameters[row];
    h.law = law;
    // the penalty of the scores reads the natural values of the laws, and the logarithm of the mean of a positive effect
    if (law >= 0 && !h.location) h.outer_map = h.default_link;
    out.table.hyperparameters.push_back(std::move(h));
    out.rows.emplace_back(table, static_cast<int>(row));
  };
  // a correlation in the matrix of the block, or what a coupling has
  const auto joins = [](const block_hyperparameter& h) { return h.law < 0 || h.name == "correlation"; };
  for (std::size_t b = 0; b < tables.size(); ++b) {
    const block_law_table& t = tables[b];
    if (const std::string why = why_no_points(t); !why.empty()) throw std::logic_error("score_form_of: " + why);
    const std::size_t size = t.coordinates.size();
    const bool one_each = t.laws.size() == size;
    std::vector<std::size_t> own;
    for (std::size_t k = 0; k < t.hyperparameters.size(); ++k)
      if (!joins(t.hyperparameters[k])) own.push_back(k);
    for (std::size_t i = 0; i < size; ++i) {
      const block_law_entry& e = t.laws[one_each ? i : 0];
      const int law = static_cast<int>(out.table.laws.size());
      const bool vector = e.law == "mvgaussian1";
      const std::vector<double> location = e.location.empty() ? std::vector<double>{} : std::vector<double>{e.location[one_each ? 0 : i]};
      out.table.laws.push_back({.form = block_law_form::independent, .law = vector ? "gaussian1" : e.law, .structure = {},
                                .location = location, .constants = {}});
      out.table.coordinates.push_back(t.coordinates[i]);
      if (vector) add(static_cast<int>(b), own[own.size() == size ? i : 0], law);
      else
        for (const std::size_t k : own)
          if (!one_each || t.hyperparameters[k].law == static_cast<int>(i)) add(static_cast<int>(b), k, law);
    }
  }
  const std::size_t size = out.table.laws.size();
  if (size > 2) throw std::logic_error("score_form_of: more than two effects");
  if (size == 1) {
    out.table.score_correlation = unstructured_correlation();
    return out;
  }
  if (tables.size() == 1)
    for (std::size_t k = 0; k < tables.front().hyperparameters.size(); ++k)
      if (joins(tables.front().hyperparameters[k])) add(0, k, -1);
  if (std::ranges::none_of(out.table.hyperparameters, [](const block_hyperparameter& h) { return h.name == "correlation"; })) {
    block_hyperparameter none;  // separate effects: a correlation held at 0
    static_cast<distrib_parameter&>(none) = {"correlation", -1.0, 1.0, false, atanh_map(), "between normal scores"};
    none.outer_map = identity_map();
    none.law = -1;
    out.table.hyperparameters.push_back(std::move(none));
    out.rows.emplace_back(-1, -1);
  }
  out.table.score_correlation = ar1_correlation();  // of two effects every correlation is one number, with its atanh as parameter
  return out;
}

std::vector<double> block_start_values(const block_law_table& t, const std::vector<double>& sd,
                                       const std::vector<double>& trace_ratios) {
  const std::size_t d = t.coordinates.size();
  if (sd.size() != d)
    throw model_error(code::length_mismatch, {},
                      "block_start_values: " + std::to_string(sd.size()) + " standard deviations for " +
                          std::to_string(d) + " coordinates");
  std::vector<double> scaled = sd;  // those of the coefficients times their weights, of which the law is
  for (std::size_t i = 0; i < d; ++i) {
    if (!(sd[i] > 0.0) || !std::isfinite(sd[i]))
      throw model_error(code::invalid_number, {}, "block_start_values: the standard deviations must be positive");
    if (!t.weights.empty()) scaled[i] *= t.weights[i];
  }
  // one scale for all the coordinates: the root mean square
  double top = 0.0, squares = 0.0;
  for (const double s : scaled) top = std::fmax(top, s);
  for (const double s : scaled) squares += (s / top) * (s / top);
  const double common = top * std::sqrt(squares / static_cast<double>(d));

  std::vector<double> free(t.hyperparameters.size(), 0.0);
  std::size_t first = 0;
  for (std::size_t l = 0; l < t.laws.size(); ++l) {
    const block_law_entry& e = t.laws[l];
    std::size_t count = 0;
    while (first + count < free.size() && t.hyperparameters[first + count].law == static_cast<int>(l)) ++count;
    if (e.form == block_law_form::elliptical) {
      start_matrix(e, sd, common, free);
      if (e.law.starts_with("mvstudent")) {  // the degrees of freedom of a law of one number, whose start is that of a Gaussian sample
        const double nu = natural_start("student_t1", 1.0).back();
        free.back() = hyperparameter_free_value(t.hyperparameters.back(), nu);
      }
    } else if (e.form == block_law_form::independent) {
      std::vector<double> natural = natural_start(e.law, t.laws.size() > 1 ? scaled[l] : common);
      if (count > 0 && t.hyperparameters[first].location) natural.insert(natural.begin(), 1.0);  // the mean of a positive effect
      for (std::size_t k = 0; k < std::min(natural.size(), count); ++k)  // a parameter that the law fixes is no hyperparameter
        free[first + k] = hyperparameter_free_value(t.hyperparameters[first + k], natural[k]);
    } else if (e.form == block_law_form::quadratic && count == 1) {
      free[first] = std::log(common);  // the scale of a known precision; a weight is set below
    }
    first += count;
  }
  if (t.score_correlation) {  // no correlation, on the free scale of its structure
    std::vector<double> packed(static_cast<std::size_t>(pdmat::packed_size(static_cast<int>(d))), 0.0);
    for (int i = 0; i < static_cast<int>(d); ++i) packed[static_cast<std::size_t>(pdmat::packed_index(i, i))] = 1.0;
    with_correlation(*t.score_correlation, static_cast<int>(d),
                     [&](const auto& s) { s.params_from_matrix(packed.data(), free.data() + first); });
    // near a Gaussian copula: from small degrees of freedom the search can begin where the criterion has no value
    if (has_student_coupling(t)) free.back() = hyperparameter_free_value(t.hyperparameters.back(), 30.0);
  }
  std::size_t weight = 0;
  for (std::size_t k = 0; k < free.size(); ++k) {
    const block_hyperparameter& h = t.hyperparameters[k];
    const std::size_t ratio = h.start == block_start_rule::trace_ratio ? weight++ : 0;
    if (h.setting.state != hyper_state::estimate) {
      free[k] = hyperparameter_free_value(
          h, h.setting.data_grid ? 1.0 : h.setting.grid ? h.setting.grid->from : h.setting.values.front());
    } else if (h.start == block_start_rule::trace_ratio) {
      if (ratio >= trace_ratios.size())
        throw model_error(code::missing_statement, {.parameter = h.name},
                          detail_names::quoted(h.name) + " starts from the ratio between the trace of the information and that of its "
                                           "matrix, which is not given");
      if (!(trace_ratios[ratio] > 0.0) || !std::isfinite(trace_ratios[ratio]))
        throw model_error(code::invalid_number, {.parameter = h.name},
                          detail_names::quoted(h.name) + " cannot start from the trace ratio " + number_text(trace_ratios[ratio]));
      free[k] = hyperparameter_free_value(h, trace_ratios[ratio]);
    }
  }
  return free;
}

std::vector<double> block_data_grid(const block_law_table& t, const std::vector<std::vector<double>>& gradients,
                                    const std::vector<double>& natural) {
  const auto h = std::ranges::find_if(t.hyperparameters, [](const auto& one) { return one.setting.data_grid.has_value(); });
  if (h == t.hyperparameters.end())
    throw model_error(code::not_applicable, {}, "block_data_grid: no hyperparameter has a grid from the data");
  if (natural.size() != t.hyperparameters.size())
    throw model_error(code::length_mismatch, {},
                      "block_data_grid: " + std::to_string(natural.size()) + " values for " +
                          std::to_string(t.hyperparameters.size()) + " hyperparameters");
  const block_law_entry& e = t.laws.front();
  const bool norms = e.form == block_law_form::elliptical;  // the penalty is the norm of a copy, not a sum of moduli
  double steepest = 0.0;
  for (const std::vector<double>& g : gradients) {
    if (g.size() != t.coordinates.size())
      throw model_error(code::length_mismatch, {},
                        "block_data_grid: " + std::to_string(g.size()) + " derivatives for " +
                            std::to_string(t.coordinates.size()) + " coordinates");
    double norm = 0.0;
    for (std::size_t i = 0; i < g.size(); ++i) {
      if (!std::isfinite(g[i])) throw model_error(code::invalid_number, {}, "block_data_grid: a derivative is not finite");
      const double slope = std::fabs(g[i]) / (t.weights.empty() ? 1.0 : t.weights[i]);
      norm = norms ? std::hypot(norm, slope) : std::fmax(norm, slope);
    }
    steepest = std::fmax(steepest, norm);
  }
  if (!(steepest > 0.0))
    throw model_error(code::not_applicable, {.parameter = h->name},
                      detail_names::quoted(h->name) + " takes no grid from the data: with every coefficient at zero the "
                                                      "log-likelihood has no slope in them, and any strength leaves them there",
                      "Give the candidates as numbers");
  if (e.law == "enet") {  // the kink has slope lambda alpha
    const auto alpha = std::ranges::find(t.hyperparameters, "alpha", &block_hyperparameter::name);
    steepest /= natural[static_cast<std::size_t>(alpha - t.hyperparameters.begin())];
  }
  if (norms) steepest *= 2.0;  // the penalty is the norm over 2 sigma
  const bool scale = norms || e.law == "laplace1";
  const data_spaced_values& grid = *h->setting.data_grid;
  std::vector<double> values;
  for (int k = 0; k < grid.count; ++k) {
    const double strength = steepest * std::pow(grid.ratio, static_cast<double>(k) / (grid.count - 1));
    values.push_back(scale ? 1.0 / strength : strength);
  }
  return values;
}

// ---------------------------------------------------------------- the covariance

block_covariance covariance_of_block(const block_law_table& t, const std::vector<double>& free) {
  const block_law_entry& e = elliptical_entry(t);
  check_free(t, free);
  const int d = static_cast<int>(t.coordinates.size());
  std::vector<double> packed(static_cast<std::size_t>(pdmat::packed_size(d)));
  with_structure(e.structure, d, [&](const auto& s) {
    std::vector<double> w(static_cast<std::size_t>(s.scratch_size()) + 1);
    if (is_precision(e)) s.inverse(free.data(), packed.data(), w.data());
    else s.matrix(free.data(), packed.data(), w.data());
  });
  const auto at = [&](int i, int j) { return packed[static_cast<std::size_t>(pdmat::packed_index(i, j))]; };
  const double factor = deviation_factor(t, free);
  block_covariance c;
  for (int i = 0; i < d; ++i) c.sd.push_back(factor * std::sqrt(at(i, i)));
  for (int i = 0; i < d; ++i)
    for (int j = 0; j < d; ++j)
      c.correlation.push_back(i == j ? 1.0 : at(std::max(i, j), std::min(i, j)) / std::sqrt(at(i, i) * at(j, j)));
  return c;
}

std::vector<double> score_correlation_of_block(const block_law_table& t, const std::vector<double>& free) {
  check_free(t, free);
  const std::size_t d = t.coordinates.size();
  if (t.score_correlation) {
    const block_law_table scores = score_law_of_block(t);
    return covariance_of_block(scores, {free.end() - static_cast<std::ptrdiff_t>(scores.hyperparameters.size()), free.end()})
        .correlation;
  }
  std::vector<double> identity(d * d, 0.0);
  for (std::size_t i = 0; i < d; ++i) identity[i * (d + 1)] = 1.0;
  return identity;
}

std::vector<double> correlation_d1_of_block(const block_law_table& t, const std::vector<double>& free, int k) {
  const block_law_entry& e = elliptical_entry(t);
  check_free(t, free);
  if (k < 0 || static_cast<std::size_t>(k) >= free.size())
    throw std::out_of_range("correlation_d1_of_block: there is no free coordinate " + std::to_string(k));
  const int d = static_cast<int>(t.coordinates.size());
  std::vector<double> out(static_cast<std::size_t>(d * d), 0.0);
  if ((e.structure.name == "scaled" && k < d) || (e.structure.name == "common_scale" && k < 1)) return out;
  with_structure(e.structure, d, [&](const auto& s) {
    if (k >= s.n_params()) return;
    std::vector<double> d1(static_cast<std::size_t>(pdmat::packed_size(d)));
    std::vector<double> w(static_cast<std::size_t>(s.scratch_size()) + 1);
    const int index[1] = {k};
    const bool nonzero = is_precision(e) ? s.inverse_d1(free.data(), index, d1.data(), w.data())
                                         : s.matrix_d1(free.data(), index, d1.data(), w.data());
    if (!nonzero) return;
    std::vector<double> packed(static_cast<std::size_t>(pdmat::packed_size(d)));
    if (is_precision(e)) s.inverse(free.data(), packed.data(), w.data());
    else s.matrix(free.data(), packed.data(), w.data());
    const auto at = [](const std::vector<double>& m, int i, int j) {
      return m[static_cast<std::size_t>(pdmat::packed_index(i, j))];
    };
    for (int i = 1; i < d; ++i) {
      const double mii = at(packed, i, i), dii = at(d1, i, i);
      for (int j = 0; j < i; ++j) {
        const double mjj = at(packed, j, j), djj = at(d1, j, j);
        const double denom = std::sqrt(mii * mjj);
        const double r = at(packed, i, j) / denom;
        const double dr = at(d1, i, j) / denom - 0.5 * r * (dii / mii + djj / mjj);
        out[static_cast<std::size_t>(i * d + j)] = out[static_cast<std::size_t>(j * d + i)] = dr;
      }
    }
  });
  return out;
}

std::vector<double> standard_deviation_d1_of_block(const block_law_table& t, const std::vector<double>& free, int k) {
  const block_law_entry& e = elliptical_entry(t);
  check_free(t, free);
  if (k < 0 || static_cast<std::size_t>(k) >= free.size())
    throw std::out_of_range("standard_deviation_d1_of_block: there is no free coordinate " + std::to_string(k));
  const int d = static_cast<int>(t.coordinates.size());
  const double factor = deviation_factor(t, free);
  if (!std::isfinite(factor))
    return std::vector<double>(static_cast<std::size_t>(d), std::numeric_limits<double>::quiet_NaN());
  std::vector<double> out(static_cast<std::size_t>(d), 0.0);
  with_structure(e.structure, d, [&](const auto& s) {
    std::vector<double> w(static_cast<std::size_t>(s.scratch_size()) + 1);
    std::vector<double> packed(static_cast<std::size_t>(pdmat::packed_size(d)));
    const auto at = [](const std::vector<double>& m, int i, int j) {
      return m[static_cast<std::size_t>(pdmat::packed_index(i, j))];
    };
    if (k < s.n_params()) {
      std::vector<double> d1(static_cast<std::size_t>(pdmat::packed_size(d)));
      const int index[1] = {k};
      const bool nonzero = is_precision(e) ? s.inverse_d1(free.data(), index, d1.data(), w.data())
                                           : s.matrix_d1(free.data(), index, d1.data(), w.data());
      if (!nonzero) return;
      if (is_precision(e)) s.inverse(free.data(), packed.data(), w.data());
      else s.matrix(free.data(), packed.data(), w.data());
      for (int i = 0; i < d; ++i)
        out[static_cast<std::size_t>(i)] = factor * at(d1, i, i) / (2.0 * std::sqrt(at(packed, i, i)));
    } else if (e.constants.empty()) {
      const double df = deviation_factor_d1(t, free);
      if (df == 0.0) return;
      if (is_precision(e)) s.inverse(free.data(), packed.data(), w.data());
      else s.matrix(free.data(), packed.data(), w.data());
      for (int i = 0; i < d; ++i) out[static_cast<std::size_t>(i)] = std::sqrt(at(packed, i, i)) * df;
    }
  });
  return out;
}

void set_block_covariance(const block_law_table& t, const block_covariance& c, std::vector<double>& free) {
  const block_law_entry& e = elliptical_entry(t);
  check_free(t, free);
  const std::size_t size = t.coordinates.size();
  const int d = static_cast<int>(size);
  if (c.sd.size() != size || c.correlation.size() != size * size)
    throw model_error(code::length_mismatch, {},
                      "set_block_covariance: " + std::to_string(size) +
                          " standard deviations and as many rows and columns of correlations are needed");
  std::vector<double> full(size * size);
  for (std::size_t i = 0; i < size; ++i)
    for (std::size_t j = 0; j < size; ++j) full[i * size + j] = c.correlation[i * size + j];
  pdmat::detail_pdmat::fa_cholesky(d, full.data());  // a pivot is not positive when the matrix is not
  bool valid = true;
  for (std::size_t i = 0; i < size; ++i) valid = valid && c.sd[i] > 0.0 && std::isfinite(c.sd[i]) && full[i * size + i] > 0.0;
  if (!valid)
    throw model_error(code::invalid_number, {},
                      "set_block_covariance: the standard deviations must be positive and the correlation matrix "
                      "positive definite");
  const double factor = deviation_factor(t, free);
  if (!std::isfinite(factor))
    throw model_error(code::not_applicable, {.parameter = "nu"},
                      "set_block_covariance: with `nu` of 2 or less the law has no finite standard deviations");
  std::vector<double> packed(static_cast<std::size_t>(pdmat::packed_size(d)));
  for (int i = 0; i < d; ++i)
    for (int j = 0; j <= i; ++j) {
      const std::size_t a = static_cast<std::size_t>(i), b = static_cast<std::size_t>(j);
      packed[static_cast<std::size_t>(pdmat::packed_index(i, j))] =
          c.sd[a] / factor * (c.sd[b] / factor) * c.correlation[a * size + b];
    }
  read_matrix(e, d, std::move(packed), free);
}

}  // namespace laplace::model
