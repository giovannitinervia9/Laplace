// The test of each term of a fit with all the others in the model.
//
// A term without a penalty has the Wald statistic. For one with a Gaussian law write b for its coefficients, b^ for their
// estimate, S for the curvature of the penalty and A for the information of the log-likelihood on b once the other coefficients
// are integrated. u = (A + S) b^ has the law N(0, A) when b = 0, whatever the strength of the penalty at which the fit ended.
// The statistic is T = u' (A + c S)^-1 u. A is computed without S, so a very strong penalty leaves its digits. With
// A + s S = L L', s bringing S to the scale of A, and L^-1 (s S) L^-T = Q diag(w) Q', let g = 1 - w and v = Q' L^-1 u: v_i
// has the variance g_i when b = 0, and with c in the unit of s
//
//     T = sum_i v_i^2 / (g_i + c w_i),   of the law of sum_i h_i chi2_1,   h_i = g_i / (g_i + c w_i).
//
// A direction that no penalty reaches has h_i = 1. The others have weights that sum to `penalized_weight`, which fixes c:
// nothing in the kernel is then chosen on the data, and the size is right where the estimated strength would reject too often.
//
// The residual variance of a Gaussian response is estimated with the term in the model, and falls when an absent term takes a
// part of it. With D the residual degrees of freedom of the estimate, the variance without the term is that estimate
// times (D + u'b^) / D, so T / (D + u'b^) is a ratio of two quadratic forms in the same Gaussian numbers, whose law is exact.
#include "coefficient_curvature.hpp"
#include "equation_values.hpp"

#include "../break_point_values.hpp"
#include "../engine_map.hpp"
#include "../fit_setup.hpp"
#include "../lower_smooth.hpp"
#include "row_laws.hpp"

#include <laplace/dense/dense.hpp>
#include <laplace/math/incomplete_gamma.hpp>
#include <laplace/math/weighted_chi_square.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

namespace {

using detail_fit::nan;
using detail_fit::numbers;
using texts = std::vector<std::string>;
using dense_matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
using dense_vector = Kokkos::View<double*, Kokkos::LayoutLeft, Kokkos::HostSpace>;

constexpr double penalized_weight = 2.0;  // measured in docs/numerics.md
constexpr std::size_t largest_term = 2000;
constexpr double rows_for_a_coefficient = 20.0;  // of a term whose test is not corrected for the other parameters

struct term_row {
  std::string equation, term, kind;
  std::vector<int> coordinates;  // the estimated ones
  bool has_law = false;
  double statistic = nan, degrees = nan, p_value = nan;
  std::string reference, method, reason;
};

// L, the lower factor of the matrix `a` by columns; false if it is not positive definite.
bool factorize(const dense_matrix& a) {
  const auto n = static_cast<int>(a.extent(0));
  for (int j = 0; j < n; ++j) {
    for (int k = 0; k < j; ++k)
      for (int i = j; i < n; ++i) a(i, j) -= a(i, k) * a(j, k);
    if (!(a(j, j) > 0.0)) return false;
    const double root = std::sqrt(a(j, j));
    for (int i = j; i < n; ++i) a(i, j) /= root;
  }
  return true;
}

numbers solve_lower(const dense_matrix& l, numbers v) {
  const std::size_t n = v.size();
  for (std::size_t j = 0; j < n; ++j) {
    v[j] /= l(j, j);
    for (std::size_t i = j + 1; i < n; ++i) v[i] -= l(i, j) * v[j];
  }
  return v;
}

// P(sum_i a_i X_i > 0), X_i chi-squared with nu_i degrees of freedom, a_i of both signs: the inversion of the moment
// generating function on the vertical line through the saddle point between zero and the first singularity.
double positive_probability(const numbers& a, const numbers& nu) {
  const double top = std::ranges::max(a);
  if (!(top > 0.0)) return 0.0;
  if (!(std::ranges::min(a) < 0.0)) return 1.0;
  const auto slope = [&](double s) {
    double d = -1.0 / s;
    for (std::size_t i = 0; i < a.size(); ++i) d += nu[i] * a[i] / (1.0 - 2.0 * a[i] * s);
    return d;
  };
  double low = 0.0, high = 0.5 / top;
  for (int k = 0; k < 200 && high - low > 1e-12 * high; ++k) {
    const double s = 0.5 * (low + high);
    (slope(s) < 0.0 ? low : high) = s;
  }
  const double saddle = 0.5 * (low + high);
  const auto value = [&](double t) {
    const std::complex<double> s(saddle, t);
    std::complex<double> k = -std::log(s);
    for (std::size_t i = 0; i < a.size(); ++i) k -= 0.5 * nu[i] * std::log(1.0 - 2.0 * a[i] * s);
    return std::exp(k).real();
  };
  // t = saddle sinh(x): the integrand is analytic in a strip and falls exponentially in x
  double last = nan;
  for (int points = 32; points <= 1 << 14; points *= 2) {
    const double h = 40.0 / points;
    double sum = 0.5 * value(0.0);
    for (int i = 1; i <= points; ++i) {
      const double x = h * i, term = value(saddle * std::sinh(x)) * std::cosh(x);
      sum += term;
      if (std::abs(term) < 1e-18 * std::abs(sum) && x > 3.0) break;
    }
    const double p = sum * h * saddle / 3.14159265358979323846;
    if (std::abs(p - last) <= 1e-10 * std::abs(p)) return std::clamp(p, 0.0, 1.0);
    last = p;
  }
  return nan;
}

std::string kind_of(const lowered_term& t) {
  if (!t.source) return "block";
  const term_content& c = t.source->content;
  if (std::holds_alternative<intercept_content>(c)) return "intercept";
  if (std::holds_alternative<linear_content>(c)) return "linear";
  if (std::holds_alternative<smooth_content>(c)) return "smooth";
  if (std::holds_alternative<tensor_smooth_content>(c)) return "tensor_smooth";
  if (std::holds_alternative<random_content>(c)) return "random";
  if (std::holds_alternative<penalized_content>(c)) return "penalized";
  if (std::holds_alternative<smooth_of_content>(c)) return "smooth_of";
  return "other";
}

// The kinds and the reasons that depend on where a coefficient is, one row for each pair of an equation and a term.
std::vector<term_row> rows_of(const fitted_model_data& d) {
  const auto& all = d.lowered.coordinates;
  std::vector<char> law(all.size(), 0), shared(all.size(), 0), step(all.size(), 0);
  std::vector<const penalized_block*> block(all.size(), nullptr);
  for (const penalized_block& b : d.penalties.blocks)
    for (const std::vector<int>& copy : b.replicates)
      for (const int j : copy) law[static_cast<std::size_t>(j)] = 1, block[static_cast<std::size_t>(j)] = &b;
  std::map<std::pair<std::string, std::string>, const lowered_term*> terms;
  for (const lowered_term& t : d.lowered.terms) {
    terms.try_emplace({t.equation, t.term}, &t);
    for (const int j : t.coordinates) ++shared[static_cast<std::size_t>(j)];  // of every coefficient when one is shared
    if (t.coordinates.empty() && t.grouping < 0)
      for (int j = t.first; j < t.first + t.count; ++j) ++shared[static_cast<std::size_t>(j)];
  }
  std::set<std::string> of_recursion;
  if (d.lowered.recursion) {
    for (const lowered_recursion_coefficient& c : d.lowered.recursion->coefficients) of_recursion.insert(c.equation);
    for (const lowered_recursion_level& l : d.lowered.recursion->levels)
      if (l.constant >= 0) step[static_cast<std::size_t>(l.constant)] = 1;
  }
  const auto of_break_point = [&](const std::string& equation, const std::string& term) {
    return std::ranges::any_of(d.lowered.break_points, [&](const lowered_break_point& b) {
      return (equation == b.equation && term == b.term) || equation.starts_with(b.equation + "." + "position") ||
             equation.starts_with(b.equation + "." + "change") || equation.starts_with(b.equation + "." + "jump");
    });
  };

  std::vector<term_row> out;
  std::map<std::pair<std::string, std::string>, std::size_t> place;
  for (std::size_t j = 0; j < all.size(); ++j) {
    const lowered_coordinate& c = all[j];
    const auto [at, is_new] = place.try_emplace({c.equation, c.term}, out.size());
    if (is_new) out.push_back({.equation = c.equation, .term = c.term, .kind = "other"});
    term_row& r = out[at->second];
    if (is_new) {
      if (const auto t = terms.find({c.equation, c.term}); t != terms.end()) r.kind = kind_of(*t->second);
      if (step[j] || of_recursion.contains(c.equation)) {
        r.kind = "recursion";
        r.reason = "a coefficient of a recursion has no test in this version: "
                   "when its scores have no weight the others are not determined";
      } else if (of_break_point(c.equation, c.term)) {
        r.kind = "break_point";
        r.reason = "a break-point has no place when its change is zero, so its law is not that of a coefficient. The function "
                   "`break_point_test` tests one more break-point";
      } else if (r.kind == "smooth_of") {
        r.reason = "a smooth of a value of the model has no test in this version";
      }
    }
    if (d.roles[j]) r.coordinates.push_back(static_cast<int>(j));
    if (law[j]) r.has_law = true;
    if (!r.reason.empty()) continue;
    if (shared[j] > 1) r.reason = "another term has the same coefficient";
    if (d.closed[j]) r.reason = "it belongs to a component of the law that has closed";
    if (detail_fit::goes_to_infinity(d, j))
      r.reason = "an estimate of the term goes to infinity, where a Wald test does not see its effect. Use a likelihood ratio "
                 "test against the fit without this term";
    if (!law[j]) continue;
    if (detail_fit::has_equations(*block[j])) {
      r.reason = "the variance of its effects changes with the level, and the score test holds for one variance. Use a "
                 "likelihood ratio test against the fit without this term";
      continue;
    }
    for (const block_law_entry& e : block[j]->table.laws) {
      const bool gaussian = e.form == block_law_form::quadratic ||
                            (e.form == block_law_form::elliptical && (e.law == "mvgaussian1" || e.law == "mvgaussian2")) ||
                            (e.form == block_law_form::independent && e.law == "gaussian1");
      if (!gaussian) r.reason = "the law of its coefficients is not Gaussian";
      if (std::ranges::any_of(e.location, [](double m) { return m != 0.0; }))
        r.reason = "the law of its coefficients has a mean other than zero";
    }
  }
  for (term_row& r : out) {
    if (r.coordinates.empty() && r.reason.empty()) r.reason = "all its coefficients are held";
    if (!r.reason.empty() || r.kind != "random") continue;
    const lowered_term* t = terms.at({r.equation, r.term});
    for (const term_row& other : out)
      if (&other != &r && other.equation == r.equation && other.kind == "random" && !other.coordinates.empty() &&
          terms.at({other.equation, other.term})->grouping == t->grouping)
        r.reason = "the variance of `" + other.term + "`, of the same groups, was estimated with this term in the model, and "
                   "is too small without it. Use a likelihood ratio test against the fit without this term";
  }
  return out;
}

void wald_tests(const fitted_model& f, const fitted_model_data& d, std::vector<term_row>& rows) {
  texts names;
  for (const term_row& r : rows)
    if (r.reason.empty() && !r.has_law && std::ranges::find(names, r.term) == names.end()) names.push_back(r.term);
  if (names.empty()) return;
  named_covariance c;
  std::string failure;
  try {
    c = f.covariance(covariance_kind::with_criterion_uncertainty, names);
  } catch (const model_error& e) {
    failure = e.sentence();
  }
  std::map<std::pair<std::string, std::string>, std::vector<std::size_t>> entries;
  if (failure.empty())
    for (std::size_t a = 0; a < c.names.text("term").size(); ++a)
      entries[{c.names.text("equation")[a], c.names.text("term")[a]}].push_back(a);
  const numbers& estimate = d.coefficients.numbers("estimate");
  const std::size_t n = entries.empty() ? 0 : c.names.text("term").size();
  for (term_row& r : rows) {
    if (!r.reason.empty() || r.has_law) continue;
    const auto at = entries.find({r.equation, r.term});
    if (at == entries.end() || at->second.size() != r.coordinates.size()) {
      r.reason = failure.empty() ? "its coefficients have no covariance" : failure;
      continue;
    }
    const std::size_t k = r.coordinates.size();
    dense_matrix v("v", k, k);
    numbers b(k);
    for (std::size_t i = 0; i < k; ++i) {
      b[i] = estimate[static_cast<std::size_t>(r.coordinates[i])];
      for (std::size_t j = 0; j < k; ++j) v(i, j) = c.values[at->second[i] * n + at->second[j]];
    }
    if (!factorize(v)) {
      r.reason = "the covariance of its coefficients has no inverse";
      continue;
    }
    r.statistic = 0.0;
    for (const double z : solve_lower(v, b)) r.statistic += z * z;
    r.degrees = static_cast<double>(k), r.method = "wald", r.reference = "chi-squared(" + std::to_string(k) + ")";
    r.p_value = math::gamma_q(0.5 * r.degrees, 0.5 * r.statistic);
  }
}

// The residual degrees of freedom of a Gaussian response with one variance: of its estimate, and of the data once the
// coefficients of the mean without a law are gone. Not set for another law.
struct residual_degrees {
  double of_estimate = 0.0, of_data = 0.0;
};
// Whether the expected information of the response joins no coefficient of the first parameter to one of the others: its
// location, or a mean with a dispersion of its own.
bool first_parameter_is_apart(const fitted_model_data& d) {
  static const std::set<std::string> laws{"gaussian1", "gaussian2", "gaussian3",  "lognormal1", "gamma1",    "invgauss",
                                          "negbin2",   "pig",       "student_t1", "student_t2", "cauchy",    "logistic",
                                          "laplace1",  "laplace2",  "powerexp",   "pseudohuber", "vonmises"};
  const distrib_description& law = d.lowered.law;
  return laws.contains(law.name) && !law.components && !law.truncation && !law.transformation && law.atoms.empty() &&
         !d.lowered.windowed && d.response_dimension == 1 && !d.lowered.recursion && d.lowered.break_points.empty();
}
std::optional<residual_degrees> residuals_of(const fitted_model_data& d) {
  const std::string& law = d.lowered.law.name;
  if (!first_parameter_is_apart(d) || !(law.starts_with("gaussian") || law == "lognormal1")) return {};
  if (d.observation_count != static_cast<double>(d.plan.rows.size())) return {};  // weights
  std::vector<char> has_law(d.x.size(), 0);
  for (const penalized_block& b : d.penalties.blocks)
    for (const std::vector<int>& copy : b.replicates)
      for (const int j : copy) has_law[static_cast<std::size_t>(j)] = 1;
  int spread = 0;
  residual_degrees out{d.observation_count, d.observation_count};
  for (std::size_t j = 0; j < d.x.size(); ++j) {
    const std::vector<int>& p = d.lowered.coordinates[j].parameters;
    if (std::ranges::find(p, 1) != p.end()) {
      ++spread;
      if (d.lowered.coordinates[j].term != "intercept" || !d.roles[j]) return {};
    } else if (d.roles[j] && !has_law[j]) {
      out.of_data -= 1.0;
      if (*d.roles[j] == coordinate_role::integrated) out.of_estimate -= 1.0;
    }
  }
  if (spread != 1) return {};
  for (const lowered_smooth& s : d.lowered.smooths) {
    const auto& role = d.roles[static_cast<std::size_t>(s.first)];
    if (!role || !has_law[static_cast<std::size_t>(s.first)]) continue;  // held, or counted above
    const double free = detail_lowering::free_function_count(s) * s.curves;
    out.of_data -= free;
    if (*role == coordinate_role::integrated) out.of_estimate -= free;
  }
  return out;
}

// The same for the other laws whose first parameter is apart, by one step of Newton. With the term gone the log-likelihood
// falls by G = u'A^-1 u / 2, and its slope in the other parameters by g G, with g the derivative of log G in them. They move
// by -H^-1 g G, H their information, so the statistic is divided by exp(2 G / D), D = 2 / (g' H^-1 g): for one Gaussian
// variance D is the number of rows. When the score of a row is (y - mu) W, with W its information, g is the derivative of
// log W. For Student's t it is twice the mean of the derivative of the log of the score, weighted by its square, less the
// derivative of log W. Not set where g is not written here, or where one of the others is not a single constant; infinite
// when none of them was estimated.
std::optional<residual_degrees> dispersion_of(const fitted_model_data& d) {
  const std::string& law = d.lowered.law.name;
  const bool dispersion = law == "gamma1" || law == "invgauss";
  if (!first_parameter_is_apart(d) || (!dispersion && law != "negbin2" && law != "student_t1")) return {};
  const std::vector<numbers> read = detail_fit::parameters_of_fit(d);
  const bijector::scalar_bijector mean_link = detail_lowering::engine_map(d.lowered.parameters.front().link);
  std::vector<int> at;  // the coordinates of the others
  numbers slope;        // g
  for (std::size_t j = 0; j < d.x.size(); ++j) {
    const std::vector<int>& p = d.lowered.coordinates[j].parameters;
    if (!d.roles[j] || std::ranges::find(p, 0) != p.end()) continue;
    if (p.size() != 1 || d.lowered.coordinates[j].term != "intercept" || d.lowered.parameters[p.front()].free_scale) return {};
    const double value = read[p.front()].front();
    double g = 0.0;
    if (dispersion) {
      g = -1.0 / value;
    } else if (law == "negbin2") {  // W = 1 / (mu + mu^2 / theta), whose mean over the rows is in the scale of the link
      double all = 0.0;
      for (std::size_t i = 0; i < read[0].size(); ++i) {
        const double mu = read[0][i], of_link = mean_link.inverse_d1(d.link_values[0][i]);
        const double weight = of_link * of_link / (mu + mu * mu / value);
        all += weight, g += weight * mu / (value * (value + mu));
      }
      g /= all;
    } else if (p.front() == 1) {
      const double t = read[2].front();
      g = -2.0 * (t - 1.0) / ((t + 5.0) * value);
    } else {
      g = 1.0 / (value + 1.0) + 1.0 / (value + 3.0) - 2.0 * (value + 2.0) / (value * (value + 5.0));
    }
    at.push_back(static_cast<int>(j));
    slope.push_back(g * detail_lowering::engine_map(d.lowered.parameters[p.front()].link).inverse_d1(d.x[j]));
  }
  constexpr double infinite = std::numeric_limits<double>::infinity();
  if (at.empty()) return residual_degrees{infinite, infinite};
  dense_matrix h("h", at.size(), at.size());
  for (std::size_t e = 0; e < d.information.value.size(); ++e) {
    const auto i = std::ranges::find(at, d.information.row[e]), j = std::ranges::find(at, d.information.column[e]);
    if (i == at.end() || j == at.end()) continue;
    h(i - at.begin(), j - at.begin()) += d.information.value[e];
    if (i != j) h(j - at.begin(), i - at.begin()) += d.information.value[e];
  }
  if (!factorize(h)) return {};
  double v = 0.0;
  for (const double z : solve_lower(h, slope)) v += z * z;
  return residual_degrees{2.0 / v, 2.0 / v};
}

class kernel_test {
 public:
  // Throws the model_error of coefficient_curvature: the same fits have no matrix of the coefficients.
  explicit kernel_test(const fitted_model_data& d) : d_(d), residual_(residuals_of(d)) {
    if (!residual_) residual_ = dispersion_of(d);
    detail_fit::coefficient_curvature{d};
    using engine::detail_inner_curvature::sum;
    engine::symmetric_entries diagonal{.n = static_cast<int>(d.x.size()), .row = {}, .column = {}, .value = {}};
    for (int j = 0; j < diagonal.n; ++j) diagonal.row.push_back(j), diagonal.column.push_back(j), diagonal.value.push_back(0.0);
    curvature_ = sum(sum(diagonal, d.information), d.penalty_curvature);
    for (std::size_t j = 0; j < d.x.size(); ++j) left_out_.push_back(!d.roles[j] || d.at_kink[j] || d.closed[j]);
  }

  void operator()(term_row& r) {
    const std::size_t q = r.coordinates.size();
    const auto parameters = [&](int j) -> const std::vector<int>& {
      return d_.lowered.coordinates[static_cast<std::size_t>(j)].parameters;
    };
    const bool of_mean = std::ranges::all_of(r.coordinates, [&](int j) { return parameters(j) == std::vector<int>{0}; });
    const bool of_others = std::ranges::none_of(r.coordinates, [&](int j) {
      return std::ranges::find(parameters(j), 0) != parameters(j).end();
    });
    // Where the expected information joins the two to nothing, the coefficients of the other parameters are known. The observed
    // information joins them by the score of the term, that is by its own estimate.
    std::vector<char> out = left_out_;
    if (first_parameter_is_apart(d_))
      for (std::size_t j = 0; j < out.size(); ++j) {
        const std::vector<int>& p = d_.lowered.coordinates[j].parameters;
        const bool first = std::ranges::find(p, 0) != p.end();
        if (of_mean ? !first : of_others && p.size() == 1 && first) out[j] = 1;
      }
    if (q > largest_term) {
      r.reason = "it has " + std::to_string(q) + " coefficients, and the test holds " + std::to_string(largest_term);
      return;
    }
    std::map<int, std::size_t> place;
    for (std::size_t i = 0; i < q; ++i) place[r.coordinates[i]] = i;
    // S, and whether the penalty joins the term to another
    dense_matrix s("s", q, q), l("l", q, q);
    for (std::size_t e = 0; e < d_.penalty_curvature.value.size(); ++e) {
      const auto a = place.find(d_.penalty_curvature.row[e]), b = place.find(d_.penalty_curvature.column[e]);
      if (a == place.end() && b == place.end()) continue;
      const double v = d_.penalty_curvature.value[e];
      if (a == place.end() || b == place.end()) {
        const int other = a == place.end() ? d_.penalty_curvature.row[e] : d_.penalty_curvature.column[e];
        if (v == 0.0 || !d_.roles[static_cast<std::size_t>(other)]) continue;
        r.reason = "its coefficients have a correlation with those of another term";
        return;
      }
      s(a->second, b->second) += v;
      if (a->second != b->second) s(b->second, a->second) += v;
    }
    dense_matrix a("a", q, q);
    if (!information(place, std::move(out), a)) {
      r.reason = "the curvature in the other coefficients has no inverse";
      return;
    }
    numbers estimate(q), score(q, 0.0);  // A b + S b: with b = 0 its law is N(0, A), whatever the strength of the penalty
    for (std::size_t i = 0; i < q; ++i) estimate[i] = d_.x[static_cast<std::size_t>(r.coordinates[i])];
    double of_data = 0.0, of_penalty = 0.0, whole = 0.0;
    for (std::size_t i = 0; i < q; ++i) {
      for (std::size_t j = 0; j < q; ++j) score[i] += (a(i, j) + s(i, j)) * estimate[j];
      whole += score[i] * estimate[i], of_data += a(i, i), of_penalty += s(i, i);
    }
    // S in the scale of A: the test does not depend on its strength
    const double scale = of_penalty > 0.0 ? of_data / of_penalty : 0.0;
    for (std::size_t i = 0; i < q; ++i)
      for (std::size_t j = 0; j < q; ++j) l(i, j) = a(i, j) + scale * s(i, j);
    if (!factorize(l)) {
      r.reason = "the data say nothing on some of its coefficients";
      return;
    }
    // L^-1 S L^-T, its eigenvalues in `w` and its vectors in `v`; those of L^-1 A L^-T are 1 - w
    dense_matrix half("half", q, q), white("white", q, q), v("v", q, q);
    for (std::size_t j = 0; j < q; ++j) {
      numbers column(q);
      for (std::size_t i = 0; i < q; ++i) column[i] = scale * s(i, j);
      column = solve_lower(l, std::move(column));
      for (std::size_t i = 0; i < q; ++i) half(j, i) = column[i];
    }
    for (std::size_t j = 0; j < q; ++j) {
      numbers column(q);
      for (std::size_t i = 0; i < q; ++i) column[i] = half(i, j);
      column = solve_lower(l, std::move(column));
      for (std::size_t i = 0; i < q; ++i) white(i, j) = column[i];
    }
    for (std::size_t j = 0; j < q; ++j)
      for (std::size_t i = 0; i < j; ++i) white(i, j) = white(j, i) = 0.5 * (white(i, j) + white(j, i));
    dense_vector w("w", q);
    if (!dense::symmetric_eigen_decomposition(white, w, v).success) {
      r.reason = "the eigenvalues of its penalty were not found";
      return;
    }
    const numbers z = solve_lower(l, score);
    double free = 0.0, t = 0.0;
    numbers square, information, penalty;  // of the directions on which the data say something
    for (std::size_t i = 0; i < q; ++i) {
      double e = 0.0;
      for (std::size_t k = 0; k < q; ++k) e += v(k, i) * z[k];
      const double g = std::min(1.0, 1.0 - w(i));
      if (g < 1e-12) continue;
      if (w(i) < 1e-10) {
        free += 1.0, t += e * e;
      } else {
        square.push_back(e * e), information.push_back(g), penalty.push_back(w(i));
      }
    }
    const auto weights_at = [&](double c) {
      numbers h(square.size());
      for (std::size_t i = 0; i < h.size(); ++i) h[i] = information[i] / (information[i] + c * penalty[i]);
      return h;
    };
    const auto sum = [](const numbers& h) { double all = 0.0; for (const double x : h) all += x; return all; };
    const double aim = std::min(penalized_weight, 0.5 * static_cast<double>(square.size()));
    double low = -80.0, high = 80.0;  // log c
    for (int k = 0; k < 100 && !square.empty(); ++k) {
      const double middle = 0.5 * (low + high);
      (sum(weights_at(std::exp(middle))) > aim ? low : high) = middle;
    }
    numbers h = weights_at(std::exp(0.5 * (low + high))), nu(h.size(), 1.0);
    if (free + static_cast<double>(h.size()) == 0.0) {
      r.reason = "the data say nothing on its coefficients";
      return;
    }
    for (std::size_t i = 0; i < h.size(); ++i) t += square[i] * h[i] / information[i];
    if (free > 0.0) h.push_back(1.0), nu.push_back(free);
    r.method = "score", r.degrees = free + aim;
    double rest = 0.0, data = 0.0;
    if (residual_ && of_mean) {
      data = residual_->of_data + free;
      rest = data - free - static_cast<double>(square.size());
    }
    // The other parameters were estimated with the term in the model. Without a correction the test holds for few coefficients.
    const bool others = std::ranges::any_of(std::views::iota(std::size_t{0}, d_.x.size()), [&](std::size_t j) {
      return d_.roles[j] && std::ranges::none_of(d_.lowered.coordinates[j].parameters, [&](int p) {
        return std::ranges::find(parameters(r.coordinates.front()), p) != parameters(r.coordinates.front()).end();
      });
    });
    if (others && !(rest > 0.0) && rows_for_a_coefficient * static_cast<double>(q) > static_cast<double>(d_.plan.rows.size())) {
      r.reason = "the other parameters of the law were estimated with this term in the model, and with " + std::to_string(q) +
                 " coefficients on " + std::to_string(d_.plan.rows.size()) + " rows the test would find a term that is not "
                 "there too often";
      if (r.kind == "random") r.reason += ". Use a likelihood ratio test against the fit without this term";
      r.statistic = r.degrees = nan, r.method.clear();
      return;
    }
    if (rest > 0.0 && std::isfinite(rest)) {
      const double ratio = t / (residual_->of_estimate + whole);
      r.statistic = ratio * data, r.reference = "ratio of quadratic forms";
      for (double& a : h) a -= ratio;
      h.push_back(-ratio), nu.push_back(rest);
      r.p_value = positive_probability(h, nu);
    } else {
      r.statistic = t, r.reference = "weighted chi-squared";
      const auto p = math::weighted_chi_square_cdf(t, h.data(), nu.data(), static_cast<int>(h.size()));
      r.p_value = p.converged ? p.ccdf : nan;
    }
    if (std::isnan(r.p_value)) r.reason = "the probability of the statistic was not computed";
  }

 private:
  // A: the information of the log-likelihood on the coordinates of `place`, once the others are integrated, but those in `out`
  bool information(const std::map<int, std::size_t>& place, std::vector<char> out, const dense_matrix& a) const {
    const std::size_t n = d_.x.size(), q = place.size();
    std::vector<std::map<std::size_t, double>> cross(q);
    const engine::symmetric_entries& all = d_.information;
    for (std::size_t e = 0; e < all.value.size(); ++e) {
      const auto i = place.find(all.row[e]), j = place.find(all.column[e]);
      if (i != place.end() && j != place.end()) {
        a(i->second, j->second) += all.value[e];
        if (i != j) a(j->second, i->second) += all.value[e];
      } else if (i != place.end() || j != place.end()) {
        const auto [of, other] = i != place.end() ? std::pair{i->second, all.column[e]} : std::pair{j->second, all.row[e]};
        if (!out[static_cast<std::size_t>(other)]) cross[of][static_cast<std::size_t>(other)] += all.value[e];
      }
    }
    for (const auto& [j, i] : place) out[static_cast<std::size_t>(j)] = 1;
    engine::symmetric_entries m = curvature_;  // every column starts with its diagonal
    std::vector<int> start(n + 1, 0);
    for (std::size_t e = 0; e < m.value.size(); ++e) {
      const auto i = static_cast<std::size_t>(m.row[e]), j = static_cast<std::size_t>(m.column[e]);
      ++start[j + 1];
      if (out[i] || out[j]) m.value[e] = i == j ? 1.0 : 0.0;
    }
    for (std::size_t j = 0; j < n; ++j) start[j + 1] += start[j];
    sparse::sparse_ldlt factor;
    if (factor.factorize(static_cast<int>(n), start.data(), m.row.data(), m.value.data()) !=
        sparse::sparse_ldlt_outcome::positive_definite)
      return false;
    for (std::size_t j = 0; j < q; ++j) {
      numbers solved(n, 0.0);
      for (const auto& [k, v] : cross[j]) solved[k] = v;
      factor.solve(solved.data());
      for (std::size_t i = 0; i < q; ++i)
        for (const auto& [k, v] : cross[i]) a(i, j) -= v * solved[k];
    }
    return true;
  }

  const fitted_model_data& d_;
  engine::symmetric_entries curvature_;  // of the log-likelihood and the penalties
  std::vector<char> left_out_;           // held, at a kink or closed
  std::optional<residual_degrees> residual_;
};

// Wald tests of the terms of the equations of hyperparameters, after those of the coefficients.
void add_equation_term_tests(const fitted_model_data& d, std::vector<term_row>& rows) {
  const std::size_t n = d.u.size();
  std::set<int> seen_coords;
  for (const penalized_block& b : d.penalties.blocks) {
    for (std::size_t k = 0; k < b.sources.size(); ++k) {
      const std::vector<equation_column>& eq = b.sources[k].equation;
      if (eq.empty()) continue;
      std::vector<std::string> term_order;
      std::map<std::string, std::vector<int>> term_coords;
      for (const equation_column& col : eq) {
        if (col.term.empty() || col.term == "intercept") continue;
        if (!term_coords.contains(col.term)) term_order.push_back(col.term);
        std::vector<int>& coords = term_coords[col.term];
        if (col.coordinate >= 0 && std::ranges::find(coords, col.coordinate) == coords.end())
          coords.push_back(col.coordinate);
      }
      const std::string eq_name = b.term + "." + detail_fit::hyperparameter_label(b, k);
      for (const std::string& term_name : term_order) {
        const std::vector<int>& coords = term_coords[term_name];
        if (!coords.empty() && std::ranges::any_of(coords, [&](int a) { return seen_coords.contains(a); })) continue;
        for (const int a : coords) seen_coords.insert(a);
        term_row r{.equation = eq_name, .term = term_name, .kind = "linear", .coordinates = coords};
        if (d.plan.route == fit_route::break_points) {
          r.reason = "in a fit with break-points of each subject the terms have no test in this version";
        } else if (coords.empty()) {
          r.reason = "all its coefficients are held";
        } else if (std::ranges::any_of(coords, [&](int a) {
                     return detail_fit::reaches_end(d.equation_ends, static_cast<std::size_t>(a));
                   })) {
          r.reason = "an estimate of the term goes to infinity, where a Wald test does not see its effect. Use a likelihood "
                     "ratio test against the fit without this term";
        } else if (d.criterion_covariance.empty()) {
          r.reason = "the second derivative of the criterion has no inverse at the estimate";
        } else {
          const std::size_t m = coords.size();
          dense_matrix v("v", m, m);
          numbers coef(m);
          for (std::size_t i = 0; i < m; ++i) {
            coef[i] = d.u[static_cast<std::size_t>(coords[i])];
            for (std::size_t j = 0; j < m; ++j)
              v(i, j) = d.criterion_covariance[static_cast<std::size_t>(coords[j]) * n + static_cast<std::size_t>(coords[i])];
          }
          if (!factorize(v)) {
            r.reason = "the covariance of its coefficients has no inverse";
          } else {
            r.statistic = 0.0;
            for (const double z : solve_lower(v, coef)) r.statistic += z * z;
            r.degrees = static_cast<double>(m);
            r.method = "wald";
            r.reference = "chi-squared(" + std::to_string(m) + ")";
            r.p_value = math::gamma_q(0.5 * r.degrees, 0.5 * r.statistic);
          }
        }
        rows.push_back(std::move(r));
      }
    }
  }
}

}  // namespace

result_table fitted_model::term_test_table() const {
  const fitted_model_data& d = *data_;
  if (d.certificate.state == certificate_state::not_converged)
    throw model_error(model_error_code::not_applicable, {}, "the fit has not converged, so its terms have no test",
                      "The certificate of the fit says where it ended");
  std::vector<term_row> rows = rows_of(d);
  if (d.plan.route == fit_route::break_points)
    for (term_row& r : rows)
      if (r.reason.empty()) r.reason = "in a fit with break-points of each subject the terms have no test in this version";
  wald_tests(*this, d, rows);
  if (std::ranges::any_of(rows, [](const term_row& r) { return r.reason.empty() && r.has_law; })) {
    std::optional<kernel_test> test;
    std::string failure;
    try {
      test.emplace(d);
    } catch (const model_error& e) {
      failure = e.sentence();
    }
    for (term_row& r : rows) {
      if (!r.reason.empty() || !r.has_law) continue;
      if (test) (*test)(r);
      else r.reason = failure;
    }
  }
  add_equation_term_tests(d, rows);
  texts equation, term, kind, reference, method, reason;
  numbers statistic, degrees, p_value;
  for (term_row& r : rows) {
    equation.push_back(r.equation), term.push_back(r.term), kind.push_back(r.kind), reason.push_back(r.reason);
    statistic.push_back(r.statistic), degrees.push_back(r.degrees), p_value.push_back(r.p_value);
    reference.push_back(r.reference), method.push_back(r.method);
  }
  return result_table({{"equation", equation}, {"term", term}, {"kind", kind}, {"statistic", statistic},
                       {"reference", reference},
                       {"reference_degrees_of_freedom", degrees}, {"p_value", p_value}, {"method", method},
                       {"no_test_because", reason}});
}

}  // namespace laplace::model
