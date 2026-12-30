#pragma once

// Starting values for a nonlinear curve node (laplace::engine): grid search over the curve's
// nonlinear parameters with weighted least squares on the linear parameters and scoring refinement.
// Host orchestration with a Kokkos kernel for batch evaluation of the curve's formula program.

#include <laplace/core/config.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/generic_start.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/nonlinear_models.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/formula/evaluate.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_nodes_curves_start
 * \brief Options controlling the starting-value search of nonlinear_start_values().
 *
 * Holds optional fixed parameter values (`value`), the grid-size cap (`max_points >= 1`) for a
 * formula outside nonlinear_model_table(), the row cap (`max_rows >= 1`) for the search, and the
 * number of candidates returned (`n_starts >= 0`, where `0` selects `3` for `richards5`,
 * `biexponential`, and free formulas with at least `3` searched parameters, and `1` otherwise).
 *
 * \see nonlinear_start, nonlinear_start_values(), \ref engine_nodes_curves_start, \ref engine
 */
struct nonlinear_start_options {
  /// Optional fixed values, one per curve parameter (natural scale for a table curve, formula scale otherwise);
  /// NaN (or an empty vector) searches the parameter.
  std::vector<double> value;
  int max_points = 600;  ///< maximum grid points for a formula outside nonlinear_model_table()
  int max_rows = 1000;   ///< maximum rows used by the search
  /// Number of starts to return; 0 selects 3 for richards5, biexponential, and free formulas with 3 or more
  /// searched nonlinear parameters, and 1 otherwise.
  int n_starts = 0;
};

/**
 * \ingroup engine_nodes_curves_start
 * \brief One candidate starting point returned by nonlinear_start_values().
 *
 * Holds the full coordinate vector `x` of length `m.n_coordinates()` in free chart space, the
 * weighted `log_likelihood` on the search rows, and the curve `parameter` values on the same scale
 * as `nonlinear_start_options::value` (natural scale for a curve of nonlinear_model_table(),
 * formula scale otherwise).
 *
 * \see nonlinear_start_options, nonlinear_start_values(), fit_inner_from_starts(), \ref engine_nodes_curves_start, \ref engine
 */
struct nonlinear_start {
  std::vector<double> x;          ///< model coordinates in free chart space
  double log_likelihood = 0.0;    ///< log-likelihood on the rows used by the search
  std::vector<double> parameter;  ///< curve parameter values on the same scale as nonlinear_start_options::value
};

namespace detail_nonlinear_start {

[[noreturn]] inline void refuse(const std::string& what) {
  throw std::invalid_argument("nonlinear_start_values: " + what + "; give x0");
}

template <class D>
concept has_summary_start = requires(const D d, const distrib::distrib_sample_summary& s) { d.start_value(s); };

struct start_law {
  std::vector<double> theta0;
  std::function<double(int i, double theta_p)> log_density;
  std::function<void(int i, double theta_p, double& score, double& info)> score_info;
  std::vector<double> working;
  double lower = -distrib::distrib_infinity;
  double upper = distrib::distrib_infinity;
  std::function<double(double)> inside;
};

template <class D>
start_law make_start_law(const row_model& m, const row_model_spec& s, int p) {
  if constexpr (distrib::multivariate_distrib<D>) {
    (void)m, (void)s, (void)p;
    refuse("multivariate distributions are not supported");
  } else {
    constexpr int P = D::n_params;
    constexpr int Q = distrib::distrib_n_data<D>();
    if (p < 0 || p >= P) refuse("parameter index out of range for the distribution");
    const D instance = detail_rows::model_instance<D>(m);
    const int n = static_cast<int>(s.y.size());
    std::vector<double> data(static_cast<std::size_t>(n) * static_cast<std::size_t>(Q));
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < Q; ++j)
        data[static_cast<std::size_t>(i) * Q + j] = s.data_column[static_cast<std::size_t>(s.distrib_data[j])][i];
    }
    start_law law;
    law.theta0 = detail_inner_start::distrib_start<D>(m, s.y, data);
    law.lower = D::params[p].lower;
    law.upper = D::params[p].upper;
    const distrib::distrib_param_info pinfo = D::params[p];
    law.inside = [pinfo](double v) { return distrib::start_inside(v, pinfo); };

    const std::vector<double>& y_ref = s.y;
    const std::vector<double> theta0 = law.theta0;
    const int diag_pos = p * P - p * (p - 1) / 2;

    law.log_density = [instance, theta0, y = y_ref, data, p](int i, double theta_p) -> double {
      double th[P];
      for (int q = 0; q < P; ++q) th[q] = theta0[static_cast<std::size_t>(q)];
      th[p] = theta_p;
      const double* fields = Q > 0 ? data.data() + static_cast<std::size_t>(i) * Q : nullptr;
      const D d = distrib::distrib_at_unit(instance, th, fields);
      return detail_rows::log_density(d, y[static_cast<std::size_t>(i)]);
    };

    law.score_info = [instance, theta0, y = y_ref, data, p, diag_pos, have_info = false, last_th = 0.0,
                      last_info = 0.0](int i, double theta_p, double& score, double& info) mutable {
      double th[P];
      for (int q = 0; q < P; ++q) th[q] = theta0[static_cast<std::size_t>(q)];
      th[p] = theta_p;
      const double* fields = Q > 0 ? data.data() + static_cast<std::size_t>(i) * Q : nullptr;
      const D d = distrib::distrib_at_unit(instance, th, fields);
      score = detail_rows::log_density_d1(d, y[static_cast<std::size_t>(i)])[p];
      if constexpr (Q == 0) {
        if (!have_info || theta_p != last_th) {
          last_info = distrib::distrib_expected_info<0>(d)[diag_pos];
          last_th = theta_p;
          have_info = true;
        }
        info = last_info;
      } else {
        info = distrib::distrib_expected_info<0>(d)[diag_pos];
      }
    };

    law.working.resize(static_cast<std::size_t>(n));
    if constexpr (has_summary_start<D> && Q == 0) {
      const distrib::distrib_sample_summary S = distrib::summarize_sample(s.y);
      for (int i = 0; i < n; ++i) {
        distrib::distrib_sample_summary Si = S;
        if (p == 0) {
          const double new_mean = 0.9 * s.y[static_cast<std::size_t>(i)] + 0.1 * S.mean;
          const double c = new_mean - S.mean;
          Si.mean += c;
          Si.median += c;
          Si.lower_quartile += c;
          Si.upper_quartile += c;
          if (Si.mean > 0.0) Si.mean_log = std::log(Si.mean);
        } else {
          const double r = s.y[static_cast<std::size_t>(i)] - S.mean;
          Si.variance = 0.9 * r * r + 0.1 * S.variance;
          const double f = S.variance > 0.0 ? std::sqrt(Si.variance / S.variance) : 1.0;
          Si.mean_abs_dev_median *= f;
          Si.lower_quartile = S.median + f * (S.lower_quartile - S.median);
          Si.upper_quartile = S.median + f * (S.upper_quartile - S.median);
        }
        const auto pv = distrib::distrib_param_values(instance.start_value(Si));
        law.working[static_cast<std::size_t>(i)] = std::isfinite(pv[p]) ? pv[p] : law.theta0[static_cast<std::size_t>(p)];
      }
    } else {
      law.working.assign(static_cast<std::size_t>(n), law.theta0[static_cast<std::size_t>(p)]);
    }
    return law;
  }
}

template <class List>
start_law dispatch_start_law(const row_model& m, const row_model_spec& s, int p) {
  start_law law;
  bool found = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    ((k++ == s.distrib ? (law = make_start_law<Ds>(m, s, p), found = true) : false), ...);
  }(List{});
  if (!found) refuse("distribution index out of range");
  return law;
}

// Weighted least squares via column-scaled Householder QR with column pivoting.
inline std::vector<double> start_least_squares(const std::vector<std::vector<double>>& X, const std::vector<double>& z,
                                               const std::vector<double>& w, double& rss) {
  const int nrow = static_cast<int>(z.size());
  const int ncol = static_cast<int>(X.size());
  std::vector<double> b(static_cast<std::size_t>(ncol), 0.0);
  if (ncol == 0) {
    double s2 = 0.0;
    for (int i = 0; i < nrow; ++i)
      if (w[static_cast<std::size_t>(i)] > 0.0)
        s2 += w[static_cast<std::size_t>(i)] * z[static_cast<std::size_t>(i)] * z[static_cast<std::size_t>(i)];
    rss = s2;
    return b;
  }

  std::vector<double> sw(static_cast<std::size_t>(nrow), 0.0);
  std::vector<double> rhs(static_cast<std::size_t>(nrow), 0.0);
  for (int i = 0; i < nrow; ++i) {
    if (w[static_cast<std::size_t>(i)] > 0.0) {
      sw[static_cast<std::size_t>(i)] = std::sqrt(w[static_cast<std::size_t>(i)]);
      rhs[static_cast<std::size_t>(i)] = sw[static_cast<std::size_t>(i)] * z[static_cast<std::size_t>(i)];
    }
  }

  std::vector<std::vector<double>> A(static_cast<std::size_t>(ncol), std::vector<double>(static_cast<std::size_t>(nrow), 0.0));
  std::vector<double> col_norm(static_cast<std::size_t>(ncol), 0.0);
  std::vector<double> cnorm2(static_cast<std::size_t>(ncol), 0.0);
  std::vector<int> piv(static_cast<std::size_t>(ncol));
  for (int j = 0; j < ncol; ++j) {
    piv[static_cast<std::size_t>(j)] = j;
    double s2 = 0.0;
    for (int i = 0; i < nrow; ++i) {
      const double v = sw[static_cast<std::size_t>(i)] * X[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
      A[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = v;
      s2 += v * v;
    }
    const double nrm = std::sqrt(s2);
    if (nrm > 0.0 && std::isfinite(nrm)) {
      col_norm[static_cast<std::size_t>(j)] = nrm;
      for (int i = 0; i < nrow; ++i) A[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] /= nrm;
      cnorm2[static_cast<std::size_t>(j)] = 1.0;
    } else {
      for (int i = 0; i < nrow; ++i) A[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = 0.0;
      cnorm2[static_cast<std::size_t>(j)] = 0.0;
    }
  }

  const int kmax = std::min(nrow, ncol);
  std::vector<double> v(static_cast<std::size_t>(nrow), 0.0);
  for (int k = 0; k < kmax; ++k) {
    int p = k;
    double best = cnorm2[static_cast<std::size_t>(k)];
    for (int j = k + 1; j < ncol; ++j) {
      if (cnorm2[static_cast<std::size_t>(j)] > best) {
        best = cnorm2[static_cast<std::size_t>(j)];
        p = j;
      }
    }
    if (p != k) {
      std::swap(A[static_cast<std::size_t>(k)], A[static_cast<std::size_t>(p)]);
      std::swap(piv[static_cast<std::size_t>(k)], piv[static_cast<std::size_t>(p)]);
      std::swap(cnorm2[static_cast<std::size_t>(k)], cnorm2[static_cast<std::size_t>(p)]);
    }
    double s2 = 0.0;
    for (int i = k; i < nrow; ++i) {
      const double a = A[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)];
      s2 += a * a;
    }
    const double alpha = std::sqrt(s2);
    if (!(alpha > 0.0)) break;
    const double akk = A[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)];
    const double sign = akk >= 0.0 ? 1.0 : -1.0;
    const double u0 = akk + sign * alpha;
    v[static_cast<std::size_t>(k)] = 1.0;
    double v2 = 1.0;
    for (int i = k + 1; i < nrow; ++i) {
      v[static_cast<std::size_t>(i)] = A[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] / u0;
      v2 += v[static_cast<std::size_t>(i)] * v[static_cast<std::size_t>(i)];
    }
    const double tau = 2.0 / v2;
    A[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)] = -sign * alpha;
    for (int i = k + 1; i < nrow; ++i) A[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] = 0.0;
    for (int j = k + 1; j < ncol; ++j) {
      double dot = 0.0;
      for (int i = k; i < nrow; ++i)
        dot += v[static_cast<std::size_t>(i)] * A[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
      const double fac = tau * dot;
      for (int i = k; i < nrow; ++i)
        A[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] -= fac * v[static_cast<std::size_t>(i)];
      double rem2 = 0.0;
      for (int i = k + 1; i < nrow; ++i) {
        const double a = A[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
        rem2 += a * a;
      }
      cnorm2[static_cast<std::size_t>(j)] = rem2;
    }
    double dot = 0.0;
    for (int i = k; i < nrow; ++i) dot += v[static_cast<std::size_t>(i)] * rhs[static_cast<std::size_t>(i)];
    const double fac = tau * dot;
    for (int i = k; i < nrow; ++i) rhs[static_cast<std::size_t>(i)] -= fac * v[static_cast<std::size_t>(i)];
  }

  const double r00 = kmax > 0 ? std::abs(A[0][0]) : 0.0;
  int rank = 0;
  while (rank < kmax && r00 > 0.0 &&
         std::abs(A[static_cast<std::size_t>(rank)][static_cast<std::size_t>(rank)]) > 1e-10 * r00) {
    ++rank;
  }
  std::vector<double> yp(static_cast<std::size_t>(ncol), 0.0);
  for (int k = rank - 1; k >= 0; --k) {
    double sum = rhs[static_cast<std::size_t>(k)];
    for (int j = k + 1; j < rank; ++j)
      sum -= A[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] * yp[static_cast<std::size_t>(j)];
    yp[static_cast<std::size_t>(k)] = sum / A[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)];
  }
  for (int j = 0; j < ncol; ++j) {
    const int orig = piv[static_cast<std::size_t>(j)];
    b[static_cast<std::size_t>(orig)] =
        col_norm[static_cast<std::size_t>(orig)] > 0.0 ? yp[static_cast<std::size_t>(j)] / col_norm[static_cast<std::size_t>(orig)] : 0.0;
  }

  double s2 = 0.0;
  for (int i = 0; i < nrow; ++i) {
    if (!(w[static_cast<std::size_t>(i)] > 0.0)) continue;
    double fit = 0.0;
    for (int j = 0; j < ncol; ++j)
      fit += X[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(j)];
    const double res = z[static_cast<std::size_t>(i)] - fit;
    s2 += w[static_cast<std::size_t>(i)] * res * res;
  }
  rss = s2;
  return b;
}

// Named Kokkos kernel evaluating F.program[1] (value and J first derivatives) over n_use rows.
inline void eval_formula_batch_kernel(
    const formula::formula_program_view& view,
    const Kokkos::View<const double**, Kokkos::LayoutRight>& d_data,
    const Kokkos::View<const double*>& d_params,
    const Kokkos::View<const int*>& d_out_slot,
    const Kokkos::View<double**, Kokkos::LayoutRight>& d_slots,
    const Kokkos::View<double**, Kokkos::LayoutRight>& d_out) {
  const int n_use = static_cast<int>(d_out.extent(0));
  const int n_out = static_cast<int>(d_out.extent(1));
  Kokkos::parallel_for(
      "laplace::engine::nonlinear_start_eval", Kokkos::RangePolicy<>(0, n_use), LAPLACE_KERNEL_LAMBDA(const int i) {
        double* row_slots = d_slots.extent(1) > 0 ? &d_slots(i, 0) : nullptr;
        formula::load_formula_constants(view, row_slots);
        for (int q = 0; q < view.n_data; ++q) row_slots[view.data_slot(q)] = d_data(i, q);
        for (int j = 0; j < view.n_params; ++j) row_slots[view.param_slot(j)] = d_params(j);
        formula::evaluate_formula_row(view, row_slots);
        for (int q = 0; q < n_out; ++q) {
          const int sl = d_out_slot(q);
          d_out(i, q) = sl >= 0 ? row_slots[sl] : 0.0;
        }
      });
}

struct formula_batch_evaluator {
  int n_use = 0;
  int J = 0;
  formula::formula_program_view view;
  Kokkos::View<double**, Kokkos::LayoutRight> d_data;
  Kokkos::View<double*> d_params;
  Kokkos::View<int*> d_out_slot;
  Kokkos::View<double**, Kokkos::LayoutRight> d_slots;
  Kokkos::View<double**, Kokkos::LayoutRight> d_out;
  Kokkos::View<double*>::host_mirror_type h_params;
  Kokkos::View<double**, Kokkos::LayoutRight>::host_mirror_type h_out;

  formula_batch_evaluator(const formula_node_spec& F, const row_model_spec& s, const std::vector<int>& rows)
      : n_use(static_cast<int>(rows.size())),
        J(static_cast<int>(F.input.size())),
        view(formula::make_formula_program_view(F.program[1])),
        d_data("nl_start_data", n_use, F.data_column.size()),
        d_params("nl_start_params", J),
        d_out_slot("nl_start_out_slot", 1 + J),
        d_slots("nl_start_slots", n_use, F.program[1].n_slots),
        d_out("nl_start_out", n_use, 1 + J),
        h_params(Kokkos::create_mirror_view(d_params)),
        h_out(Kokkos::create_mirror_view(d_out)) {
    auto h_data = Kokkos::create_mirror_view(d_data);
    for (int k = 0; k < n_use; ++k) {
      const int row = rows[static_cast<std::size_t>(k)];
      for (std::size_t q = 0; q < F.data_column.size(); ++q)
        h_data(k, q) = s.data_column[static_cast<std::size_t>(F.data_column[q])][static_cast<std::size_t>(row)];
    }
    Kokkos::deep_copy(d_data, h_data);
    auto h_slot = Kokkos::create_mirror_view(d_out_slot);
    for (int q = 0; q <= J; ++q) h_slot(q) = -1;
    for (const auto& o : F.program[1].outputs) {
      if (o.order == 0) h_slot(0) = o.slot;
      else if (o.order == 1 && o.position >= 0 && o.position < J) h_slot(1 + o.position) = o.slot;
    }
    Kokkos::deep_copy(d_out_slot, h_slot);
  }

  void evaluate(const std::vector<double>& u, std::vector<double>& out) {
    for (int j = 0; j < J; ++j) h_params(j) = u[static_cast<std::size_t>(j)];
    Kokkos::deep_copy(d_params, h_params);
    eval_formula_batch_kernel(view, d_data, d_params, d_out_slot, d_slots, d_out);
    Kokkos::deep_copy(h_out, d_out);
    const int stride = 1 + J;
    out.resize(static_cast<std::size_t>(n_use) * static_cast<std::size_t>(stride));
    for (int k = 0; k < n_use; ++k)
      for (int q = 0; q < stride; ++q) out[static_cast<std::size_t>(k) * stride + q] = h_out(k, q);
  }
};

inline bool every_occurrence_is_exp(const std::string& text, const std::string& name) {
  const std::size_t n = text.size();
  bool seen = false;
  std::size_t i = 0;
  while (i < n) {
    if (detail_nonlinear::is_ident_start(text[i])) {
      std::size_t j = i + 1;
      while (j < n && detail_nonlinear::is_ident_cont(text[j])) ++j;
      if (j - i == name.size() && text.compare(i, j - i, name) == 0) {
        seen = true;
        std::size_t r = j;
        while (r < n && text[r] == ' ') ++r;
        if (r >= n || text[r] != ')') return false;
        std::size_t l = i;
        while (l > 0 && text[l - 1] == ' ') --l;
        if (l == 0 || text[l - 1] != '(') return false;
        --l;
        if (l < 3 || text.compare(l - 3, 3, "exp") != 0) return false;
        if (l > 3 && detail_nonlinear::is_ident_cont(text[l - 4])) return false;
      }
      i = j;
    } else {
      ++i;
    }
  }
  return seen;
}

struct curve_recognition {
  bool is_table = false;
  nonlinear_model_kind kind = nonlinear_model_kind::logistic3;
  std::vector<bool> log_j;
};

inline curve_recognition recognize_curve(const formula_node_spec& F) {
  curve_recognition rec;
  const int J = static_cast<int>(F.input.size());
  rec.log_j.assign(static_cast<std::size_t>(J), false);
  const auto& table = nonlinear_model_table();
  for (const auto& entry : table) {
    if (static_cast<int>(entry.parameters.size()) != J) continue;
    const unsigned masks = 1u << J;
    std::vector<bijector::scalar_bijector> links(static_cast<std::size_t>(J));
    for (unsigned mask = 0; mask < masks; ++mask) {
      for (int j = 0; j < J; ++j) {
        links[static_cast<std::size_t>(j)] = bijector::scalar_bijector{
            ((mask >> j) & 1u) ? bijector::scalar_bijector_map::log : bijector::scalar_bijector_map::identity};
      }
      if (F.text == nonlinear_model_formula(entry.kind, links)) {
        rec.is_table = true;
        rec.kind = entry.kind;
        for (int j = 0; j < J; ++j) rec.log_j[static_cast<std::size_t>(j)] = ((mask >> j) & 1u) != 0;
        return rec;
      }
    }
  }
  for (int j = 0; j < J; ++j) rec.log_j[static_cast<std::size_t>(j)] = every_occurrence_is_exp(F.text, F.param_names[j]);
  return rec;
}

inline std::vector<int> linear_parameters(const formula_node_spec& F, const curve_recognition& rec,
                                          const std::vector<bool>& held) {
  std::vector<int> lin;
  const int J = static_cast<int>(F.input.size());
  if (rec.is_table) {
    switch (rec.kind) {
      case nonlinear_model_kind::logistic3:
      case nonlinear_model_kind::gompertz:
      case nonlinear_model_kind::michaelis_menten:
      case nonlinear_model_kind::von_bertalanffy:
      case nonlinear_model_kind::gamma_pulse:
        lin = {0};
        break;
      case nonlinear_model_kind::logistic4:
      case nonlinear_model_kind::richards5:
      case nonlinear_model_kind::weibull_growth:
      case nonlinear_model_kind::hill:
      case nonlinear_model_kind::asymptotic_exponential:
        lin = {0, 1};
        break;
      case nonlinear_model_kind::biexponential:
        lin = {0, 2};
        break;
      case nonlinear_model_kind::compartment1:
        break;
    }
    lin.erase(std::remove_if(lin.begin(), lin.end(), [&](int j) { return held[static_cast<std::size_t>(j)]; }), lin.end());
    return lin;
  }
  formula::formula_program p2_buf;
  const formula::formula_program& p2 = (F.program[2].max_order >= 2) ? F.program[2] : (p2_buf = F.compile(2));
  std::vector<std::vector<bool>> has_d2(static_cast<std::size_t>(J), std::vector<bool>(static_cast<std::size_t>(J), false));
  for (const auto& o : p2.outputs) {
    if (o.order != 2) continue;
    int pair[5] = {};
    detail_formula_node::unrank_sorted_tuple(o.position, 2, J, pair);
    has_d2[static_cast<std::size_t>(pair[0])][static_cast<std::size_t>(pair[1])] = true;
    has_d2[static_cast<std::size_t>(pair[1])][static_cast<std::size_t>(pair[0])] = true;
  }
  for (int j = 0; j < J; ++j) {
    if (held[static_cast<std::size_t>(j)] || rec.log_j[static_cast<std::size_t>(j)] ||
        has_d2[static_cast<std::size_t>(j)][static_cast<std::size_t>(j)])
      continue;
    bool ok = true;
    for (int k : lin)
      if (has_d2[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)]) ok = false;
    if (ok) lin.push_back(j);
  }
  return lin;
}

inline std::vector<double> lin_grid(double a, double b, int n) {
  std::vector<double> g;
  if (n <= 1) {
    g.push_back(0.5 * (a + b));
    return g;
  }
  g.resize(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) g[static_cast<std::size_t>(k)] = a + (b - a) * static_cast<double>(k) / (n - 1);
  return g;
}

inline std::vector<double> geo_grid(double a, double b, int n) {
  std::vector<double> g = lin_grid(std::log(a), std::log(b), n);
  for (double& v : g) v = std::exp(v);
  return g;
}

inline void append_column_anchors(const std::vector<double>& col, bool add_reciprocals, std::vector<double>& out) {
  std::vector<double> v;
  v.reserve(col.size());
  for (double x : col)
    if (std::isfinite(x)) v.push_back(x);
  if (v.empty()) return;
  const double q0 = *std::min_element(v.begin(), v.end());
  const double q1 = *std::max_element(v.begin(), v.end());
  const double q25 = distrib::detail_start::quantile_type7(v, 0.25);
  const double q50 = distrib::detail_start::quantile_type7(v, 0.5);
  const double q75 = distrib::detail_start::quantile_type7(v, 0.75);
  double mean = 0.0;
  for (double x : v) mean += x;
  mean /= static_cast<double>(v.size());
  double var = 0.0;
  for (double x : v) var += (x - mean) * (x - mean);
  const double sd = std::sqrt(var / static_cast<double>(v.size()));
  const double range = q1 - q0;
  const double base[8] = {q0, q25, q50, q75, q1, sd, -sd, range};
  for (double c : base) {
    if (std::isfinite(c)) out.push_back(c);
  }
  if (add_reciprocals) {
    const double thr = 1e-6 * range;
    for (double c : base) {
      if (std::isfinite(c) && c > thr && c > 0.0) out.push_back(1.0 / c);
    }
  }
}

struct predictor_columns {
  std::vector<int> coords;
  std::vector<std::vector<double>> X;
  std::vector<double> offset;
};

inline std::vector<predictor_columns> build_predictor_columns(const row_model_spec& s,
                                                              const std::vector<char>& is_free,
                                                              const std::vector<double>& x_rest,
                                                              const std::vector<int>& rows) {
  const int R = s.n_predictors;
  const int n_use = static_cast<int>(rows.size());
  std::vector<predictor_columns> preds(static_cast<std::size_t>(R));
  for (int r = 0; r < R; ++r) {
    preds[static_cast<std::size_t>(r)].offset.assign(static_cast<std::size_t>(n_use), 0.0);
    if (r < static_cast<int>(s.offset.size()) && !s.offset[static_cast<std::size_t>(r)].empty()) {
      for (int k = 0; k < n_use; ++k)
        preds[static_cast<std::size_t>(r)].offset[static_cast<std::size_t>(k)] =
            s.offset[static_cast<std::size_t>(r)][static_cast<std::size_t>(rows[static_cast<std::size_t>(k)])];
    }
    std::vector<int> coords;
    for (const auto& de : s.design) {
      if (de.predictor != r) continue;
      for (int k = 0; k < n_use; ++k) {
        const int row = rows[static_cast<std::size_t>(k)];
        for (int j = 0; j < de.width; ++j) {
          const int c = de.coefficient[static_cast<std::size_t>(row) * de.width + j];
          if (c >= 0 && c < s.n_global && is_free[static_cast<std::size_t>(c)]) coords.push_back(c);
        }
      }
    }
    std::sort(coords.begin(), coords.end());
    coords.erase(std::unique(coords.begin(), coords.end()), coords.end());
    preds[static_cast<std::size_t>(r)].coords = coords;
    preds[static_cast<std::size_t>(r)].X.assign(coords.size(), std::vector<double>(static_cast<std::size_t>(n_use), 0.0));
    for (const auto& de : s.design) {
      if (de.predictor != r) continue;
      for (int k = 0; k < n_use; ++k) {
        const int row = rows[static_cast<std::size_t>(k)];
        for (int j = 0; j < de.width; ++j) {
          const int c = de.coefficient[static_cast<std::size_t>(row) * de.width + j];
          if (c < 0) continue;
          if (c >= s.n_global || !is_free[static_cast<std::size_t>(c)]) {
            // a coordinate outside the search is part of the known offset, at its start
            const double v = x_rest[static_cast<std::size_t>(c)];
            if (v != 0.0)
              preds[static_cast<std::size_t>(r)].offset[static_cast<std::size_t>(k)] +=
                  v * de.value[static_cast<std::size_t>(row * de.width + j)];
            continue;
          }
          const auto it = std::lower_bound(coords.begin(), coords.end(), c);
          if (it != coords.end() && *it == c) {
            const std::size_t col = static_cast<std::size_t>(it - coords.begin());
            preds[static_cast<std::size_t>(r)].X[col][static_cast<std::size_t>(k)] +=
                de.value[static_cast<std::size_t>(row) * de.width + j];
          }
        }
      }
    }
  }
  return preds;
}

inline bool link_chain_forward_finite(const row_model_spec& s, int k, double a) {
  const int R = s.n_predictors;
  while (k >= R) {
    const auto& nd = s.nodes[static_cast<std::size_t>(k - R)];
    if (nd.kind == pointwise_node_kind::link) {
      a = nd.link.forward(a);
      if (!std::isfinite(a)) return false;
      k = nd.input[0];
    } else if (nd.kind == pointwise_node_kind::smooth_of_value) {
      return std::isfinite(a);
    } else {
      return false;
    }
  }
  return std::isfinite(a);
}

inline void check_placeable(const row_model_spec& s, int k) {
  const int R = s.n_predictors;
  while (k >= R) {
    const auto& nd = s.nodes[static_cast<std::size_t>(k - R)];
    if (nd.kind == pointwise_node_kind::link) {
      k = nd.input[0];
    } else if (nd.kind == pointwise_node_kind::smooth_of_value) {
      return;
    } else {
      refuse("parameter reads the output of node " + std::to_string(k - R) + ", which has no inverse");
    }
  }
}

inline void place_value(const row_model& m, const row_model_spec& s, const std::vector<predictor_columns>& preds,
                        const std::vector<int>& intercept, const std::vector<double>& offset_mean,
                        std::vector<double>& x, int k, double a) {
  const int R = s.n_predictors;
  if (k < R) {
    if (!std::isfinite(a)) return;
    const auto& pr = preds[static_cast<std::size_t>(k)];
    if (pr.coords.empty()) return;
    const int n_use = static_cast<int>(pr.offset.size());
    std::vector<double> rhs(static_cast<std::size_t>(n_use)), w(static_cast<std::size_t>(n_use), 1.0);
    for (int i = 0; i < n_use; ++i) rhs[static_cast<std::size_t>(i)] = a - pr.offset[static_cast<std::size_t>(i)];
    double rss = 0.0;
    const std::vector<double> b = start_least_squares(pr.X, rhs, w, rss);
    for (std::size_t j = 0; j < pr.coords.size(); ++j)
      if (std::isfinite(b[j])) x[static_cast<std::size_t>(pr.coords[j])] = b[j];
    return;
  }
  const auto& nd = s.nodes[static_cast<std::size_t>(k - R)];
  if (nd.kind == pointwise_node_kind::link) {
    const double v = nd.link.forward(a);
    if (std::isfinite(v)) place_value(m, s, preds, intercept, offset_mean, x, nd.input[0], v);
    return;
  }
  if (nd.kind == pointwise_node_kind::smooth_of_value) {
    detail_inner_start::place_model_value(m.view, intercept, offset_mean, x, k, a);
    return;
  }
  refuse("parameter reads the output of node " + std::to_string(k - R) + ", which has no inverse");
}

struct chain_links {
  std::vector<bijector::scalar_bijector> links;  // from curve to distrib parameter p

  double apply(double eta, double& dtheta_deta) const {
    double v = eta;
    double d = 1.0;
    for (const auto& b : links) {
      d *= b.inverse_d1(v);
      v = b.inverse(v);
    }
    dtheta_deta = d;
    return v;
  }

  double invert(double th) const {
    double v = th;
    for (int k = static_cast<int>(links.size()) - 1; k >= 0; --k) v = links[static_cast<std::size_t>(k)].forward(v);
    return v;
  }

  void eval_row(const start_law& law, int orig_row, double wt, double eta, double& eta_p, double& l_i, double& u_i,
                double& w_i) const {
    double dth_unused = 1.0;
    const double th = apply(eta, dth_unused);
    const double th_in = law.inside(th);
    eta_p = (th_in != th) ? invert(th_in) : eta;
    double dth = 1.0;
    (void)apply(eta_p, dth);
    l_i = wt * law.log_density(orig_row, th_in);
    double score = 0.0, info = 0.0;
    law.score_info(orig_row, th_in, score, info);
    u_i = wt * score * dth;
    w_i = wt * info * dth * dth;
    if (!std::isfinite(u_i) || !std::isfinite(w_i) || !(w_i > 0.0)) {
      w_i = 0.0;
      u_i = 0.0;
    }
  }
};

struct candidate {
  std::vector<double> grid_vals;  // natural scale for table/comp1, formula scale for free
  std::vector<double> b;
  double rss = std::numeric_limits<double>::infinity();
  double ll = -std::numeric_limits<double>::infinity();
  std::vector<double> known;
  std::vector<std::vector<double>> X;
};

}  // namespace detail_nonlinear_start

/**
 * \ingroup engine_nodes_curves_start
 * \brief Computes starting values for a model containing a nonlinear curve formula node.
 *
 * Performs a grid search over the curve's nonlinear parameters with weighted least squares on its
 * linear parameters, refines the best grid points by three scoring steps, and places the remaining
 * distribution parameters on their free coordinates. Returns at least one and at most `n_starts`
 * candidates ordered by decreasing log-likelihood on the rows used by the search.
 *
 * \tparam List `distrib_list` of the distributions the model may name.
 * \param m Built model.
 * \param s Model specification `m` was built from.
 * \param curve Value index returned by add_nonlinear_model() or add_formula_node().
 * \param penalties Penalties of the model, with the values of their hyperparameters (`objective.penalties()`): the coordinates they read are outside the search, at the start value of the penalty where it supplies one and at 0 otherwise.
 * \param options Search options.
 * \return Starting candidates sorted best first.
 * \throws std::invalid_argument If `m.distrib` is out of range for `List` or does not match the
 *         distribution, if the distribution is multivariate or has no start, if `options` has
 *         `max_rows < 1`, `max_points < 1`, or `n_starts < 0`, if `options.value` is non-empty with
 *         the wrong length, if a chart start falls outside the chart's image, or with message
 *         `"nonlinear_start_values: <reason>; give x0"` when the model has no units, the response
 *         comes through a node or has `response_dimension != 1`, the model has latent classes or a
 *         reduction other than `row_reduction_kind::sum`, `curve` is not a `formula` node, `curve`
 *         does not reach a distribution parameter through `link` nodes alone, a parameter reads a
 *         node without an inverse, or no grid point yields a finite curve with admissible
 *         parameter signs.
 * \see nonlinear_start, nonlinear_start_options, fit_inner_from_starts(), \ref engine_nodes_curves_start, \ref engine
 */
template <class List>
std::vector<nonlinear_start> nonlinear_start_values(const row_model& m, const row_model_spec& s, int curve,
                                                    const penalty_set& penalties = {},
                                                    const nonlinear_start_options& options = {}) {
  namespace dns = detail_nonlinear_start;
  check_row_model_distrib<List>(m);
  const int n = static_cast<int>(s.y.size());
  if (n < 1 || m.view.n < 1) dns::refuse("the model has no units");
  if (s.response_value >= 0) dns::refuse("a model whose response comes through a node is not supported");
  if (s.response_dimension != 1) dns::refuse("response_dimension must be 1");
  if (s.latent_classes > 0) dns::refuse("a latent-class model is not supported");
  if (s.reduction.kind != row_reduction_kind::sum) dns::refuse("only models with sum reduction are supported");
  if (options.max_rows < 1) dns::refuse("max_rows must be at least 1");
  if (options.max_points < 1) dns::refuse("max_points must be at least 1");
  if (options.n_starts < 0) dns::refuse("n_starts must be non-negative");

  const int R = s.n_predictors;
  if (curve < R || curve - R >= static_cast<int>(s.nodes.size()) ||
      s.nodes[static_cast<std::size_t>(curve - R)].kind != pointwise_node_kind::formula) {
    dns::refuse("value " + std::to_string(curve) + " is not a formula node");
  }
  const formula_node_spec& F = s.formulas[static_cast<std::size_t>(s.nodes[static_cast<std::size_t>(curve - R)].formula)];
  const int J = static_cast<int>(F.input.size());
  if (!options.value.empty() && static_cast<int>(options.value.size()) != J)
    dns::refuse("options.value must be empty or have one entry per curve parameter");

  // Find parameter p of the distrib reached from curve through link nodes alone.
  int param_p = -1;
  dns::chain_links chain;
  for (int q = 0; q < static_cast<int>(s.param_value.size()); ++q) {
    int cur = s.param_value[static_cast<std::size_t>(q)];
    std::vector<bijector::scalar_bijector> rev;
    while (cur != curve && cur >= R) {
      const auto& nd = s.nodes[static_cast<std::size_t>(cur - R)];
      if (nd.kind != pointwise_node_kind::link) break;
      rev.push_back(nd.link);
      cur = nd.input[0];
    }
    if (cur == curve) {
      param_p = q;
      chain.links.assign(rev.rbegin(), rev.rend());
      break;
    }
  }
  if (param_p < 0)
    dns::refuse("value " + std::to_string(curve) + " does not reach a parameter of the distrib through links alone");

  for (int q = 0; q < static_cast<int>(s.param_value.size()); ++q)
    if (q != param_p) dns::check_placeable(s, s.param_value[static_cast<std::size_t>(q)]);
  for (int j = 0; j < J; ++j) dns::check_placeable(s, F.input[static_cast<std::size_t>(j)]);

  const dns::start_law law = dns::dispatch_start_law<List>(m, s, param_p);

  // Select rows used by the search.
  const int n_use = std::min(n, options.max_rows);
  std::vector<int> rows(static_cast<std::size_t>(n_use));
  if (n > options.max_rows) {
    std::vector<int> ord(static_cast<std::size_t>(n));
    std::iota(ord.begin(), ord.end(), 0);
    if (!F.data_column.empty()) {
      const auto& col0 = s.data_column[static_cast<std::size_t>(F.data_column[0])];
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        return col0[static_cast<std::size_t>(a)] < col0[static_cast<std::size_t>(b)];
      });
    }
    for (int k = 0; k < n_use; ++k)
      rows[static_cast<std::size_t>(k)] = ord[static_cast<std::size_t>((static_cast<long long>(k) * n) / n_use)];
  } else {
    std::iota(rows.begin(), rows.end(), 0);
  }

  std::vector<double> weight(static_cast<std::size_t>(n_use), 1.0);
  if (!s.weight.empty()) {
    for (int k = 0; k < n_use; ++k) weight[static_cast<std::size_t>(k)] = s.weight[static_cast<std::size_t>(rows[k])];
  }
  std::vector<double> eta0(static_cast<std::size_t>(n_use));
  const double eta_fallback = chain.invert(law.theta0[static_cast<std::size_t>(param_p)]);
  for (int k = 0; k < n_use; ++k) {
    const double e = chain.invert(law.working[static_cast<std::size_t>(rows[k])]);
    eta0[static_cast<std::size_t>(k)] = std::isfinite(e) ? e : eta_fallback;
  }

  // Working response z_i = eta0_i + u_i / w_i at eta0.
  std::vector<double> z0(static_cast<std::size_t>(n_use), 0.0), w0(static_cast<std::size_t>(n_use), 0.0);
  for (int k = 0; k < n_use; ++k) {
    double ep = 0.0, l_i = 0.0, u_i = 0.0, w_i = 0.0;
    chain.eval_row(law, rows[static_cast<std::size_t>(k)], weight[static_cast<std::size_t>(k)],
                   eta0[static_cast<std::size_t>(k)], ep, l_i, u_i, w_i);
    if (w_i > 0.0) {
      const double zi = eta0[static_cast<std::size_t>(k)] + u_i / w_i;
      if (std::isfinite(zi)) {
        z0[static_cast<std::size_t>(k)] = zi;
        w0[static_cast<std::size_t>(k)] = w_i;
      }
    }
  }

  // The coordinates a penalty reads are outside the search: at the start value its evaluator supplies, else at 0.
  std::vector<double> x_rest(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  std::vector<char> is_free(static_cast<std::size_t>(std::max(0, s.n_global)), 1);
  for (int t = 0; t < static_cast<int>(penalties.terms().size()); ++t) {
    const penalty_evaluator& e = penalties.evaluator(t);
    std::vector<double> b(static_cast<std::size_t>(e.dim()), 0.0);
    const bool has_start = e.start_value(b.data());
    for (const auto& rep : penalties.terms()[static_cast<std::size_t>(t)].replicates)
      for (std::size_t k = 0; k < rep.size(); ++k) {
        if (rep[k] < s.n_global) is_free[static_cast<std::size_t>(rep[k])] = 0;
        if (has_start) x_rest[static_cast<std::size_t>(rep[k])] = b[k];
      }
  }
  const auto preds = dns::build_predictor_columns(s, is_free, x_rest, rows);
  // The projections of the starts read every unit, so that a column that is zero on the rows of the search is not left out.
  std::vector<int> all_rows(static_cast<std::size_t>(n));
  std::iota(all_rows.begin(), all_rows.end(), 0);
  const auto preds_all = n_use < n ? dns::build_predictor_columns(s, is_free, x_rest, all_rows) : preds;
  std::vector<bool> held(static_cast<std::size_t>(J), false);
  std::vector<double> held_val(static_cast<std::size_t>(J), std::numeric_limits<double>::quiet_NaN());
  for (int j = 0; j < J; ++j) {
    if (!options.value.empty() && !std::isnan(options.value[static_cast<std::size_t>(j)])) {
      held[static_cast<std::size_t>(j)] = true;
      held_val[static_cast<std::size_t>(j)] = options.value[static_cast<std::size_t>(j)];
    }
  }

  const dns::curve_recognition rec = dns::recognize_curve(F);
  const bool comp1_unheld = rec.is_table && rec.kind == nonlinear_model_kind::compartment1 &&
                            !held[0] && !held[1] && !held[2];
  const bool comp1_held = rec.is_table && rec.kind == nonlinear_model_kind::compartment1 && !comp1_unheld;
  const bool use_table_grid = rec.is_table && !comp1_held;

  std::vector<int> lin_params = comp1_unheld || comp1_held ? std::vector<int>{} : dns::linear_parameters(F, rec, held);
  std::vector<bool> is_linear(static_cast<std::size_t>(J), false);
  for (int j : lin_params) is_linear[static_cast<std::size_t>(j)] = true;

  std::vector<int> searched;
  if (comp1_unheld) {
    searched = {0, 1};  // ka, ke
  } else {
    for (int j = 0; j < J; ++j)
      if (!held[static_cast<std::size_t>(j)] && !is_linear[static_cast<std::size_t>(j)]) searched.push_back(j);
  }
  const int d_s = static_cast<int>(searched.size());

  // Build search axes.
  std::vector<std::vector<double>> axes(static_cast<std::size_t>(d_s));
  if (use_table_grid) {
    std::vector<double> t(static_cast<std::size_t>(n_use), 0.0);
    if (!F.data_column.empty()) {
      const int col_idx = F.data_column.back();
      const bool is_log_t = !F.data_names.empty() && F.data_names.back() == "log_t";
      for (int k = 0; k < n_use; ++k) {
        const double v = s.data_column[static_cast<std::size_t>(col_idx)][static_cast<std::size_t>(rows[k])];
        t[static_cast<std::size_t>(k)] = is_log_t ? (v == -1e5 ? 0.0 : std::exp(v)) : v;
      }
    }
    const double lo = *std::min_element(t.begin(), t.end());
    const double hi = *std::max_element(t.begin(), t.end());
    const double W = (hi - lo > 0.0) ? (hi - lo) : 1.0;
    double tp = std::numeric_limits<double>::infinity();
    for (double v : t)
      if (v > 0.0 && v < tp) tp = v;
    if (!std::isfinite(tp)) tp = 1.0;
    const double hi_pos = hi > 0.0 ? hi : 1.0;
    const double ll = std::log(tp), lh = std::log(hi_pos);
    const double lW = (lh - ll > 0.0) ? (lh - ll) : 1.0;

    auto table_axis = [&](int j) -> std::vector<double> {
      switch (rec.kind) {
        case nonlinear_model_kind::logistic3:
        case nonlinear_model_kind::gompertz:
          return j == 1 ? dns::lin_grid(lo - W / 4.0, hi + W / 2.0, 15) : dns::geo_grid(W / 100.0, W, 10);
        case nonlinear_model_kind::logistic4:
          return j == 2 ? dns::lin_grid(lo - W / 4.0, hi + W / 2.0, 15) : dns::geo_grid(W / 100.0, W, 10);
        case nonlinear_model_kind::richards5:
          if (j == 2) return dns::lin_grid(lo - W / 4.0, hi + W / 2.0, 12);
          if (j == 3) return dns::geo_grid(W / 100.0, W, 8);
          return {0.1, 0.5, 2.0, 8.0};
        case nonlinear_model_kind::hill:
        case nonlinear_model_kind::weibull_growth:
          if (j == 2) {
            auto g = dns::lin_grid(ll - lW / 4.0, lh + lW / 4.0, 15);
            for (double& v : g) v = std::exp(v);
            return g;
          }
          return dns::geo_grid(0.2, 20.0, 10);
        case nonlinear_model_kind::michaelis_menten:
          return dns::geo_grid(tp / 10.0, 10.0 * hi_pos, 20);
        case nonlinear_model_kind::asymptotic_exponential:
        case nonlinear_model_kind::biexponential:
        case nonlinear_model_kind::compartment1:
          return dns::geo_grid(0.05 / W, 100.0 / W, 20);
        case nonlinear_model_kind::von_bertalanffy:
          return j == 1 ? dns::geo_grid(0.05 / W, 100.0 / W, 20) : dns::lin_grid(lo - W, lo + W / 2.0, 16);
        case nonlinear_model_kind::gamma_pulse:
          return j == 1 ? dns::geo_grid(tp, hi_pos, 20) : dns::geo_grid(0.1, 100.0, 10);
      }
      return {1.0};
    };
    for (int a = 0; a < d_s; ++a) axes[static_cast<std::size_t>(a)] = table_axis(searched[static_cast<std::size_t>(a)]);
  } else if (d_s > 0) {
    std::vector<double> anchors;
    for (int col_idx : F.data_column) {
      std::vector<double> col(static_cast<std::size_t>(n_use));
      for (int k = 0; k < n_use; ++k)
        col[static_cast<std::size_t>(k)] = s.data_column[static_cast<std::size_t>(col_idx)][static_cast<std::size_t>(rows[k])];
      dns::append_column_anchors(col, true, anchors);
    }
    if (lin_params.empty() || F.data_column.empty()) dns::append_column_anchors(eta0, false, anchors);
    double c_min = 0.0, c_max = 0.0;
    if (!anchors.empty()) {
      c_min = *std::min_element(anchors.begin(), anchors.end());
      c_max = *std::max_element(anchors.begin(), anchors.end());
    }
    const double c_range = c_max - c_min;
    const int M = std::max(3, static_cast<int>(std::floor(std::pow(static_cast<double>(options.max_points), 1.0 / d_s) + 1e-9)));
    for (int a = 0; a < d_s; ++a) {
      const int j = searched[static_cast<std::size_t>(a)];
      const int inp = F.input[static_cast<std::size_t>(j)];
      const bool link_is_log = inp >= R && s.nodes[static_cast<std::size_t>(inp - R)].kind == pointwise_node_kind::link &&
                               !s.nodes[static_cast<std::size_t>(inp - R)].link.inverted &&
                               s.nodes[static_cast<std::size_t>(inp - R)].link.map == bijector::scalar_bijector_map::log;
      const bool log_axis = comp1_held || rec.log_j[static_cast<std::size_t>(j)] || link_is_log;
      std::vector<double> v;
      if (log_axis) {
        const double thr = 1e-6 * c_range;
        for (double c : anchors)
          if (c > thr && c > 0.0) v.push_back(std::log(c));
      } else {
        v = anchors;
      }
      if (v.empty()) v.push_back(0.0);
      const double vmin = *std::min_element(v.begin(), v.end());
      const double vmax = *std::max_element(v.begin(), v.end());
      const double d = std::max(vmax - vmin, 1.0);
      auto g = dns::lin_grid(vmin - d / 2.0, vmax + d / 2.0, M);
      if (log_axis) {
        for (double& val : g) val = std::exp(val);
      }
      axes[static_cast<std::size_t>(a)] = std::move(g);
    }
  }

  dns::formula_batch_evaluator eval(F, s, rows);
  std::vector<double> eval_out;
  std::vector<dns::candidate> top;
  const int stride = 1 + J;
  const bool biex_order = rec.is_table && rec.kind == nonlinear_model_kind::biexponential && !held[1] && !held[3];

  auto eval_grid_point = [&](const std::vector<double>& gvals) {
    if (comp1_unheld && !(gvals[0] > gvals[1])) return;
    if (biex_order && !(gvals[0] > gvals[1])) return;

    std::vector<double> u(static_cast<std::size_t>(J), 0.0);
    if (comp1_unheld) {
      const double nat[3] = {gvals[0], gvals[1], 1.0};
      for (int j = 0; j < 3; ++j)
        u[static_cast<std::size_t>(j)] = rec.log_j[static_cast<std::size_t>(j)] ? std::log(nat[j]) : nat[j];
    } else {
      for (int j = 0; j < J; ++j) {
        if (held[static_cast<std::size_t>(j)]) {
          const double hv = held_val[static_cast<std::size_t>(j)];
          if (rec.is_table && rec.log_j[static_cast<std::size_t>(j)]) {
            if (!(hv > 0.0)) return;
            u[static_cast<std::size_t>(j)] = std::log(hv);
          } else {
            u[static_cast<std::size_t>(j)] = hv;
          }
        }
      }
      for (int a = 0; a < d_s; ++a) {
        const int j = searched[static_cast<std::size_t>(a)];
        const double gv = gvals[static_cast<std::size_t>(a)];
        if (rec.log_j[static_cast<std::size_t>(j)]) {
          if (!(gv > 0.0)) return;
          u[static_cast<std::size_t>(j)] = std::log(gv);
        } else {
          u[static_cast<std::size_t>(j)] = gv;
        }
      }
    }

    eval.evaluate(u, eval_out);

    std::vector<double> known(static_cast<std::size_t>(n_use), 0.0);
    std::vector<std::vector<double>> X;
    if (comp1_unheld) {
      X.resize(1, std::vector<double>(static_cast<std::size_t>(n_use)));
      for (int k = 0; k < n_use; ++k) {
        const double val = eval_out[static_cast<std::size_t>(k) * stride];
        if (!std::isfinite(val)) return;
        X[0][static_cast<std::size_t>(k)] = val;
      }
    } else {
      for (int k = 0; k < n_use; ++k) {
        const double val = eval_out[static_cast<std::size_t>(k) * stride];
        if (!std::isfinite(val)) return;
        known[static_cast<std::size_t>(k)] = val;
      }
      for (int j : lin_params) {
        const int inp = F.input[static_cast<std::size_t>(j)];
        const bool is_wide = inp < R && !rec.log_j[static_cast<std::size_t>(j)];
        if (is_wide) {
          const auto& pr = preds[static_cast<std::size_t>(inp)];
          for (int k = 0; k < n_use; ++k) {
            const double df = eval_out[static_cast<std::size_t>(k) * stride + 1 + j];
            if (!std::isfinite(df)) return;
            known[static_cast<std::size_t>(k)] += pr.offset[static_cast<std::size_t>(k)] * df;
          }
          for (std::size_t c = 0; c < pr.X.size(); ++c) {
            std::vector<double> col(static_cast<std::size_t>(n_use));
            for (int k = 0; k < n_use; ++k) {
              const double v = pr.X[c][static_cast<std::size_t>(k)] * eval_out[static_cast<std::size_t>(k) * stride + 1 + j];
              if (!std::isfinite(v)) return;
              col[static_cast<std::size_t>(k)] = v;
            }
            X.push_back(std::move(col));
          }
        } else {
          std::vector<double> col(static_cast<std::size_t>(n_use));
          for (int k = 0; k < n_use; ++k) {
            const double df = eval_out[static_cast<std::size_t>(k) * stride + 1 + j];
            if (!std::isfinite(df)) return;
            col[static_cast<std::size_t>(k)] = df;
            if (rec.log_j[static_cast<std::size_t>(j)]) known[static_cast<std::size_t>(k)] -= df;
          }
          X.push_back(std::move(col));
        }
      }
    }

    std::vector<double> rhs(static_cast<std::size_t>(n_use));
    for (int k = 0; k < n_use; ++k) rhs[static_cast<std::size_t>(k)] = z0[static_cast<std::size_t>(k)] - known[static_cast<std::size_t>(k)];
    double rss = 0.0;
    std::vector<double> b = dns::start_least_squares(X, rhs, w0, rss);
    if (!std::isfinite(rss)) return;
    for (double bj : b)
      if (!std::isfinite(bj)) return;

    if (top.size() < 10 || rss < top.back().rss) {
      dns::candidate cand;
      cand.grid_vals = gvals;
      cand.b = std::move(b);
      cand.rss = rss;
      cand.known = std::move(known);
      cand.X = std::move(X);
      auto pos = std::lower_bound(top.begin(), top.end(), cand,
                                  [](const dns::candidate& a, const dns::candidate& c) { return a.rss < c.rss; });
      top.insert(pos, std::move(cand));
      if (top.size() > 10) top.pop_back();
    }
  };

  if (d_s == 0) {
    eval_grid_point({});
  } else {
    std::vector<std::size_t> idx(static_cast<std::size_t>(d_s), 0);
    std::vector<double> gvals(static_cast<std::size_t>(d_s), 0.0);
    while (true) {
      for (int a = 0; a < d_s; ++a) gvals[static_cast<std::size_t>(a)] = axes[static_cast<std::size_t>(a)][idx[static_cast<std::size_t>(a)]];
      eval_grid_point(gvals);
      int pos = d_s - 1;
      while (pos >= 0 && ++idx[static_cast<std::size_t>(pos)] >= axes[static_cast<std::size_t>(pos)].size()) {
        idx[static_cast<std::size_t>(pos)] = 0;
        --pos;
      }
      if (pos < 0) break;
    }
  }

  // Refine each kept candidate by up to 3 scoring steps at fixed grid values.
  std::vector<double> eta(static_cast<std::size_t>(n_use)), eta_try(static_cast<std::size_t>(n_use));
  std::vector<double> eta_p(static_cast<std::size_t>(n_use)), us(static_cast<std::size_t>(n_use)), ws(static_cast<std::size_t>(n_use));
  std::vector<double> ys(static_cast<std::size_t>(n_use));
  auto eval_ll = [&](const std::vector<double>& evec, bool with_sw) -> double {
    double sum_l = 0.0;
    for (int k = 0; k < n_use; ++k) {
      if (with_sw) {
        double l_i = 0.0;
        chain.eval_row(law, rows[static_cast<std::size_t>(k)], weight[static_cast<std::size_t>(k)],
                       evec[static_cast<std::size_t>(k)], eta_p[static_cast<std::size_t>(k)], l_i,
                       us[static_cast<std::size_t>(k)], ws[static_cast<std::size_t>(k)]);
        sum_l += l_i;
      } else {
        double dth_unused = 1.0;
        const double th_in = law.inside(chain.apply(evec[static_cast<std::size_t>(k)], dth_unused));
        sum_l += weight[static_cast<std::size_t>(k)] * law.log_density(rows[static_cast<std::size_t>(k)], th_in);
      }
    }
    return sum_l;
  };

  for (auto& cand : top) {
    const std::size_t ncol = cand.X.size();
    for (int k = 0; k < n_use; ++k) {
      double e = cand.known[static_cast<std::size_t>(k)];
      for (std::size_t c = 0; c < ncol; ++c) e += cand.X[c][static_cast<std::size_t>(k)] * cand.b[c];
      eta[static_cast<std::size_t>(k)] = e;
    }
    double ll_cur = eval_ll(eta, ncol > 0);
    if (std::isfinite(ll_cur) && ncol > 0) {
      for (int step = 0; step < 3; ++step) {
        for (int k = 0; k < n_use; ++k) {
          if (ws[static_cast<std::size_t>(k)] > 0.0) {
            const double yk = eta_p[static_cast<std::size_t>(k)] + us[static_cast<std::size_t>(k)] / ws[static_cast<std::size_t>(k)] -
                              cand.known[static_cast<std::size_t>(k)];
            if (std::isfinite(yk)) {
              ys[static_cast<std::size_t>(k)] = yk;
            } else {
              ys[static_cast<std::size_t>(k)] = 0.0;
              ws[static_cast<std::size_t>(k)] = 0.0;
            }
          } else {
            ys[static_cast<std::size_t>(k)] = 0.0;
          }
        }
        double rss_unused = 0.0;
        const std::vector<double> target = dns::start_least_squares(cand.X, ys, ws, rss_unused);
        bool target_ok = true;
        for (double v : target)
          if (!std::isfinite(v)) target_ok = false;
        if (!target_ok) break;
        bool accepted = false;
        double alpha = 1.0;
        std::vector<double> b_try(ncol);
        for (int h = 0; h <= 12; ++h) {
          for (std::size_t c = 0; c < ncol; ++c) b_try[c] = cand.b[c] + alpha * (target[c] - cand.b[c]);
          for (int k = 0; k < n_use; ++k) {
            double e = cand.known[static_cast<std::size_t>(k)];
            for (std::size_t c = 0; c < ncol; ++c) e += cand.X[c][static_cast<std::size_t>(k)] * b_try[c];
            eta_try[static_cast<std::size_t>(k)] = e;
          }
          const double ll_try = eval_ll(eta_try, false);
          if (std::isfinite(ll_try) && ll_try >= ll_cur) {
            cand.b = std::move(b_try);
            eta = eta_try;
            ll_cur = ll_try;
            accepted = true;
            break;
          }
          alpha *= 0.5;
        }
        if (!accepted) break;
        if (step < 2) (void)eval_ll(eta, true);
      }
    }
    cand.ll = ll_cur;
  }

  // Validate sign/range rules, build final parameter vectors, and sort by log-likelihood descending.
  struct valid_cand {
    double ll = 0.0;
    std::vector<double> u;
    std::vector<double> param_out;
    std::vector<double> b;
  };
  std::vector<valid_cand> kept;
  for (const auto& cand : top) {
    if (!std::isfinite(cand.ll)) continue;
    valid_cand vc;
    vc.ll = cand.ll;
    vc.u.assign(static_cast<std::size_t>(J), 0.0);
    vc.param_out.assign(static_cast<std::size_t>(J), 0.0);
    vc.b = cand.b;
    bool ok = true;
    if (comp1_unheld) {
      if (cand.b.empty() || !(cand.b[0] > 0.0) || !std::isfinite(cand.b[0])) {
        ok = false;
      } else {
        const double ka = cand.grid_vals[0], ke = cand.grid_vals[1];
        const double V = 1.0 / cand.b[0], Cl = ke * V;
        const double nat[3] = {ka, Cl, V};
        for (int j = 0; j < 3 && ok; ++j) {
          vc.param_out[static_cast<std::size_t>(j)] = nat[j];
          vc.u[static_cast<std::size_t>(j)] = rec.log_j[static_cast<std::size_t>(j)] ? std::log(nat[j]) : nat[j];
          if (!std::isfinite(vc.u[static_cast<std::size_t>(j)]) ||
              !dns::link_chain_forward_finite(s, F.input[static_cast<std::size_t>(j)], vc.u[static_cast<std::size_t>(j)]))
            ok = false;
        }
      }
    } else {
      for (int j = 0; j < J && ok; ++j) {
        if (held[static_cast<std::size_t>(j)]) {
          const double hv = held_val[static_cast<std::size_t>(j)];
          vc.param_out[static_cast<std::size_t>(j)] = hv;
          vc.u[static_cast<std::size_t>(j)] = (rec.is_table && rec.log_j[static_cast<std::size_t>(j)]) ? std::log(hv) : hv;
        }
      }
      for (int a = 0; a < d_s && ok; ++a) {
        const int j = searched[static_cast<std::size_t>(a)];
        const double gv = cand.grid_vals[static_cast<std::size_t>(a)];
        vc.u[static_cast<std::size_t>(j)] = rec.log_j[static_cast<std::size_t>(j)] ? std::log(gv) : gv;
        vc.param_out[static_cast<std::size_t>(j)] = rec.is_table ? gv : vc.u[static_cast<std::size_t>(j)];
        if (!dns::link_chain_forward_finite(s, F.input[static_cast<std::size_t>(j)], vc.u[static_cast<std::size_t>(j)]))
          ok = false;
      }
      std::size_t col_off = 0;
      for (int j : lin_params) {
        const int inp = F.input[static_cast<std::size_t>(j)];
        const bool is_wide = inp < R && !rec.log_j[static_cast<std::size_t>(j)];
        if (is_wide) {
          const auto& pr = preds[static_cast<std::size_t>(inp)];
          double mean_val = 0.0;
          for (int k = 0; k < n_use; ++k) {
            double v = pr.offset[static_cast<std::size_t>(k)];
            for (std::size_t c = 0; c < pr.X.size(); ++c) v += pr.X[c][static_cast<std::size_t>(k)] * cand.b[col_off + c];
            mean_val += v;
          }
          mean_val /= static_cast<double>(n_use);
          vc.u[static_cast<std::size_t>(j)] = mean_val;
          vc.param_out[static_cast<std::size_t>(j)] = mean_val;
          col_off += pr.X.size();
        } else {
          const double vj = cand.b[col_off++];
          if (rec.log_j[static_cast<std::size_t>(j)] && !(vj > 0.0)) {
            ok = false;
            break;
          }
          const double uj = rec.log_j[static_cast<std::size_t>(j)] ? std::log(vj) : vj;
          if (!std::isfinite(uj) || !dns::link_chain_forward_finite(s, inp, uj)) {
            ok = false;
            break;
          }
          vc.u[static_cast<std::size_t>(j)] = uj;
          vc.param_out[static_cast<std::size_t>(j)] = rec.is_table ? vj : uj;
        }
      }
    }
    if (ok) kept.push_back(std::move(vc));
  }

  if (kept.empty()) {
    std::string names;
    const auto& list = searched.empty() ? lin_params : searched;
    for (std::size_t i = 0; i < list.size(); ++i) {
      if (i > 0) names += ", ";
      names += F.param_names[static_cast<std::size_t>(list[i])];
    }
    if (names.empty()) {
      for (int j = 0; j < J; ++j) {
        if (j > 0) names += ", ";
        names += F.param_names[static_cast<std::size_t>(j)];
      }
    }
    dns::refuse("no start found for " + names);
  }

  std::stable_sort(kept.begin(), kept.end(),
                   [](const valid_cand& a, const valid_cand& b) { return a.ll > b.ll; });

  const int n_ret = options.n_starts > 0
                        ? options.n_starts
                        : ((rec.is_table && (rec.kind == nonlinear_model_kind::richards5 ||
                                             rec.kind == nonlinear_model_kind::biexponential)) ||
                           (!rec.is_table && d_s >= 3)
                               ? 3
                               : 1);
  const std::size_t n_out = std::min<std::size_t>(static_cast<std::size_t>(n_ret), kept.size());

  std::vector<int> intercept;
  std::vector<double> offset_mean;
  detail_inner_start::model_intercepts(m, intercept, offset_mean);

  std::vector<nonlinear_start> result;
  result.reserve(n_out);
  for (std::size_t ci = 0; ci < n_out; ++ci) {
    const auto& vc = kept[ci];
    std::vector<double> x = x_rest;
    for (int q = 0; q < static_cast<int>(s.param_value.size()); ++q) {
      if (q != param_p)
        dns::place_value(m, s, preds_all, intercept, offset_mean, x, s.param_value[static_cast<std::size_t>(q)],
                         law.theta0[static_cast<std::size_t>(q)]);
    }
    std::size_t col_off = 0;
    for (int j = 0; j < J; ++j) {
      const int inp = F.input[static_cast<std::size_t>(j)];
      if (!comp1_unheld && is_linear[static_cast<std::size_t>(j)] && inp < R && !rec.log_j[static_cast<std::size_t>(j)]) {
        const auto& pr = preds[static_cast<std::size_t>(inp)];
        for (std::size_t c = 0; c < pr.coords.size(); ++c)
          x[static_cast<std::size_t>(pr.coords[c])] = vc.b[col_off + c];
        col_off += pr.coords.size();
      } else {
        if (!comp1_unheld && is_linear[static_cast<std::size_t>(j)]) ++col_off;
        dns::place_value(m, s, preds_all, intercept, offset_mean, x, inp, vc.u[static_cast<std::size_t>(j)]);
      }
    }
    nonlinear_start ns;
    ns.x = row_model_chart_free(m, x);
    ns.log_likelihood = vc.ll;
    ns.parameter = vc.param_out;
    result.push_back(std::move(ns));
  }
  return result;
}

/**
 * \ingroup engine_nodes_curves_start
 * \brief Runs fit_inner() from each starting point in `starts` and returns the best succeeded optimum.
 *
 * Keeps the succeeded run with the lowest objective value (or the first run's report if none
 * succeed), sums kernel counts across all starts, and sets `report.starts` and
 * `report.start_kept`. After a stop request no further start runs, `report.starts` counts those that ran,
 * and the status is `stopped_by_request`.
 *
 * \tparam Objective Curvature objective type.
 * \tparam Newton Optimizer type (defaults to `optimizers::newton_optimizer<>`).
 * \param objective Inner objective.
 * \param starts Starting points returned by nonlinear_start_values().
 * \param newton Optimizer options.
 * \return Combined inner_fit_report.
 * \throws std::invalid_argument If `starts` is empty, or if fit_inner() throws on a start.
 * \see nonlinear_start_values(), fit_inner(), inner_fit_report, \ref engine_nodes_curves_start, \ref engine
 */
template <class Objective, class Newton = optimizers::newton_optimizer<>>
inner_fit_report fit_inner_from_starts(Objective& objective, const std::vector<nonlinear_start>& starts,
                                       const Newton& newton = {}) {
  if (starts.empty()) throw std::invalid_argument("fit_inner_from_starts: starts is empty");
  const int n_starts = static_cast<int>(starts.size());
  inner_fit_report kept;
  bool have_success = false;
  int kept_idx = 0;
  int n_run = 0;
  row_kernel_counts total;
  for (int s = 0; s < n_starts; ++s) {
    optimizers::optimizer_vector x0("laplace::engine::fit_inner_from_starts::x0", starts[static_cast<std::size_t>(s)].x.size());
    for (std::size_t j = 0; j < starts[static_cast<std::size_t>(s)].x.size(); ++j)
      x0(j) = starts[static_cast<std::size_t>(s)].x[j];
    inner_fit_report r = laplace::engine::fit_inner(objective, optimizers::optimizer_point(x0), newton);
    const auto status = r.optimizer.status;
    if (s == 0) {
      total = r.kernels;
      kept = std::move(r);
      have_success = optimizers::optimizer_succeeded(kept.optimizer.status);
      kept_idx = 0;
    } else {
      for (int k = 0; k < 5; ++k) total.calls[k] += r.kernels.calls[k];
      total.seconds += r.kernels.seconds;
      total.expected_fallbacks += r.kernels.expected_fallbacks;
      total.expected_not_finite += r.kernels.expected_not_finite;
      total.expected_unavailable += r.kernels.expected_unavailable;
      total.complete_data_fallbacks += r.kernels.complete_data_fallbacks;
      total.observed_kept += r.kernels.observed_kept;
      total.reused += r.kernels.reused;
      total.accumulator_route_used = r.kernels.accumulator_route_used;
      const bool ok = optimizers::optimizer_succeeded(r.optimizer.status);
      if (ok && (!have_success || r.optimizer.value < kept.optimizer.value)) {
        kept = std::move(r);
        have_success = true;
        kept_idx = s;
      }
    }
    ++n_run;
    if (status == optimizers::optimizer_status::stopped_by_request) {
      kept.optimizer.status = status;
      break;
    }
  }
  kept.kernels = total;
  kept.starts = n_run;
  kept.start_kept = kept_idx;
  return kept;
}

}  // namespace laplace::engine
