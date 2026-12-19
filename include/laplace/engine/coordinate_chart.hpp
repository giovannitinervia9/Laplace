// Coordinate charts for row models (laplace::engine, host code only).
//
// A chart replaces q model coordinates x_C (C the chart's coordinates in order) by free
// coordinates y_C through the inverse map h of laplace::bijector::pacf_ar_bijector(q):
// x_C = h(y_C), with x_k = y_k off every chart. Every row kernel and outer pass runs in x
// on f(x) = -sum_i w_i l_i(x), and the results are carried to y for phi(y) = f(h(y)) by
// the chain rule (Faa di Bruno) up to order 4. A model with no chart runs the x-space path
// unchanged.
#pragma once

#include <laplace/bijector/pacf_ar.hpp>
#include <laplace/engine/row_model.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_model_spec
 * \brief The derivatives of one chart instance's inverse map at \f$y\f$, dense in \f$y_C\f$.
 *
 * Holds the mapped coordinates \f$x_C = h(y_C)\f$ and the dense derivative arrays \f$J\f$ (\f$q^2\f$),
 * \f$h_2\f$ (\f$q^3\f$), \f$h_3\f$ (\f$q^4\f$), and \f$h_4\f$ (\f$q^5\f$), fully symmetric in their
 * last 2, 3, and 4 indices; arrays above the requested order are left empty.
 * \see row_chart_tensors(), row_chart_instance, \ref engine
 */
struct row_chart_derivatives {
  int q = 0;
  std::vector<double> x;              ///< \f$q\f$ values \f$h(y_C)\f$
  std::vector<double> J, h2, h3, h4;  ///< \f$q^2, q^3, q^4, q^5\f$ (\f$h_2\f$..\f$h_4\f$ empty above the order asked)
};

/**
 * \ingroup engine_model_spec
 * \brief Reports whether a built model has any coordinate chart instances.
 * \param m Built model.
 * \return True when `m.chart_instances` is non-empty.
 * \see row_chart_instance, \ref engine
 */
inline bool row_model_has_charts(const row_model& m) { return !m.chart_instances.empty(); }

/**
 * \ingroup engine_model_spec
 * \brief Evaluates the inverse map and its derivatives up to `order` (1 to 4) for every chart instance at `y`.
 * \param m Built model.
 * \param y Host free coordinates of length `m.n_coordinates()`.
 * \param order Highest derivative order to compute (1 to 4).
 * \return One row_chart_derivatives per instance in `m.chart_instances`.
 * \see row_chart_derivatives, row_chart_values(), \ref engine
 */
inline std::vector<row_chart_derivatives> row_chart_tensors(const row_model& m, const double* y, int order) {
  std::vector<row_chart_derivatives> out;
  out.reserve(m.chart_instances.size());
  for (const auto& inst : m.chart_instances) {
    const int q = static_cast<int>(inst.coordinates.size());
    row_chart_derivatives d;
    d.q = q;
    d.x.assign(static_cast<std::size_t>(q), 0.0);
    bijector::pacf_ar_bijector b(q);
    std::vector<double> w(static_cast<std::size_t>(b.scratch_size()), 0.0);
    double yl[8] = {};
    for (int a = 0; a < q; ++a) yl[a] = y[inst.coordinates[static_cast<std::size_t>(a)]];
    b.inverse(yl, d.x.data(), w.data());
    if (order >= 1) {
      d.J.assign(static_cast<std::size_t>(q) * q, 0.0);
      for (int i = 0; i < q; ++i) {
        const int idx[1] = {i};
        double val[8] = {};
        if (b.template inverse_dk<1>(yl, idx, val, w.data()))
          for (int a = 0; a < q; ++a) d.J[static_cast<std::size_t>(a) * q + i] = val[a];
      }
    }
    if (order >= 2) {
      d.h2.assign(static_cast<std::size_t>(q) * q * q, 0.0);
      for (int i = 0; i < q; ++i)
        for (int j = i; j < q; ++j) {
          const int idx[2] = {i, j};
          double val[8] = {};
          if (b.template inverse_dk<2>(yl, idx, val, w.data()))
            for (int a = 0; a < q; ++a) {
              d.h2[(static_cast<std::size_t>(a) * q + i) * q + j] = val[a];
              d.h2[(static_cast<std::size_t>(a) * q + j) * q + i] = val[a];
            }
        }
    }
    if (order >= 3) {
      d.h3.assign(static_cast<std::size_t>(q) * q * q * q, 0.0);
      for (int i = 0; i < q; ++i)
        for (int j = i; j < q; ++j)
          for (int k = j; k < q; ++k) {
            const int idx[3] = {i, j, k};
            double val[8] = {};
            if (b.template inverse_dk<3>(yl, idx, val, w.data())) {
              int p[3] = {i, j, k};
              do {
                for (int a = 0; a < q; ++a)
                  d.h3[((static_cast<std::size_t>(a) * q + p[0]) * q + p[1]) * q + p[2]] = val[a];
              } while (std::next_permutation(p, p + 3));
            }
          }
    }
    if (order >= 4) {
      d.h4.assign(static_cast<std::size_t>(q) * q * q * q * q, 0.0);
      for (int i = 0; i < q; ++i)
        for (int j = i; j < q; ++j)
          for (int k = j; k < q; ++k)
            for (int l = k; l < q; ++l) {
              const int idx[4] = {i, j, k, l};
              double val[8] = {};
              if (b.template inverse_dk<4>(yl, idx, val, w.data())) {
                int p[4] = {i, j, k, l};
                do {
                  for (int a = 0; a < q; ++a)
                    d.h4[(((static_cast<std::size_t>(a) * q + p[0]) * q + p[1]) * q + p[2]) * q + p[3]] = val[a];
                } while (std::next_permutation(p, p + 4));
              }
            }
    }
    out.push_back(std::move(d));
  }
  return out;
}

/**
 * \ingroup engine_model_spec
 * \brief Maps free coordinates `y` to model coordinates `x = h(y)` in place into `x`.
 * \param m Built model.
 * \param y Host free coordinates of length `m.n_coordinates()`.
 * \param x Output buffer of length `m.n_coordinates()` receiving the model coordinates.
 * \see row_model_chart_values(), \ref engine
 */
inline void row_chart_values(const row_model& m, const double* y, double* x) {
  const int N = m.n_coordinates();
  for (int i = 0; i < N; ++i) x[i] = y[i];
  for (const auto& inst : m.chart_instances) {
    const int q = static_cast<int>(inst.coordinates.size());
    bijector::pacf_ar_bijector b(q);
    std::vector<double> w(static_cast<std::size_t>(b.scratch_size()), 0.0);
    double yl[8] = {}, xl[8] = {};
    for (int a = 0; a < q; ++a) yl[a] = y[inst.coordinates[static_cast<std::size_t>(a)]];
    b.inverse(yl, xl, w.data());
    for (int a = 0; a < q; ++a) x[inst.coordinates[static_cast<std::size_t>(a)]] = xl[a];
  }
}

/**
 * \ingroup engine_model_spec
 * \brief Maps free coordinates `y` to model coordinates \f$x = h(y)\f$.
 * \param m Built model.
 * \param y Free coordinates of length `m.n_coordinates()`.
 * \return Model coordinates \f$x\f$ of length `m.n_coordinates()`.
 * \see row_chart_values(), row_model_chart_free(), \ref engine
 */
inline std::vector<double> row_model_chart_values(const row_model& m, const std::vector<double>& y) {
  const int N = m.n_coordinates();
  if (static_cast<int>(y.size()) != N)
    throw std::invalid_argument("row_model_chart_values: y must hold N numbers");
  std::vector<double> x(static_cast<std::size_t>(N));
  row_chart_values(m, y.data(), x.data());
  return x;
}

/**
 * \ingroup engine_model_spec
 * \brief Computes the Jacobian \f$J = \partial x_C / \partial y_C\f$ (row-major \f$q \times q\f$) of each chart instance at `y`.
 * \param m Built model.
 * \param y Free coordinates of length `m.n_coordinates()`.
 * \return One row-major \f$q \times q\f$ Jacobian vector per instance in `m.chart_instances`.
 * \see row_chart_tensors(), row_model_chart_values(), \ref engine
 */
inline std::vector<std::vector<double>> row_model_chart_jacobian(const row_model& m, const std::vector<double>& y) {
  const int N = m.n_coordinates();
  if (static_cast<int>(y.size()) != N)
    throw std::invalid_argument("row_model_chart_jacobian: y must hold N numbers");
  auto d = row_chart_tensors(m, y.data(), 1);
  std::vector<std::vector<double>> out;
  out.reserve(d.size());
  for (auto& di : d) out.push_back(std::move(di.J));
  return out;
}

/**
 * \ingroup engine_model_spec
 * \brief Maps model coordinates `x` to free coordinates \f$y = h^{-1}(x)\f$ through each chart's forward map.
 * \param m Built model.
 * \param x Model coordinates of length `m.n_coordinates()`.
 * \return Free coordinates \f$y\f$ of length `m.n_coordinates()`.
 * \see row_model_chart_values(), \ref engine
 */
inline std::vector<double> row_model_chart_free(const row_model& m, const std::vector<double>& x) {
  const int N = m.n_coordinates();
  if (static_cast<int>(x.size()) != N)
    throw std::invalid_argument("row_model_chart_free: x must hold N numbers");
  std::vector<double> y = x;
  for (const auto& inst : m.chart_instances) {
    const int q = static_cast<int>(inst.coordinates.size());
    bijector::pacf_ar_bijector b(q);
    std::vector<double> w(static_cast<std::size_t>(b.scratch_size()), 0.0);
    double xl[8] = {}, yl[8] = {};
    for (int a = 0; a < q; ++a) xl[a] = x[inst.coordinates[static_cast<std::size_t>(a)]];
    b.forward(xl, yl, w.data());
    for (int a = 0; a < q; ++a) {
      if (std::isnan(yl[a]))
        throw std::invalid_argument("the start of chart " + std::to_string(inst.chart) + " is not stationary");
      y[inst.coordinates[static_cast<std::size_t>(a)]] = yl[a];
    }
  }
  return y;
}

namespace detail_chart {

struct chart_layout {
  int N = 0;
  std::unordered_map<long long, int> pos;
  std::vector<std::vector<std::pair<int, int>>> nb;
  std::vector<int> chart_of, slot_of;
};

inline chart_layout make_chart_layout(const row_model& m) {
  chart_layout L;
  L.N = m.n_coordinates();
  L.nb.resize(static_cast<std::size_t>(L.N));
  L.chart_of.assign(static_cast<std::size_t>(L.N), -1);
  L.slot_of.assign(static_cast<std::size_t>(L.N), -1);
  const int I = static_cast<int>(m.information_row.size());
  L.pos.reserve(static_cast<std::size_t>(I) * 2);
  for (int p = 0; p < I; ++p) {
    const int r = m.information_row[static_cast<std::size_t>(p)];
    const int c = m.information_column[static_cast<std::size_t>(p)];
    L.pos[static_cast<long long>(r) * L.N + c] = p;
    L.nb[static_cast<std::size_t>(r)].emplace_back(c, p);
    if (r != c) L.nb[static_cast<std::size_t>(c)].emplace_back(r, p);
  }
  for (int k = 0; k < static_cast<int>(m.chart_instances.size()); ++k) {
    const auto& C = m.chart_instances[static_cast<std::size_t>(k)].coordinates;
    for (int a = 0; a < static_cast<int>(C.size()); ++a) {
      const int coord = C[static_cast<std::size_t>(a)];
      L.chart_of[static_cast<std::size_t>(coord)] = k;
      L.slot_of[static_cast<std::size_t>(coord)] = a;
    }
  }
  return L;
}

inline int at(const chart_layout& L, int r, int c) {
  if (r < c) std::swap(r, c);
  const auto it = L.pos.find(static_cast<long long>(r) * L.N + c);
  return it == L.pos.end() ? -1 : it->second;
}

inline double get(const chart_layout& L, const double* M, int r, int c) {
  const int p = at(L, r, c);
  return p < 0 ? 0.0 : M[p];
}

inline double get(const chart_layout& L, const std::vector<double>& M, int r, int c) {
  return get(L, M.data(), r, c);
}

inline void symv(const row_model& m, const std::vector<double>& M, const std::vector<double>& v,
                 std::vector<double>& out) {
  const int N = m.n_coordinates();
  const int I = static_cast<int>(m.information_row.size());
  out.assign(static_cast<std::size_t>(N), 0.0);
  for (int p = 0; p < I; ++p) {
    const int r = m.information_row[static_cast<std::size_t>(p)];
    const int c = m.information_column[static_cast<std::size_t>(p)];
    const double mp = M[static_cast<std::size_t>(p)];
    out[static_cast<std::size_t>(r)] += mp * v[static_cast<std::size_t>(c)];
    if (r != c) out[static_cast<std::size_t>(c)] += mp * v[static_cast<std::size_t>(r)];
  }
}

inline void apply_J(const row_model& m, const std::vector<row_chart_derivatives>& d, const std::vector<double>& v,
                    std::vector<double>& out) {
  out = v;
  for (std::size_t k = 0; k < m.chart_instances.size(); ++k) {
    const auto& C = m.chart_instances[k].coordinates;
    const int q = d[k].q;
    for (int a = 0; a < q; ++a) {
      double s = 0.0;
      for (int b = 0; b < q; ++b)
        s += d[k].J[static_cast<std::size_t>(a) * q + b] * v[static_cast<std::size_t>(C[static_cast<std::size_t>(b)])];
      out[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])] = s;
    }
  }
}

inline void apply_Jt(const row_model& m, const std::vector<row_chart_derivatives>& d, const std::vector<double>& g,
                     std::vector<double>& out) {
  out = g;
  for (std::size_t k = 0; k < m.chart_instances.size(); ++k) {
    const auto& C = m.chart_instances[k].coordinates;
    const int q = d[k].q;
    for (int b = 0; b < q; ++b) {
      double s = 0.0;
      for (int a = 0; a < q; ++a)
        s += d[k].J[static_cast<std::size_t>(a) * q + b] * g[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])];
      out[static_cast<std::size_t>(C[static_cast<std::size_t>(b)])] = s;
    }
  }
}

inline std::vector<double> sandwich_JtMJ(const row_model& m, const chart_layout& L,
                                         const std::vector<row_chart_derivatives>& d, const double* M) {
  const int I = static_cast<int>(m.information_row.size());
  std::vector<double> out(static_cast<std::size_t>(I), 0.0);
  for (int p = 0; p < I; ++p) {
    const int r = m.information_row[static_cast<std::size_t>(p)];
    const int c = m.information_column[static_cast<std::size_t>(p)];
    int ri[8], ci[8], nr = 0, nc = 0;
    double rw[8], cw[8];
    const int kr = L.chart_of[static_cast<std::size_t>(r)];
    if (kr < 0) {
      ri[0] = r;
      rw[0] = 1.0;
      nr = 1;
    } else {
      const auto& Cr = m.chart_instances[static_cast<std::size_t>(kr)].coordinates;
      const int qr = d[static_cast<std::size_t>(kr)].q;
      const int br = L.slot_of[static_cast<std::size_t>(r)];
      nr = qr;
      for (int a = 0; a < qr; ++a) {
        ri[a] = Cr[static_cast<std::size_t>(a)];
        rw[a] = d[static_cast<std::size_t>(kr)].J[static_cast<std::size_t>(a) * qr + br];
      }
    }
    const int kc = L.chart_of[static_cast<std::size_t>(c)];
    if (kc < 0) {
      ci[0] = c;
      cw[0] = 1.0;
      nc = 1;
    } else {
      const auto& Cc = m.chart_instances[static_cast<std::size_t>(kc)].coordinates;
      const int qc = d[static_cast<std::size_t>(kc)].q;
      const int bc = L.slot_of[static_cast<std::size_t>(c)];
      nc = qc;
      for (int a = 0; a < qc; ++a) {
        ci[a] = Cc[static_cast<std::size_t>(a)];
        cw[a] = d[static_cast<std::size_t>(kc)].J[static_cast<std::size_t>(a) * qc + bc];
      }
    }
    double s = 0.0;
    for (int i = 0; i < nr; ++i)
      for (int j = 0; j < nc; ++j) s += rw[i] * get(L, M, ri[i], ci[j]) * cw[j];
    out[static_cast<std::size_t>(p)] = s;
  }
  return out;
}

inline std::vector<double> sandwich_JMJt(const row_model& m, const chart_layout& L,
                                         const std::vector<row_chart_derivatives>& d, const double* M) {
  const int I = static_cast<int>(m.information_row.size());
  std::vector<double> out(static_cast<std::size_t>(I), 0.0);
  for (int p = 0; p < I; ++p) {
    const int r = m.information_row[static_cast<std::size_t>(p)];
    const int c = m.information_column[static_cast<std::size_t>(p)];
    int ri[8], ci[8], nr = 0, nc = 0;
    double rw[8], cw[8];
    const int kr = L.chart_of[static_cast<std::size_t>(r)];
    if (kr < 0) {
      ri[0] = r;
      rw[0] = 1.0;
      nr = 1;
    } else {
      const auto& Cr = m.chart_instances[static_cast<std::size_t>(kr)].coordinates;
      const int qr = d[static_cast<std::size_t>(kr)].q;
      const int ar = L.slot_of[static_cast<std::size_t>(r)];
      nr = qr;
      for (int b = 0; b < qr; ++b) {
        ri[b] = Cr[static_cast<std::size_t>(b)];
        rw[b] = d[static_cast<std::size_t>(kr)].J[static_cast<std::size_t>(ar) * qr + b];
      }
    }
    const int kc = L.chart_of[static_cast<std::size_t>(c)];
    if (kc < 0) {
      ci[0] = c;
      cw[0] = 1.0;
      nc = 1;
    } else {
      const auto& Cc = m.chart_instances[static_cast<std::size_t>(kc)].coordinates;
      const int qc = d[static_cast<std::size_t>(kc)].q;
      const int ac = L.slot_of[static_cast<std::size_t>(c)];
      nc = qc;
      for (int b = 0; b < qc; ++b) {
        ci[b] = Cc[static_cast<std::size_t>(b)];
        cw[b] = d[static_cast<std::size_t>(kc)].J[static_cast<std::size_t>(ac) * qc + b];
      }
    }
    double s = 0.0;
    for (int i = 0; i < nr; ++i)
      for (int j = 0; j < nc; ++j) s += rw[i] * get(L, M, ri[i], ci[j]) * cw[j];
    out[static_cast<std::size_t>(p)] = s;
  }
  return out;
}

inline double mjw(const row_model& m, const chart_layout& L, const std::vector<row_chart_derivatives>& d,
                  const double* M, const std::vector<double>& W, int i, int r) {
  double s = 0.0;
  for (const auto& [j, p1] : L.nb[static_cast<std::size_t>(i)]) {
    const int kj = L.chart_of[static_cast<std::size_t>(j)];
    double jw = 0.0;
    if (kj < 0) {
      jw = get(L, W, j, r);
    } else {
      const auto& Cj = m.chart_instances[static_cast<std::size_t>(kj)].coordinates;
      const int qj = d[static_cast<std::size_t>(kj)].q;
      const int aj = L.slot_of[static_cast<std::size_t>(j)];
      for (int b = 0; b < qj; ++b)
        jw += d[static_cast<std::size_t>(kj)].J[static_cast<std::size_t>(aj) * qj + b] *
              get(L, W, Cj[static_cast<std::size_t>(b)], r);
    }
    s += M[p1] * jw;
  }
  return s;
}

inline double mj(const row_model& m, const chart_layout& L, const std::vector<row_chart_derivatives>& d,
                 const double* M, int i, int s) {
  const int ks = L.chart_of[static_cast<std::size_t>(s)];
  if (ks < 0) return get(L, M, i, s);
  const auto& Cs = m.chart_instances[static_cast<std::size_t>(ks)].coordinates;
  const int qs = d[static_cast<std::size_t>(ks)].q;
  const int bs = L.slot_of[static_cast<std::size_t>(s)];
  double sum = 0.0;
  for (int a = 0; a < qs; ++a)
    sum += get(L, M, i, Cs[static_cast<std::size_t>(a)]) *
           d[static_cast<std::size_t>(ks)].J[static_cast<std::size_t>(a) * qs + bs];
  return sum;
}

}  // namespace detail_chart

/**
 * \ingroup engine_model_spec
 * \brief Carries the assembled gradient and information from model coordinates \f$x\f$ to free coordinates \f$y\f$.
 *
 * Replaces `gradient` (when non-empty) with \f$J^\top g\f$ and `information` (when non-empty) with
 * \f$J^\top H J\f$, adding the second-derivative term \f$\sum_a g_{C[a]} h_{2,abc}\f$ on each chart instance
 * when `level` is `row_quantity::observed_information`.
 * \param m Built model.
 * \param d Chart derivatives evaluated at \f$y\f$ (at least order 1, or order 2 for `observed_information`).
 * \param level Requested assembly quantity.
 * \param gradient Gradient in \f$x\f$ on entry (or empty); replaced by gradient in \f$y\f$.
 * \param information Information in \f$x\f$ on entry (or empty); replaced by information in \f$y\f$.
 * \see row_chart_tensors(), assemble_row_model(), \ref engine
 */
inline void row_chart_inner(const row_model& m, const std::vector<row_chart_derivatives>& d, row_quantity level,
                            std::vector<double>& gradient, std::vector<double>& information) {
  std::vector<double> gx;
  if (!gradient.empty()) {
    gx = gradient;
    detail_chart::apply_Jt(m, d, gx, gradient);
  }
  if (!information.empty()) {
    const auto L = detail_chart::make_chart_layout(m);
    information = detail_chart::sandwich_JtMJ(m, L, d, information.data());
    if (level == row_quantity::observed_information) {
      for (std::size_t k = 0; k < m.chart_instances.size(); ++k) {
        const auto& C = m.chart_instances[k].coordinates;
        const int q = d[k].q;
        for (int b = 0; b < q; ++b)
          for (int c = 0; c <= b; ++c) {
            const int p = detail_chart::at(L, C[static_cast<std::size_t>(b)], C[static_cast<std::size_t>(c)]);
            if (p < 0) continue;
            double s = 0.0;
            for (int a = 0; a < q; ++a)
              s += gx[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])] *
                   d[k].h2[(static_cast<std::size_t>(a) * q + b) * q + c];
            information[static_cast<std::size_t>(p)] += s;
          }
      }
    }
  }
}

/**
 * \ingroup engine_model_spec
 * \brief Carries an outer pass of order 3 or 4 from model coordinates \f$x\f$ to free coordinates \f$y\f$.
 *
 * Applies the chain rule up to order 4 to combine the \f$x\f$-space outer pass output `pass_x` (run with
 * \f$H_x = J W J^\top\f$ and directions \f$u_\alpha = J v_\alpha\f$), the \f$x\f$-space gradient `g` and
 * observed Hessian `H`, and the chart derivatives `d` into the \f$y\f$-space outer pass layout `pass_y`.
 * \param m Built model.
 * \param d Chart derivatives evaluated at \f$y\f$ up to `order`.
 * \param g Gradient of \f$f\f$ in \f$x\f$ (length \f$N\f$).
 * \param H Observed Hessian of \f$f\f$ in \f$x\f$ on the information layout.
 * \param W Inverse Hessian \f$H^{-1}\f$ in \f$y\f$ on the information layout.
 * \param v Directions \f$v_\alpha\f$ in \f$y\f$ (each of length \f$N\f$).
 * \param pass_x Outer pass output in \f$x\f$ (outer_pass_layout).
 * \param order Pass order (3 or 4).
 * \param pass_y Output vector receiving the outer pass in \f$y\f$, of the same size as `pass_x`.
 * \see row_chart_tensors(), assemble_outer_row_model(), \ref engine
 */
inline void row_chart_outer(const row_model& m, const std::vector<row_chart_derivatives>& d,
                            const std::vector<double>& g, const std::vector<double>& H,
                            const std::vector<double>& W, const std::vector<std::vector<double>>& v,
                            const std::vector<double>& pass_x, int order, std::vector<double>& pass_y) {
  const int N = m.n_coordinates();
  const int I = m.view.information_size;
  const int A = static_cast<int>(v.size());
  const int npairs = A * (A + 1) / 2;
  const std::size_t K = m.chart_instances.size();
  const auto L = detail_chart::make_chart_layout(m);
  pass_y.assign(pass_x.size(), 0.0);

  // m_vec[C[a]] = sum_{r,s} W(C[r], C[s]) h2[a, r, s]; Hm = H m_vec
  std::vector<double> m_vec(static_cast<std::size_t>(N), 0.0);
  for (std::size_t k = 0; k < K; ++k) {
    const auto& C = m.chart_instances[k].coordinates;
    const int q = d[k].q;
    for (int r = 0; r < q; ++r)
      for (int s = 0; s < q; ++s) {
        const double wrs = detail_chart::get(L, W, C[static_cast<std::size_t>(r)], C[static_cast<std::size_t>(s)]);
        for (int a = 0; a < q; ++a)
          m_vec[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])] +=
              wrs * d[k].h2[(static_cast<std::size_t>(a) * q + r) * q + s];
      }
  }
  std::vector<double> Hm;
  detail_chart::symv(m, H, m_vec, Hm);

  // P^k[a][r] = (H J W)_{C^k[a], C^k[r]}
  std::vector<std::vector<double>> P(K);
  for (std::size_t k = 0; k < K; ++k) {
    const auto& C = m.chart_instances[k].coordinates;
    const int q = d[k].q;
    P[k].resize(static_cast<std::size_t>(q) * q);
    for (int a = 0; a < q; ++a)
      for (int r = 0; r < q; ++r)
        P[k][static_cast<std::size_t>(a) * q + r] =
            detail_chart::mjw(m, L, d, H.data(), W, C[static_cast<std::size_t>(a)], C[static_cast<std::size_t>(r)]);
  }

  // tau_y = J'(tau_x + Hm) + chart terms
  std::vector<double> tau_tmp(static_cast<std::size_t>(N));
  for (int i = 0; i < N; ++i)
    tau_tmp[static_cast<std::size_t>(i)] = pass_x[static_cast<std::size_t>(i)] + Hm[static_cast<std::size_t>(i)];
  std::vector<double> tau_y;
  detail_chart::apply_Jt(m, d, tau_tmp, tau_y);
  for (std::size_t k = 0; k < K; ++k) {
    const auto& C = m.chart_instances[k].coordinates;
    const int q = d[k].q;
    for (int c = 0; c < q; ++c) {
      double add = 0.0;
      for (int r = 0; r < q; ++r)
        for (int a = 0; a < q; ++a)
          add += 2.0 * d[k].h2[(static_cast<std::size_t>(a) * q + r) * q + c] *
                 P[k][static_cast<std::size_t>(a) * q + r];
      for (int r = 0; r < q; ++r)
        for (int s = 0; s < q; ++s) {
          const double wrs = detail_chart::get(L, W, C[static_cast<std::size_t>(r)], C[static_cast<std::size_t>(s)]);
          double gh3 = 0.0;
          for (int a = 0; a < q; ++a)
            gh3 += g[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])] *
                   d[k].h3[((static_cast<std::size_t>(a) * q + r) * q + s) * q + c];
          add += wrs * gh3;
        }
      tau_y[static_cast<std::size_t>(C[static_cast<std::size_t>(c)])] += add;
    }
  }
  for (int i = 0; i < N; ++i) pass_y[static_cast<std::size_t>(i)] = tau_y[static_cast<std::size_t>(i)];
  if (order == 3) return;

  // Order 4: per-direction quantities
  std::vector<std::vector<double>> u(static_cast<std::size_t>(A));
  std::vector<std::vector<double>> Hu(static_cast<std::size_t>(A));
  std::vector<std::vector<std::vector<double>>> h2v(static_cast<std::size_t>(A), std::vector<std::vector<double>>(K));
  std::vector<std::vector<std::vector<double>>> h3v(static_cast<std::size_t>(A), std::vector<std::vector<double>>(K));
  std::vector<std::vector<std::vector<double>>> PT(static_cast<std::size_t>(A), std::vector<std::vector<double>>(K));
  std::vector<std::vector<std::vector<double>>> F(static_cast<std::size_t>(A), std::vector<std::vector<double>>(K));
  std::vector<std::vector<std::vector<double>>> wh3v(static_cast<std::size_t>(A), std::vector<std::vector<double>>(K));

  for (int al = 0; al < A; ++al) {
    const auto aidx = static_cast<std::size_t>(al);
    detail_chart::apply_J(m, d, v[aidx], u[aidx]);
    detail_chart::symv(m, H, u[aidx], Hu[aidx]);
    const double* Tx_al = pass_x.data() + N + al * I;
    for (std::size_t k = 0; k < K; ++k) {
      const auto& C = m.chart_instances[k].coordinates;
      const int q = d[k].q;
      h2v[aidx][k].assign(static_cast<std::size_t>(q) * q, 0.0);
      h3v[aidx][k].assign(static_cast<std::size_t>(q) * q * q, 0.0);
      PT[aidx][k].resize(static_cast<std::size_t>(q) * q);
      wh3v[aidx][k].assign(static_cast<std::size_t>(q), 0.0);
      for (int a = 0; a < q; ++a)
        for (int r = 0; r < q; ++r) {
          double s2 = 0.0;
          for (int c = 0; c < q; ++c)
            s2 += d[k].h2[(static_cast<std::size_t>(a) * q + r) * q + c] *
                  v[aidx][static_cast<std::size_t>(C[static_cast<std::size_t>(c)])];
          h2v[aidx][k][static_cast<std::size_t>(a) * q + r] = s2;
          PT[aidx][k][static_cast<std::size_t>(a) * q + r] =
              detail_chart::mjw(m, L, d, Tx_al, W, C[static_cast<std::size_t>(a)], C[static_cast<std::size_t>(r)]);
          for (int s = 0; s < q; ++s) {
            double s3 = 0.0;
            for (int c = 0; c < q; ++c)
              s3 += d[k].h3[((static_cast<std::size_t>(a) * q + r) * q + s) * q + c] *
                    v[aidx][static_cast<std::size_t>(C[static_cast<std::size_t>(c)])];
            h3v[aidx][k][(static_cast<std::size_t>(a) * q + r) * q + s] = s3;
          }
        }
      for (int r = 0; r < q; ++r)
        for (int s = 0; s < q; ++s) {
          const double wrs = detail_chart::get(L, W, C[static_cast<std::size_t>(r)], C[static_cast<std::size_t>(s)]);
          for (int a = 0; a < q; ++a)
            wh3v[aidx][k][static_cast<std::size_t>(a)] +=
                wrs * h3v[aidx][k][(static_cast<std::size_t>(a) * q + r) * q + s];
        }
    }
    // F_al^k[a][r] = sum_{(j, p) in nb[C^k[a]]} H[p] * f_al(j, C^k[r])
    for (std::size_t k = 0; k < K; ++k) {
      const auto& C = m.chart_instances[k].coordinates;
      const int q = d[k].q;
      F[aidx][k].assign(static_cast<std::size_t>(q) * q, 0.0);
      for (int a = 0; a < q; ++a) {
        const int ca = C[static_cast<std::size_t>(a)];
        for (int r = 0; r < q; ++r) {
          const int cr = C[static_cast<std::size_t>(r)];
          double sum = 0.0;
          for (const auto& [j, p] : L.nb[static_cast<std::size_t>(ca)]) {
            const int kj = L.chart_of[static_cast<std::size_t>(j)];
            if (kj < 0) continue;
            const auto& Cj = m.chart_instances[static_cast<std::size_t>(kj)].coordinates;
            const int qj = d[static_cast<std::size_t>(kj)].q;
            const int aj = L.slot_of[static_cast<std::size_t>(j)];
            double f_jr = 0.0;
            for (int sb = 0; sb < qj; ++sb)
              f_jr += detail_chart::get(L, W, cr, Cj[static_cast<std::size_t>(sb)]) *
                      h2v[aidx][static_cast<std::size_t>(kj)][static_cast<std::size_t>(aj) * qj + sb];
            sum += H[static_cast<std::size_t>(p)] * f_jr;
          }
          F[aidx][k][static_cast<std::size_t>(a) * q + r] = sum;
        }
      }
    }

    // T_y[v_al] = sandwich_JtMJ(T_x[u_al]) + D_al
    std::vector<double> Ty = detail_chart::sandwich_JtMJ(m, L, d, Tx_al);
    for (int p = 0; p < I; ++p) {
      const int r = m.information_row[static_cast<std::size_t>(p)];
      const int c = m.information_column[static_cast<std::size_t>(p)];
      double add = 0.0;
      const int kr = L.chart_of[static_cast<std::size_t>(r)];
      if (kr >= 0) {
        const auto k = static_cast<std::size_t>(kr);
        const auto& Ck = m.chart_instances[k].coordinates;
        const int q = d[k].q;
        const int rr = L.slot_of[static_cast<std::size_t>(r)];
        for (int a = 0; a < q; ++a)
          add += h2v[aidx][k][static_cast<std::size_t>(a) * q + rr] *
                 detail_chart::mj(m, L, d, H.data(), Ck[static_cast<std::size_t>(a)], c);
      }
      const int kc = L.chart_of[static_cast<std::size_t>(c)];
      if (kc >= 0) {
        const auto k = static_cast<std::size_t>(kc);
        const auto& Ck = m.chart_instances[k].coordinates;
        const int q = d[k].q;
        const int cc = L.slot_of[static_cast<std::size_t>(c)];
        for (int a = 0; a < q; ++a)
          add += h2v[aidx][k][static_cast<std::size_t>(a) * q + cc] *
                 detail_chart::mj(m, L, d, H.data(), Ck[static_cast<std::size_t>(a)], r);
      }
      if (kr >= 0 && kr == kc) {
        const auto k = static_cast<std::size_t>(kr);
        const auto& Ck = m.chart_instances[k].coordinates;
        const int q = d[k].q;
        const int rr = L.slot_of[static_cast<std::size_t>(r)];
        const int cc = L.slot_of[static_cast<std::size_t>(c)];
        for (int a = 0; a < q; ++a) {
          const auto ca = static_cast<std::size_t>(Ck[static_cast<std::size_t>(a)]);
          add += Hu[aidx][ca] * d[k].h2[(static_cast<std::size_t>(a) * q + rr) * q + cc] +
                 g[ca] * h3v[aidx][k][(static_cast<std::size_t>(a) * q + rr) * q + cc];
        }
      }
      Ty[static_cast<std::size_t>(p)] += add;
    }
    const int off_t = N + al * I;
    for (int p = 0; p < I; ++p)
      pass_y[static_cast<std::size_t>(off_t + p)] = Ty[static_cast<std::size_t>(p)];
  }

  // Pair terms T_y[v_al, v_be] and q_y,ab
  int ab = 0;
  for (int al = 0; al < A; ++al) {
    for (int be = al; be < A; ++be, ++ab) {
      const auto aidx = static_cast<std::size_t>(al);
      const auto bidx = static_cast<std::size_t>(be);
      std::vector<double> h2vv_full(static_cast<std::size_t>(N), 0.0);
      std::vector<std::vector<double>> h3vv(K), h4vv(K);
      for (std::size_t k = 0; k < K; ++k) {
        const auto& C = m.chart_instances[k].coordinates;
        const int q = d[k].q;
        h3vv[k].assign(static_cast<std::size_t>(q) * q, 0.0);
        h4vv[k].assign(static_cast<std::size_t>(q) * q * q, 0.0);
        for (int a = 0; a < q; ++a) {
          double s2 = 0.0;
          for (int r = 0; r < q; ++r)
            for (int s = 0; s < q; ++s)
              s2 += d[k].h2[(static_cast<std::size_t>(a) * q + r) * q + s] *
                    v[aidx][static_cast<std::size_t>(C[static_cast<std::size_t>(r)])] *
                    v[bidx][static_cast<std::size_t>(C[static_cast<std::size_t>(s)])];
          h2vv_full[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])] = s2;
          for (int r = 0; r < q; ++r) {
            double s3 = 0.0;
            for (int c = 0; c < q; ++c)
              for (int e = 0; e < q; ++e)
                s3 += d[k].h3[((static_cast<std::size_t>(a) * q + r) * q + c) * q + e] *
                      v[aidx][static_cast<std::size_t>(C[static_cast<std::size_t>(c)])] *
                      v[bidx][static_cast<std::size_t>(C[static_cast<std::size_t>(e)])];
            h3vv[k][static_cast<std::size_t>(a) * q + r] = s3;
            for (int s = 0; s < q; ++s) {
              double s4 = 0.0;
              for (int c = 0; c < q; ++c)
                for (int e = 0; e < q; ++e)
                  s4 += d[k].h4[(((static_cast<std::size_t>(a) * q + r) * q + s) * q + c) * q + e] *
                        v[aidx][static_cast<std::size_t>(C[static_cast<std::size_t>(c)])] *
                        v[bidx][static_cast<std::size_t>(C[static_cast<std::size_t>(e)])];
              h4vv[k][(static_cast<std::size_t>(a) * q + r) * q + s] = s4;
            }
          }
        }
      }
      std::vector<double> Hh2vv;
      detail_chart::symv(m, H, h2vv_full, Hh2vv);

      const int off_tt = N + A * I + ab * N;
      std::vector<double> tt_tmp(static_cast<std::size_t>(N));
      for (int i = 0; i < N; ++i)
        tt_tmp[static_cast<std::size_t>(i)] =
            pass_x[static_cast<std::size_t>(off_tt + i)] + Hh2vv[static_cast<std::size_t>(i)];
      std::vector<double> tt_y;
      detail_chart::apply_Jt(m, d, tt_tmp, tt_y);
      for (std::size_t k = 0; k < K; ++k) {
        const auto& C = m.chart_instances[k].coordinates;
        const int q = d[k].q;
        for (int c = 0; c < q; ++c) {
          double add = 0.0;
          for (int a = 0; a < q; ++a) {
            const auto ca = static_cast<std::size_t>(C[static_cast<std::size_t>(a)]);
            add += h2v[aidx][k][static_cast<std::size_t>(a) * q + c] * Hu[bidx][ca] +
                   h2v[bidx][k][static_cast<std::size_t>(a) * q + c] * Hu[aidx][ca] +
                   g[ca] * h3vv[k][static_cast<std::size_t>(a) * q + c];
          }
          tt_y[static_cast<std::size_t>(C[static_cast<std::size_t>(c)])] += add;
        }
      }
      for (int i = 0; i < N; ++i)
        pass_y[static_cast<std::size_t>(off_tt + i)] = tt_y[static_cast<std::size_t>(i)];

      const int off_q = N + A * I + npairs * N + ab;
      double qy = pass_x[static_cast<std::size_t>(off_q)];
      for (int i = 0; i < N; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        qy += m_vec[idx] * pass_x[static_cast<std::size_t>(off_tt + i)] + pass_x[idx] * h2vv_full[idx] +
              m_vec[idx] * Hh2vv[idx];
      }
      for (std::size_t k = 0; k < K; ++k) {
        const auto& C = m.chart_instances[k].coordinates;
        const int q = d[k].q;
        for (int r = 0; r < q; ++r)
          for (int a = 0; a < q; ++a) {
            const auto ar = static_cast<std::size_t>(a) * q + r;
            qy += 2.0 * (h2v[aidx][k][ar] * PT[bidx][k][ar] + h2v[bidx][k][ar] * PT[aidx][k][ar]);
            qy += h2v[aidx][k][ar] * F[bidx][k][ar] + h2v[bidx][k][ar] * F[aidx][k][ar];
            qy += 2.0 * h3vv[k][ar] * P[k][ar];
          }
        for (int a = 0; a < q; ++a) {
          const auto ca = static_cast<std::size_t>(C[static_cast<std::size_t>(a)]);
          qy += wh3v[aidx][k][static_cast<std::size_t>(a)] * Hu[bidx][ca] +
                wh3v[bidx][k][static_cast<std::size_t>(a)] * Hu[aidx][ca];
        }
        for (int r = 0; r < q; ++r)
          for (int s = 0; s < q; ++s) {
            const double wrs = detail_chart::get(L, W, C[static_cast<std::size_t>(r)], C[static_cast<std::size_t>(s)]);
            for (int a = 0; a < q; ++a)
              qy += wrs * g[static_cast<std::size_t>(C[static_cast<std::size_t>(a)])] *
                    h4vv[k][(static_cast<std::size_t>(a) * q + r) * q + s];
          }
      }
      pass_y[static_cast<std::size_t>(off_q)] = qy;
    }
  }
}

}  // namespace laplace::engine
