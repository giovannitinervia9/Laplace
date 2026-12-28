#pragma once

// Restricted likelihood (REML) by the Laplace approximation for a model whose subjects have random break-points,
// its importance-sampling check and the smallest curvature of the integrated coefficients (laplace::engine). For
// merged histories: by weighted points its derivatives are not reliable. Host only.

#include <laplace/engine/break_point_subjects.hpp>
#include <laplace/engine/weighted_points.hpp>
#include <laplace/math/normal.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace laplace::engine::detail_break_point_restricted {

using vec = std::vector<double>;

inline optimizers::optimizer_vector as_view(const vec& u) {
  optimizers::optimizer_vector v("u", u.size());
  std::copy(u.begin(), u.end(), v.data());
  return v;
}

// Multiply R (p x p by rows) on the right by K^-T, where K is lower triangular packed by rows.
inline vec right_solve_transpose(const vec& R, const vec& K, std::size_t p) {
  vec out(p * p, 0.0);
  for (std::size_t i = 0; i < p; ++i) {
    for (std::size_t k = 0; k < p; ++k) {
      double s = R[i * p + k];
      for (std::size_t j = 0; j < k; ++j) s -= K[k * (k + 1) / 2 + j] * out[i * p + j];
      out[i * p + k] = s / K[k * (k + 1) / 2 + k];
    }
  }
  return out;
}

// Inverse of a lower triangular matrix L packed by rows, returned full p x p by rows.
inline vec lower_inverse(const vec& L, std::size_t p) {
  vec inv(p * p, 0.0);
  for (std::size_t j = 0; j < p; ++j) {
    for (std::size_t i = j; i < p; ++i) {
      double s = i == j ? 1.0 : 0.0;
      for (std::size_t k = j; k < i; ++k) s -= L[i * (i + 1) / 2 + k] * inv[k * p + j];
      inv[i * p + j] = s / L[i * (i + 1) / 2 + i];
    }
  }
  return inv;
}

template <class List>
class restricted_likelihood {
 public:
  using vec = std::vector<double>;

  // place_points() comes before begin(); keep_share as in break_point_fit_options.
  restricted_likelihood(break_point_subjects<List>& c, std::vector<int> integrated, std::vector<int> searched,
                        double keep_share)
      : c_(c), integrated_(std::move(integrated)), searched_(std::move(searched)), keep_share_(keep_share) {}

  bool begin(const vec& u) {
    const std::size_t A = static_cast<std::size_t>(c_.n_outer());
    const std::size_t p = integrated_.size();
    const std::size_t n = searched_.size();
    u_ = u;
    D_.assign(p * n, 0.0);
    has_last_ = false;
    const double f0 = c_.value(as_view(u_));
    if (!std::isfinite(f0)) return false;

    vec all(A * A), H(p * p);
    if (!c_.second_derivatives(as_view(u_), all.data())) return false;
    for (std::size_t i = 0; i < p; ++i)
      for (std::size_t j = 0; j < p; ++j) H[i * p + j] = all[static_cast<std::size_t>(integrated_[i]) * A + static_cast<std::size_t>(integrated_[j])];

    vec L;
    L.reserve(p * (p + 1) / 2);
    for (std::size_t i = 0; i < p; ++i)
      for (std::size_t j = 0; j <= i; ++j) L.push_back(0.5 * (H[i * p + j] + H[j * p + i]));

    R_.assign(p * p, 0.0);
    log_det_R_ = 0.0;
    if (detail_weighted_points::cholesky(L.data(), static_cast<int>(p))) {
      for (std::size_t i = 0; i < p; ++i) R_[i * p + i] = 1.0;
      R_ = right_solve_transpose(R_, L, p);
      for (std::size_t i = 0; i < p; ++i) log_det_R_ -= std::log(L[i * (i + 1) / 2 + i]);
    } else {
      for (std::size_t i = 0; i < p; ++i) {
        const double h_ii = std::isfinite(H[i * p + i]) ? std::max(std::abs(H[i * p + i]), 1e-6) : 1.0;
        const double d = 1.0 / std::sqrt(h_ii);
        R_[i * p + i] = d;
        log_det_R_ += std::log(d);
      }
    }
    first_ = kept_ = {u_, D_, R_, log_det_R_, std::numeric_limits<double>::infinity()};
    return true;
  }

  // The evaluation starts from the place with the lowest value so far and, where that fails, from the one of begin():
  // the maximum of the integrated coefficients may be lost from the first and not from the second.
  double value_gradient(const vec& theta, vec& gradient) {
    const double V = evaluate(theta, gradient, kept_);
    return std::isfinite(V) || !std::isfinite(kept_.value) ? V : evaluate(theta, gradient, first_);
  }
  // The second derivatives of the last value in the searched entries, by rows. Along entry a the integrated coefficients
  // move by their column of D; with m_a that direction in all the entries, r_k the columns of the root R of the inverse of
  // H and T the vector of the derivatives of tr(R' H R),
  //   V_ab = M[m_a, m_b] + (sum_k (M[m_a, m_b, r_k, r_k] - T(r_k) M[m_a, m_b, r_k]) - sum_kl M[m_a, r_k, r_l] M[m_b, r_k, r_l]) / 2.
  bool curvature(vec& G) {
    const std::size_t A = static_cast<std::size_t>(c_.n_outer()), p = integrated_.size(), n = searched_.size(), pp = p * (p + 1) / 2;
    if (!has_last_) return false;
    vec star(p, 0.0), third(A * pp), pair(A * A), E(A * n, 0.0);
    std::vector<int> coefficients;
    for (std::size_t i = 0; i < p; ++i) {
      const std::size_t a = static_cast<std::size_t>(integrated_[i]);
      coefficients.push_back(integrated_[i] - c_.n_hyperparameters());
      for (std::size_t k = 0; k < p; ++k) star[k] += root_[i * p + k] * T_[a];
      std::copy_n(&D_[i * n], n, &E[a * n]);
    }
    for (std::size_t o = 0; o < n; ++o) E[static_cast<std::size_t>(searched_[o]) * n + o] = 1.0;
    if (!c_.fourth_derivatives(as_view(u_), coefficients, root_, star, third.data(), pair.data())) return false;
    vec along(n * pp, 0.0), half(A * n, 0.0);
    for (std::size_t a = 0; a < A; ++a)
      for (std::size_t o = 0; o < n; ++o) {
        for (std::size_t k = 0; k < pp; ++k) along[o * pp + k] += E[a * n + o] * third[a * pp + k];
        for (std::size_t b = 0; b < A; ++b) half[a * n + o] += (H_[a * A + b] + 0.5 * pair[a * A + b]) * E[b * n + o];
      }
    G.assign(n * n, 0.0);
    for (std::size_t o = 0; o < n; ++o)
      for (std::size_t q = 0; q <= o; ++q) {
        double s = 0.0;
        for (std::size_t a = 0; a < A; ++a) s += E[a * n + o] * half[a * n + q];
        for (std::size_t k = 0, h = 0; k < p; ++k)
          for (std::size_t l = 0; l <= k; ++l, ++h) s -= (k == l ? 0.5 : 1.0) * along[o * pp + h] * along[q * pp + h];
        G[o * n + q] = G[q * n + o] = s;
      }
    return true;
  }
  // The place with the lowest value so far, and that value.
  const vec& lowest_at() const { return kept_.u; }
  double lowest_value() const { return kept_.value; }

  const vec& at() const { return u_; }
  const vec& root() const { return root_; }
  const vec& movement() const { return D_; }
  double half_log_determinant() const { return half_log_det_; }

  double smallest_curvature(int& entry) const {
    const std::size_t p = integrated_.size();
    entry = -1;
    if (p == 0 || root_.size() != p * p) return 1.0;

    // W = root * root' (full and packed lower for Cholesky).
    vec W(p * p, 0.0), L;
    L.reserve(p * (p + 1) / 2);
    for (std::size_t i = 0; i < p; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        double s = 0.0;
        for (std::size_t k = 0; k < p; ++k) s += root_[i * p + k] * root_[j * p + k];
        W[i * p + j] = W[j * p + i] = s;
        L.push_back(s);
      }
    }
    if (!detail_weighted_points::cholesky(L.data(), static_cast<int>(p))) return 0.0;
    const vec L_inv = lower_inverse(L, p);
    vec inv_d(p, 0.0);
    for (std::size_t a = 0; a < p; ++a) {
      double h_aa = 0.0;
      for (std::size_t i = a; i < p; ++i) h_aa += L_inv[i * p + a] * L_inv[i * p + a];
      inv_d[a] = std::sqrt(h_aa);
    }

    vec P(p * p, 0.0);
    for (std::size_t i = 0; i < p; ++i)
      for (std::size_t j = 0; j < p; ++j) P[i * p + j] = inv_d[i] * W[i * p + j] * inv_d[j];

    vec v(p), w(p);
    double norm = 0.0;
    for (std::size_t k = 0; k < p; ++k) {
      v[k] = 1.0 + 0.01 * static_cast<double>(k);
      norm += v[k] * v[k];
    }
    norm = std::sqrt(norm);
    for (std::size_t k = 0; k < p; ++k) v[k] /= norm;

    double lambda = 1.0;
    for (int iter = 0; iter < 200; ++iter) {
      norm = 0.0;
      for (std::size_t i = 0; i < p; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < p; ++j) s += P[i * p + j] * v[j];
        w[i] = s;
        norm += s * s;
      }
      norm = std::sqrt(norm);
      if (!(norm > 0.0) || !std::isfinite(norm)) return 0.0;
      lambda = 0.0;
      for (std::size_t i = 0; i < p; ++i) lambda += v[i] * w[i];
      for (std::size_t i = 0; i < p; ++i) v[i] = w[i] / norm;
    }

    std::size_t best = 0;
    for (std::size_t k = 1; k < p; ++k)
      if (std::abs(v[k]) > std::abs(v[best])) best = k;
    entry = integrated_[best];
    return lambda > 0.0 ? 1.0 / lambda : 0.0;
  }

 private:
  struct start_place {
    vec u, D, R;
    double log_det_R = 0.0;
    double value = std::numeric_limits<double>::infinity();
  };

  double evaluate(const vec& theta, vec& gradient, const start_place from) {
    const std::size_t A = static_cast<std::size_t>(c_.n_outer());
    const std::size_t p = integrated_.size();
    const std::size_t n = searched_.size();
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    if (has_last_ && theta.size() == last_theta_.size() &&
        (theta.empty() || std::memcmp(theta.data(), last_theta_.data(), theta.size() * sizeof(double)) == 0)) {
      gradient = last_gradient_;
      return last_value_;
    }

    u_ = from.u;
    D_ = from.D;
    R_ = from.R;
    log_det_R_ = from.log_det_R;
    const auto fail = [&]() {
      R_ = from.R;
      log_det_R_ = from.log_det_R;
      has_last_ = false;
      gradient.assign(n, nan);
      return inf;
    };

    vec x = u_;
    for (std::size_t o = 0; o < n; ++o) x[static_cast<std::size_t>(searched_[o])] = theta[o];
    for (std::size_t i = 0; i < p; ++i) {
      double shift = 0.0;
      for (std::size_t o = 0; o < n; ++o) shift += D_[i * n + o] * (theta[o] - u_[static_cast<std::size_t>(searched_[o])]);
      x[static_cast<std::size_t>(integrated_[i])] = u_[static_cast<std::size_t>(integrated_[i])] + shift;
    }

    optimizers::optimizer_vector g_at("g", A);
    double fx = c_.value_gradient(as_view(x), g_at);
    if (!std::isfinite(fx)) {
      for (std::size_t i = 0; i < p; ++i) x[static_cast<std::size_t>(integrated_[i])] = u_[static_cast<std::size_t>(integrated_[i])];
      fx = c_.value_gradient(as_view(x), g_at);
      if (!std::isfinite(fx)) return fail();
    }
    vec v(p), step(p), J, C, K;
    bool ended = false;

    for (int iter = 0; iter < 40; ++iter) {
      double decrement = 0.0;
      for (std::size_t k = 0; k < p; ++k) {
        double s = 0.0;
        for (std::size_t i = 0; i < p; ++i) s += R_[i * p + k] * g_at(static_cast<std::size_t>(integrated_[i]));
        v[k] = s;
        decrement += s * s;
      }

      // What is left of a step moves log det H, and so V, by a multiple of its square root.
      if (decrement > 1e-12) {
        for (std::size_t i = 0; i < p; ++i) {
          double s = 0.0;
          for (std::size_t k = 0; k < p; ++k) s -= R_[i * p + k] * v[k];
          step[i] = s;
        }
        double t = 1.0;
        bool accepted = false;
        vec x_try = x;
        while (t >= 1e-3) {
          for (std::size_t i = 0; i < p; ++i) {
            const std::size_t a = static_cast<std::size_t>(integrated_[i]);
            x_try[a] = x[a] + t * step[i];
          }
          const double f_try = c_.value_gradient(as_view(x_try), g_at);
          if (std::isfinite(f_try) && f_try <= fx + 1e-9) {
            x = x_try;
            fx = f_try;
            accepted = true;
            break;
          }
          t *= 0.4;
        }
        if (!accepted) return fail();

        double new_dec = 0.0;
        for (std::size_t k = 0; k < p; ++k) {
          double s = 0.0;
          for (std::size_t i = 0; i < p; ++i) s += R_[i * p + k] * g_at(static_cast<std::size_t>(integrated_[i]));
          v[k] = s;
          new_dec += s * s;
        }
        if (new_dec <= 0.25 * decrement) continue;
        decrement = new_dec;
      }

      for (const auto& r : c_.reports())
        if (r.effective_share < keep_share_ * r.placed_share) return fail();

      if (!sweep(x, J, C)) return fail();

      K = C;
      if (!detail_weighted_points::cholesky(K.data(), static_cast<int>(p))) {
        double add = 0.1;
        bool ok = false;
        for (int tries = 0; tries < 60; ++tries) {
          K = C;
          for (std::size_t i = 0; i < p; ++i) K[i * (i + 1) / 2 + i] += add;
          if (detail_weighted_points::cholesky(K.data(), static_cast<int>(p))) {
            ok = true;
            break;
          }
          add *= 2.0;
        }
        if (!ok) return fail();
        R_ = right_solve_transpose(R_, K, p);
        for (std::size_t i = 0; i < p; ++i) log_det_R_ -= std::log(K[i * (i + 1) / 2 + i]);
        continue;
      }

      if (decrement <= 1e-11) {
        ended = true;
        break;
      }
      R_ = right_solve_transpose(R_, K, p);
      for (std::size_t i = 0; i < p; ++i) log_det_R_ -= std::log(K[i * (i + 1) / 2 + i]);
    }

    if (!ended) return fail();

    // Step 5: compute V, gradient, D and root at the converged b_hat.
    const vec K_inv = lower_inverse(K, p);
    vec C_inv(p * p, 0.0);
    for (std::size_t a = 0; a < p; ++a) {
      for (std::size_t b = 0; b <= a; ++b) {
        double s = 0.0;
        for (std::size_t i = a; i < p; ++i) s += K_inv[i * p + a] * K_inv[i * p + b];
        C_inv[a * p + b] = C_inv[b * p + a] = s;
      }
    }

    root_ = right_solve_transpose(R_, K, p);
    vec T(A, 0.0);
    std::vector<int> coefficients;
    for (const int a : integrated_) coefficients.push_back(a - c_.n_hyperparameters());
    if (!c_.third_derivatives(as_view(x), coefficients, root_, T.data())) return fail();
    T_ = T;

    vec U(p * n, 0.0);
    for (std::size_t j = 0; j < p; ++j) {
      for (std::size_t o = 0; o < n; ++o) {
        const std::size_t ao = static_cast<std::size_t>(searched_[o]);
        double s = 0.0;
        for (std::size_t k = 0; k < p; ++k) s += C_inv[j * p + k] * J[k * A + ao];
        U[j * n + o] = s;
      }
    }

    vec D(p * n, 0.0);
    for (std::size_t i = 0; i < p; ++i) {
      for (std::size_t o = 0; o < n; ++o) {
        double s = 0.0;
        for (std::size_t j = 0; j < p; ++j) s -= R_[i * p + j] * U[j * n + o];
        D[i * n + o] = s;
      }
    }

    double log_det_K = 0.0;
    for (std::size_t i = 0; i < p; ++i) log_det_K += std::log(K[i * (i + 1) / 2 + i]);
    half_log_det_ = log_det_K - log_det_R_;
    const double V = fx + half_log_det_ - 0.5 * static_cast<double>(p) * std::log(2.0 * Kokkos::numbers::pi);
    if (!std::isfinite(V)) return fail();

    gradient.assign(n, 0.0);
    for (std::size_t o = 0; o < n; ++o) {
      const std::size_t ao = static_cast<std::size_t>(searched_[o]);
      double dt = T[ao];
      for (std::size_t i = 0; i < p; ++i) dt += D[i * n + o] * T[static_cast<std::size_t>(integrated_[i])];
      gradient[o] = g_at(ao) + 0.5 * dt;
      if (!std::isfinite(gradient[o])) return fail();
    }

    u_ = x;
    D_ = std::move(D);
    R_ = root_;
    log_det_R_ -= log_det_K;
    has_last_ = true;
    last_theta_ = theta;
    last_value_ = V;
    last_gradient_ = gradient;
    if (V < kept_.value) kept_ = {u_, D_, R_, log_det_R_, V};
    return V;
  }

  // The second derivatives along the columns of R: J in every entry, C among the columns, packed.
  bool sweep(const vec& x, vec& J, vec& C) {
    const std::size_t A = static_cast<std::size_t>(c_.n_outer());
    const std::size_t p = integrated_.size();
    H_.resize(A * A);
    const vec& H = H_;
    if (!c_.second_derivatives(as_view(x), H_.data())) return false;
    J.assign(p * A, 0.0);
    for (std::size_t k = 0; k < p; ++k)
      for (std::size_t i = 0; i < p; ++i)
        for (std::size_t a = 0; a < A; ++a) J[k * A + a] += R_[i * p + k] * H[static_cast<std::size_t>(integrated_[i]) * A + a];

    vec raw(p * p, 0.0);
    for (std::size_t j = 0; j < p; ++j) {
      for (std::size_t k = 0; k < p; ++k) {
        double s = 0.0;
        for (std::size_t i = 0; i < p; ++i) s += R_[i * p + j] * J[k * A + static_cast<std::size_t>(integrated_[i])];
        raw[j * p + k] = s;
      }
    }
    C.clear();
    C.reserve(p * (p + 1) / 2);
    for (std::size_t j = 0; j < p; ++j) {
      for (std::size_t k = 0; k <= j; ++k) {
        const double v = 0.5 * (raw[j * p + k] + raw[k * p + j]);
        if (!std::isfinite(v)) return false;
        C.push_back(v);
      }
    }
    return true;
  }

  break_point_subjects<List>& c_;
  std::vector<int> integrated_, searched_;
  double keep_share_ = 0.25;
  start_place kept_, first_;
  vec u_, R_, root_, D_;
  vec H_, T_;  // of the last evaluation: second derivatives in every entry, derivatives of tr(R' H R)
  double log_det_R_ = 0.0;
  double half_log_det_ = 0.0;
  bool has_last_ = false;
  vec last_theta_, last_gradient_;
  double last_value_ = std::numeric_limits<double>::infinity();
};

struct importance_check {
  double error = std::numeric_limits<double>::quiet_NaN();
  double standard_error = std::numeric_limits<double>::quiet_NaN();
  double effective_share = 0.0;
  int draws = 0;
  vec weight;  // of each draw, with mean 1
};

template <class List>
importance_check check_laplace(break_point_subjects<List>& c, const std::vector<int>& integrated, const vec& u,
                               const vec& root, double keep_share, std::uint64_t seed, bool more = true) {
  importance_check out;
  const std::size_t p = integrated.size();
  if (p == 0 || root.size() != p * p) return out;

  const double M_u = c.value(as_view(u));
  if (!std::isfinite(M_u)) return out;

  const double log_q_const = std::lgamma(0.5 * (5.0 + static_cast<double>(p))) - std::lgamma(2.5) -
                             0.5 * static_cast<double>(p) * std::log(5.0 * Kokkos::numbers::pi);
  const double half_p_log_2pi = 0.5 * static_cast<double>(p) * std::log(2.0 * Kokkos::numbers::pi);
  const double inf = std::numeric_limits<double>::infinity();

  std::mt19937_64 gen(seed);
  const auto uniform = [&]() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53; };
  const auto normal = [&]() { return math::Phi_inv(uniform()); };

  vec log_w, z(p), t(p);

  const auto run_batch = [&](int count) {
    std::vector<std::pair<std::size_t, vec>> aside;
    vec aside_log_q;
    const std::size_t start = log_w.size();
    log_w.resize(start + static_cast<std::size_t>(count), -inf);
    for (int s = 0; s < count; ++s) {
      for (std::size_t i = 0; i < p; ++i) z[i] = normal();
      double chi = 0.0;
      for (int k = 0; k < 5; ++k) {
        const double g = normal();
        chi += g * g;
      }
      const double scale = std::sqrt(5.0 / chi);
      double tt = 0.0;
      for (std::size_t i = 0; i < p; ++i) {
        t[i] = z[i] * scale;
        tt += t[i] * t[i];
      }
      const double log_q = log_q_const - 0.5 * (5.0 + static_cast<double>(p)) * std::log1p(tt / 5.0);

      vec x = u;
      for (std::size_t i = 0; i < p; ++i) {
        double shift = 0.0;
        for (std::size_t j = 0; j < p; ++j) shift += root[i * p + j] * t[j];
        x[static_cast<std::size_t>(integrated[i])] += shift;
      }
      const double M_s = c.value(as_view(x));
      bool low = false;
      for (const auto& r : c.reports()) {
        if (r.effective_share < keep_share * r.placed_share) {
          low = true;
          break;
        }
      }
      const std::size_t idx = start + static_cast<std::size_t>(s);
      if (low) {
        aside.emplace_back(idx, std::move(x));
        aside_log_q.push_back(log_q);
      } else if (std::isfinite(M_s)) {
        log_w[idx] = (M_u - M_s) - log_q;
      }
    }
    if (!aside.empty()) {
      for (std::size_t k = 0; k < aside.size(); ++k) {
        const auto xv = as_view(aside[k].second);
        c.place_points(xv, true, seed);
        const double M_s = c.value(xv);
        if (std::isfinite(M_s)) log_w[aside[k].first] = (M_u - M_s) - aside_log_q[k];
      }
      c.place_points(as_view(u), true, seed);
    }
  };

  const auto summarize = [&]() {
    const std::size_t N = log_w.size();
    out.draws = static_cast<int>(N);
    double top = -inf;
    for (const double lw : log_w) top = std::max(top, lw);
    if (!std::isfinite(top)) {
      out.error = std::numeric_limits<double>::quiet_NaN();
      out.standard_error = std::numeric_limits<double>::quiet_NaN();
      out.effective_share = 0.0;
      return;
    }
    double sum_w = 0.0;
    for (const double lw : log_w) sum_w += std::exp(lw - top);
    double sum_v2 = 0.0;
    for (const double lw : log_w) {
      const double v = std::exp(lw - top) / sum_w;
      sum_v2 += v * v;
    }
    const double n_d = static_cast<double>(N);
    out.weight.resize(N);
    for (std::size_t s = 0; s < N; ++s) out.weight[s] = std::exp(log_w[s] - top) * n_d / sum_w;
    out.error = top + std::log(sum_w / n_d) - half_p_log_2pi;
    out.standard_error = std::sqrt(std::max(0.0, sum_v2 - 1.0 / n_d));
    out.effective_share = sum_v2 > 0.0 ? 1.0 / (n_d * sum_v2) : 0.0;
  };

  run_batch(400);
  summarize();
  if (more && std::isfinite(out.error) && std::isfinite(out.standard_error) &&
      (std::abs(std::abs(out.error) - 0.1) < 2.0 * out.standard_error ||
       std::abs(std::abs(out.error) - 0.5) < 2.0 * out.standard_error)) {
    run_batch(400);
    summarize();
  }
  c.place_points(as_view(u), true, seed);
  return out;
}

}  // namespace laplace::engine::detail_break_point_restricted
