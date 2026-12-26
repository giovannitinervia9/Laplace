// Core evaluation and directional derivatives of the ordinal law
// (laplace::distrib::detail_ordinal): tail maps, log-probabilities, domain
// checks, per-unit prepared tables, and directional derivatives D^n l[dirs]
// for n = 1..5 across the cumulative, adjacent, and sequential comparisons.
#pragma once

#include <laplace/bijector/scalar.hpp>
#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/detail/ordinal_cell.hpp>
#include <laplace/distrib/ordinal_comparison.hpp>
#include <laplace/math/elementary.hpp>

#include <Kokkos_Core.hpp>

namespace laplace::distrib {

namespace detail_ordinal {

LAPLACE_HD_FORCEINLINE bool is_ordinal_link(bijector::scalar_bijector_map link) {
  using bmap = bijector::scalar_bijector_map;
  return link == bmap::logit || link == bmap::probit || link == bmap::cauchit || link == bmap::cloglog ||
         link == bmap::loglog;
}

// Derivatives 0..K of log F(u) and log(1 - F(u)) for the five ordinal links.
template <int K>
LAPLACE_HD void tails(bijector::scalar_bijector_map link, double u, double* L, double* U) {
  using bmap = bijector::scalar_bijector_map;
  switch (link) {
    case bmap::logit:
      bijector::detail_scalar::logit_log_tails<K>(u, L, U);
      return;
    case bmap::probit:
      bijector::detail_scalar::probit_log_tails<K>(u, L, U);
      return;
    case bmap::cauchit:
      bijector::detail_scalar::cauchit_log_tails<K>(u, L, U);
      return;
    case bmap::cloglog:
      bijector::detail_scalar::cloglog_log_tails<K>(u, L, U);
      return;
    case bmap::loglog:
      bijector::detail_scalar::loglog_log_tails<K>(u, L, U);
      return;
    default: {
      const double qnan = math::detail::quiet_nan();
      for (int m = 0; m <= K; ++m) L[m] = U[m] = qnan;
      return;
    }
  }
}

// Derivatives 0..K of psi(u) = logit(F(u)) = log F(u) - log(1 - F(u)).
template <int K>
LAPLACE_HD void psi(bijector::scalar_bijector_map link, double u, double* P) {
  using bmap = bijector::scalar_bijector_map;
  switch (link) {
    case bmap::logit:
      P[0] = u;
      if constexpr (K >= 1) P[1] = 1.0;
      for (int m = 2; m <= K; ++m) P[m] = 0.0;
      return;
    case bmap::probit:
      bijector::detail_scalar::probit_psi<K>(u, P);
      return;
    case bmap::cauchit:
      bijector::detail_scalar::cauchit_psi<K>(u, P);
      return;
    case bmap::cloglog:
      bijector::detail_scalar::cloglog_psi<K>(u, P);
      return;
    case bmap::loglog:
      bijector::detail_scalar::loglog_psi<K>(u, P);
      return;
    default: {
      const double qnan = math::detail::quiet_nan();
      for (int m = 0; m <= K; ++m) P[m] = qnan;
      return;
    }
  }
}

// Derivatives 0..K of log G(u) and log H(u), swapping F and S when reverse is true.
template <int K>
LAPLACE_HD void terms(bijector::scalar_bijector_map link, bool reverse, double u, double* G, double* H) {
  if (reverse) {
    tails<K>(link, u, H, G);
  } else {
    tails<K>(link, u, G, H);
  }
}

struct ordinal_core {
  int categories = 2;
  ordinal_comparison comparison = ordinal_comparison::cumulative;
  bijector::scalar_bijector_map link = bijector::scalar_bijector_map::logit;
  bool reverse = false;

  // Every predictor is finite and, for `cumulative`, every gap is positive; the categories observed do not matter.
  LAPLACE_HD bool in_domain(const double* x) const {
    if (!is_ordinal_link(link)) return false;
    const int P = categories - 1;
    for (int k = 0; k < P; ++k) {
      if (!Kokkos::isfinite(x[k])) return false;
    }
    if (comparison == ordinal_comparison::cumulative) {
      for (int k = 1; k < P; ++k) {
        const double gap = reverse ? (x[k - 1] - x[k]) : (x[k] - x[k - 1]);
        if (!(gap > 0.0)) return false;
      }
    }
    return true;
  }

  LAPLACE_HD double log_probability(const double* x, int j) const {
    const int K = categories;
    const int P = K - 1;
    if (!in_domain(x) || j < 0 || j >= K) return -distrib_infinity;
    double res = -distrib_infinity;
    if (comparison == ordinal_comparison::sequential) {
      double s = 0.0;
      for (int i = 0; i < j; ++i) {
        double g = 0.0, h = 0.0;
        terms<0>(link, reverse, x[i], &g, &h);
        s += h;
      }
      if (j < P) {
        double g = 0.0, h = 0.0;
        terms<0>(link, reverse, x[j], &g, &h);
        s += g;
      }
      res = s;
    } else if (comparison == ordinal_comparison::cumulative) {
      if (j == 0) {
        double g = 0.0, h = 0.0;
        terms<0>(link, reverse, x[0], &g, &h);
        res = g;
      } else if (j == P) {
        double g = 0.0, h = 0.0;
        terms<0>(link, reverse, x[P - 1], &g, &h);
        res = h;
      } else {
        const int hi = reverse ? (j - 1) : j;
        const int lo = reverse ? j : (j - 1);
        double v = 0.0;
        cell_partials<0>(link, x[hi], x[hi] - x[lo], &v);
        res = v;
      }
    } else {
      const double sgn = reverse ? -1.0 : 1.0;
      double c = 0.0;
      double m = 0.0;
      int argmax = P;
      double cj = 0.0;
      for (int i = P - 1; i >= 0; --i) {
        double ps = 0.0;
        psi<0>(link, x[i], &ps);
        c += sgn * ps;
        if (!Kokkos::isfinite(c)) return -distrib_infinity;
        if (c > m) {
          m = c;
          argmax = i;
        }
        if (i == j) cj = c;
      }
      double sum_other = 0.0;
      if (P != argmax) sum_other += math::exp(-m);
      c = 0.0;
      for (int i = P - 1; i >= 0; --i) {
        double ps = 0.0;
        psi<0>(link, x[i], &ps);
        c += sgn * ps;
        if (i != argmax) sum_other += math::exp(c - m);
      }
      res = (cj - m) - Kokkos::log1p(sum_other);
    }
    if (!Kokkos::isfinite(res)) return -distrib_infinity;
    return res;
  }

  LAPLACE_HD int prepared_size() const {
    const int K = categories;
    const int P = K - 1;
    const int banded = cell_doubles * K;
    const int adj = 6 * P + 65 * K;
    return banded > adj ? banded : adj;
  }

  LAPLACE_HD int terms_count() const {
    if (comparison == ordinal_comparison::cumulative) return categories;
    if (comparison == ordinal_comparison::sequential) return categories - 1;
    return 0;
  }

  LAPLACE_HD void term_coords(int t, int& hi, int& lo) const {
    if (comparison == ordinal_comparison::sequential) {
      hi = t;
      lo = -1;
      return;
    }
    const int P = categories - 1;
    if (t == 0) {
      hi = 0;
      lo = -1;
    } else if (t == P) {
      hi = P - 1;
      lo = -1;
    } else {
      hi = reverse ? (t - 1) : t;
      lo = reverse ? t : (t - 1);
    }
  }

  LAPLACE_HD bool prepare(const double* y, const double* x, int order, double* w) const {
    if (order <= 2) return prepare_n<2>(y, x, w);
    if (order <= 4) return prepare_n<4>(y, x, w);
    return prepare_n<5>(y, x, w);
  }

  LAPLACE_HD static double contract(const double* h, int n, const double* dc, const double* dw) {
    double c[6] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < n; ++i) {
      const double a = dc[i];
      const double b = dw[i];
      for (int j = i + 1; j >= 1; --j) c[j] = c[j] * a + c[j - 1] * b;
      c[0] *= a;
    }
    const double* r = h + cell_index(n, 0);
    double s = 0.0;
    for (int j = 0; j <= n; ++j) s += r[j] * c[j];
    return s;
  }

  LAPLACE_HD double derivative(const double* y, double* w, int n, const double* const* dirs) const {
    if (comparison != ordinal_comparison::adjacent) {
      const int nt = terms_count();
      double s = 0.0;
      for (int t = 0; t < nt; ++t) {
        int hi = 0, lo = -1;
        term_coords(t, hi, lo);
        double dc[5], dw[5];
        for (int i = 0; i < n; ++i) {
          dc[i] = dirs[i][hi];
          dw[i] = lo >= 0 ? (dirs[i][hi] - dirs[i][lo]) : 0.0;
        }
        s += contract(w + t * cell_doubles, n, dc, dw);
      }
      return s;
    }

    const int K = categories;
    const int P = K - 1;
    const int full = (1 << n) - 1;
    const double* q = w;
    const double* p = w + 6 * P;
    double* lam = w + 6 * P + K;
    double* rho = lam + 32 * K;
    // The S = 0 slots of lam and rho are unused by the subset loop and serve as r and rest.
    double* r = lam;
    double* rest = rho;

    for (int S = 1; S <= full; ++S) {
      const int o = (S & 1) + ((S >> 1) & 1) + ((S >> 2) & 1) + ((S >> 3) & 1) + ((S >> 4) & 1);
      r[P] = 0.0;
      for (int k = P - 1; k >= 0; --k) {
        double t = q[k * 6 + o];
        for (int i = 0; i < n; ++i) {
          if ((S >> i) & 1) t *= dirs[i][k];
        }
        r[k] = r[k + 1] + t;
      }
      for (int j = 0; j < K; ++j) rest[j] = 0.0;
      const int lb = S & -S;
      const int rem = S ^ lb;
      if (rem != 0) {
        for (int sub = (rem - 1) & rem;; sub = (sub - 1) & rem) {
          const int Q = sub | lb;
          const double* lQ = lam + Q * K;
          const double* rC = rho + (S ^ Q) * K;
          for (int j = 0; j < K; ++j) rest[j] += lQ[j] * rC[j];
          if (sub == 0) break;
        }
      }
      double kr = 0.0;
      for (int j = 0; j < K; ++j) kr += p[j] * rest[j];
      double* lS = lam + S * K;
      double* rS = rho + S * K;
      for (int j = 0; j < K; ++j) {
        double centered = 0.0;
        for (int k = 0; k < K; ++k) centered += p[k] * (r[j] - r[k]);
        lS[j] = centered - kr;
        rS[j] = rest[j] + lS[j];
      }
    }
    const double* lfull = lam + full * K;
    double total = 0.0;
    for (int j = 0; j < K; ++j) {
      if (y[j] != 0.0) total += y[j] * lfull[j];
    }
    return total;
  }

 private:
  template <int N>
  LAPLACE_HD bool prepare_n(const double* y, const double* x, double* w) const {
    if (!in_domain(x)) return false;
    const int K = categories;
    const int P = K - 1;
    if (comparison == ordinal_comparison::sequential) {
      double R = 0.0;
      for (int k = P - 1; k >= 0; --k) {
        R += y[k + 1];
        double* blk = w + k * cell_doubles;
        for (int q = 0; q < cell_doubles; ++q) blk[q] = 0.0;
        if (y[k] == 0.0 && R == 0.0) continue;
        double G[N + 1], H[N + 1];
        terms<N>(link, reverse, x[k], G, H);
        for (int m = 0; m <= N; ++m) {
          const double v = y[k] * G[m] + R * H[m];
          if (!Kokkos::isfinite(v)) return false;
          blk[cell_index(m, 0)] = v;
        }
      }
      return true;
    }

    if (comparison == ordinal_comparison::cumulative) {
      const int n_entries = (N + 1) * (N + 2) / 2;
      for (int k = 0; k < K; ++k) {
        double* blk = w + k * cell_doubles;
        for (int q = 0; q < cell_doubles; ++q) blk[q] = 0.0;
        if (y[k] == 0.0) continue;
        if (k == 0) {
          double G[N + 1], H[N + 1];
          terms<N>(link, reverse, x[0], G, H);
          for (int m = 0; m <= N; ++m) {
            const double v = y[0] * G[m];
            if (!Kokkos::isfinite(v)) return false;
            blk[cell_index(m, 0)] = v;
          }
        } else if (k == P) {
          double G[N + 1], H[N + 1];
          terms<N>(link, reverse, x[P - 1], G, H);
          for (int m = 0; m <= N; ++m) {
            const double v = y[P] * H[m];
            if (!Kokkos::isfinite(v)) return false;
            blk[cell_index(m, 0)] = v;
          }
        } else {
          const int hi = reverse ? (k - 1) : k;
          const int lo = reverse ? k : (k - 1);
          double h[cell_doubles];
          cell_partials<N>(link, x[hi], x[hi] - x[lo], h);
          for (int q = 0; q < n_entries; ++q) {
            const double v = y[k] * h[q];
            if (!Kokkos::isfinite(v)) return false;
            blk[q] = v;
          }
        }
      }
      return true;
    }

    // adjacent
    const double sgn = reverse ? -1.0 : 1.0;
    for (int k = 0; k < P; ++k) {
      double ps[N + 1];
      psi<N>(link, x[k], ps);
      double* qk = w + k * 6;
      for (int m = 0; m <= N; ++m) {
        const double v = sgn * ps[m];
        if (!Kokkos::isfinite(v)) return false;
        qk[m] = v;
      }
      for (int m = N + 1; m < 6; ++m) qk[m] = 0.0;
    }
    double* p = w + 6 * P;
    p[P] = 0.0;
    double m_max = 0.0;
    for (int k = P - 1; k >= 0; --k) {
      p[k] = p[k + 1] + w[k * 6];
      if (!Kokkos::isfinite(p[k])) return false;
      if (p[k] > m_max) m_max = p[k];
    }
    double sum_e = 0.0;
    for (int j = 0; j < K; ++j) {
      p[j] = math::exp(p[j] - m_max);
      sum_e += p[j];
    }
    if (!(sum_e > 0.0) || !Kokkos::isfinite(sum_e)) return false;
    for (int j = 0; j < K; ++j) p[j] /= sum_e;
    return true;
  }
};

}  // namespace detail_ordinal
}  // namespace laplace::distrib
