#pragma once

// Packed tuple indexing and run-time multivariate chain rule for the engine's node layer.

#include <laplace/engine/detail/runtime_layer_sizes.hpp>
#include <laplace/engine/predictor_tensor.hpp>

namespace laplace::engine {
namespace detail_runtime {

// Position of the sorted k-tuple t[0..k-1] (k = 1 to 5) in block dk over n variables, matching
// packed_pair, packed_triple, packed_quad, and packed_quint in lexicographic order.
LAPLACE_HD int rt_packed_position(const int* t, int k, int n) {
  switch (k) {
    case 1: return t[0];
    case 2: return packed_pair(t[0], t[1], n);
    case 3: {
      const int a = t[0], b = t[1], c = t[2];
      const int m = n - a;
      return (n + 2) * (n + 1) * n / 6 - (m + 2) * (m + 1) * m / 6 + packed_pair(b - a, c - a, m);
    }
    case 4: {
      const int a = t[0], b = t[1], c = t[2], d = t[3];
      const int m = n - a, b0 = b - a, c0 = c - a, d0 = d - a;
      const int m3 = m - b0;
      const int t3 = (m + 2) * (m + 1) * m / 6 - (m3 + 2) * (m3 + 1) * m3 / 6 + packed_pair(c0 - b0, d0 - b0, m3);
      return (n + 3) * (n + 2) * (n + 1) * n / 24 - (m + 3) * (m + 2) * (m + 1) * m / 24 + t3;
    }
    default: {
      const int a = t[0], b = t[1], c = t[2], d = t[3], e = t[4];
      const int m = n - a, b0 = b - a, c0 = c - a, d0 = d - a, e0 = e - a;
      const int m4 = m - b0, c1 = c0 - b0, d1 = d0 - b0, e1 = e0 - b0;
      const int m3 = m4 - c1;
      const int t3 = (m4 + 2) * (m4 + 1) * m4 / 6 - (m3 + 2) * (m3 + 1) * m3 / 6 + packed_pair(d1 - c1, e1 - c1, m3);
      const int t4 = (m + 3) * (m + 2) * (m + 1) * m / 24 - (m4 + 3) * (m4 + 2) * (m4 + 1) * m4 / 24 + t3;
      return (n + 4) * (n + 3) * (n + 2) * (n + 1) * n / 120 - (m + 4) * (m + 3) * (m + 2) * (m + 1) * m / 120 + t4;
    }
  }
}

// Position of an arbitrary k-tuple t[0..k-1] (k = 1 to 5) in block dk over n variables.
LAPLACE_HD int rt_any_position(const int* t, int k, int n) {
  int s[5];
  for (int j = 0; j < k; ++j) {
    const int v = t[j];
    int i = j;
    for (; i > 0 && s[i - 1] > v; --i) s[i] = s[i - 1];
    s[i] = v;
  }
  return rt_packed_position(s, k, n);
}

// Evaluates the order-k derivative block ok of a node with Mn inputs by enumerating all set
// partitions of {0..k-1} (restricted growth strings) and contracting only nonzero input entries;
// f[m - 1][p] returns the node's derivative of order m at packed position p.
template <class F>
LAPLACE_HD void rt_chain_rule_order_from(int k, int E, int Mn, const double* const* in, F f, double* ok,
                                         double* work) {
  double* const gv = work;
  int* const gi = reinterpret_cast<int*>(work + 5 * Mn);
  int ix[5] = {0, 0, 0, 0, 0};
  for (int pos = 0;; ++pos) {
    double s = 0.0;
    int rg[5] = {0, 0, 0, 0, 0};
    while (true) {
      int nb = 0;
      for (int i = 0; i < k; ++i) nb = rg[i] + 1 > nb ? rg[i] + 1 : nb;
      int cnt[5];
      bool any = true;
      for (int j = 0; j < nb && any; ++j) {
        int dirs[5], m = 0;
        for (int i = 0; i < k; ++i)
          if (rg[i] == j) dirs[m++] = ix[i];
        const int off = rt_block_offset(E, m) + rt_packed_position(dirs, m, E);
        int c = 0;
        for (int p = 0; p < Mn; ++p) {
          const double v = in[p][off];
          if (v != 0.0) {
            gv[j * Mn + c] = v;
            gi[j * Mn + c] = p;
            ++c;
          }
        }
        cnt[j] = c;
        any = c > 0;
      }
      if (any) {
        int idx[5] = {0, 0, 0, 0, 0};
        int pp[5];
        while (true) {
          double prod = 1.0;
          for (int j = 0; j < nb; ++j) {
            const int off_j = j * Mn + idx[j];
            prod *= gv[off_j];
            pp[j] = gi[off_j];
          }
          if (prod != 0.0) s += f[nb - 1][rt_any_position(pp, nb, Mn)] * prod;
          int j = 0;
          while (j < nb && ++idx[j] == cnt[j]) idx[j++] = 0;
          if (j == nb) break;
        }
      }
      // Advance to the next restricted growth string.
      int i = k - 1;
      for (; i > 0; --i) {
        int mx = 0;
        for (int h = 0; h < i; ++h) mx = rg[h] > mx ? rg[h] : mx;
        if (rg[i] <= mx) {
          ++rg[i];
          for (int h = i + 1; h < k; ++h) rg[h] = 0;
          break;
        }
      }
      if (i == 0) break;
    }
    ok[pos] = s;
    int u = k - 1;
    while (u >= 0 && ix[u] == E - 1) --u;
    if (u < 0) break;
    ++ix[u];
    for (int l = u + 1; l < k; ++l) ix[l] = ix[u];
  }
}

// Evaluates the order-k derivative block ok of a node with Mn inputs from plain derivative arrays f.
LAPLACE_HD void rt_chain_rule_order(int k, int E, int Mn, const double* const* in, const double* const* f,
                                    double* ok, double* work) {
  rt_chain_rule_order_from(k, E, Mn, in, f, ok, work);
}

}  // namespace detail_runtime
}  // namespace laplace::engine
