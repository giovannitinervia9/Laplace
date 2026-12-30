#pragma once

// The terms of the outer pass V1 (recursion_vector_outer.hpp) of a gas_pq or gas_joint recursion some of whose
// coefficients are values of the model (recursion_view::term_value). Such a coefficient w is a function of the
// predictors, as a score is, and not a leaf. The step is a sum of products w s, where the source s of a term is a state z_j or a score
// u_j, and with <A, B> = sum_ab A_ab B_ab and T[...] a tensor contracted with what is in the brackets
//   D3[B, .]    = s w3[B, .] + <w2, B> s1 + 2 w2 B s1 + <s2, B> w1 + 2 s2 B w1 + w s3[B, .]
//   D3[x, y, .] = s w3[x, y, .] + w2[x, y] s1 + (s1.y) w2 x + (s1.x) w2 y + s2[x, y] w1 + (w1.y) s2 x + (w1.x) s2 y
//                 + w s3[x, y, .]
//   D4[B, x, y] = s w4[B, x, y] + w3[B, x] (s1.y) + w3[B, y] (s1.x) + 2 w3[B s1, x, y] + <w2, B> s2[x, y]
//                 + w2[x, y] <s2, B> + 2 (w2 x)' B (s2 y) + 2 (w2 y)' B (s2 x) + (w1.y) s3[B, x] + (w1.x) s3[B, y]
//                 + 2 s3[B w1, x, y] + w s4[B, x, y]
// where the number after w or s is the order of its derivative. The joint helpers (joint_leaf_d3_*,
// joint_leaf_d4_trace) give the last term of each, since their score coefficients sum the values of w; this header adds
// the others. A derivative of w or of a score is one in the predictors: with J the E x NQ matrix that has a 1 where a
// leaf reads a predictor (joint_leaf_predictor()), the contractions are formed over the predictors from J B J', J x and
// J y, and go to the leaves through J'. The derivative of a state z_j is 1 in its own leaf E + j.

#include <laplace/engine/detail/recursion_outer.hpp>
#include <laplace/engine/detail/recursion_vector_passes.hpp>

namespace laplace::engine::detail_recursion {

// Term e of the step, a coefficient read from a value times its source: s its value, leaf the leaf of a state source (-1
// for a score), s1, s2, s3 a score's derivatives in the predictors (not read for a state)
template <int E>
struct value_term {
  double s = 0.0;
  int state = 0;  // the component of the step
  int leaf = -1;
  const double *s1 = nullptr, *s2 = nullptr, *s3 = nullptr;
};

template <int E>
LAPLACE_HD value_term<E> value_term_at(const joint_step_layout& g, int e, const double* w, const double* du,
                                       const double* hu, const double* u3) {
  constexpr int NP = E * (E + 1) / 2, ET = E * (E + 1) * (E + 2) / 6;
  value_term<E> t;
  const int in = gas_joint_step_type::source_input(g, e);
  t.s = w[in];
  t.state = gas_joint_step_type::component(g, e);
  if (in < g.n_states) {
    t.leaf = E + in;
  } else {
    const int j = in - g.n_states;
    t.s1 = du + j * E, t.s2 = hu + j * NP, t.s3 = u3 + j * ET;
  }
  return t;
}

// J x: a leaf vector over the predictors
template <int E>
LAPLACE_HD void leaves_to_predictors(const recursion_view& rv, int NQ, const double* x, double* out) {
  for (int c = 0; c < E; ++c) out[c] = 0.0;
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca >= 0) out[ca] += x[a];
  }
}

// J B J' (E x E)
template <int E>
LAPLACE_HD void leaf_matrix_to_predictors(const recursion_view& rv, int NQ, const double* B, double* out) {
  for (int c = 0; c < E * E; ++c) out[c] = 0.0;
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca < 0) continue;
    for (int b = 0; b < NQ; ++b) {
      const int cb = joint_leaf_predictor(b, E, rv);
      if (cb >= 0) out[ca * E + cb] += B[a * NQ + b];
    }
  }
}

// out (NQ) += J' y
template <int E>
LAPLACE_HD void add_predictors_to_leaves(const recursion_view& rv, int NQ, const double* y, double* out) {
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca >= 0) out[a] += y[ca];
  }
}

template <int E>
LAPLACE_HD double predictor_dot(const double* a, const double* b) {
  double s = 0.0;
  for (int c = 0; c < E; ++c) s += a[c] * b[c];
  return s;
}
// H x, H packed symmetric over the predictors
template <int E>
LAPLACE_HD void predictor_apply2(const double* H, const double* x, double* out) {
  for (int a = 0; a < E; ++a) {
    double s = 0.0;
    for (int b = 0; b < E; ++b) s += H[sorted_pair(a, b, E)] * x[b];
    out[a] = s;
  }
}
// <H, B>, B a full symmetric matrix
template <int E>
LAPLACE_HD double predictor_trace2(const double* H, const double* B) {
  double s = 0.0;
  for (int a = 0; a < E; ++a)
    for (int b = 0; b < E; ++b) s += H[sorted_pair(a, b, E)] * B[a * E + b];
  return s;
}
// T[B, .], T packed symmetric of order 3
template <int E>
LAPLACE_HD void predictor_trace3(const double* T, const double* B, double* out) {
  for (int c = 0; c < E; ++c) {
    double s = 0.0;
    for (int a = 0; a < E; ++a)
      for (int b = 0; b < E; ++b) s += T[detail_outer::sorted_triple<E>(a, b, c)] * B[a * E + b];
    out[c] = s;
  }
}
// T[x, y, .]
template <int E>
LAPLACE_HD void predictor_apply3(const double* T, const double* x, const double* y, double* out) {
  for (int c = 0; c < E; ++c) {
    double s = 0.0;
    for (int a = 0; a < E; ++a)
      for (int b = 0; b < E; ++b) s += T[detail_outer::sorted_triple<E>(a, b, c)] * x[a] * y[b];
    out[c] = s;
  }
}

// out (NQ) += sum over the value terms of weight[state] (D3[B, .] - w s3[B, .]); weight has one number per state
template <int E, class Val>
LAPLACE_HD void value_terms_d3_trace(const recursion_view& rv, const joint_step_layout& g, int NQ, const double* w,
                                     const Val* val, const double* du, const double* hu, const double* u3,
                                     const double* weight, const double* B, double* out) {
  double Bp[E * E];
  leaf_matrix_to_predictors<E>(rv, NQ, B, Bp);
  double y[E];
  for (int c = 0; c < E; ++c) y[c] = 0.0;
  for (int e = 0; e < g.n_terms; ++e) {
    if (rv.term_value[e] < 0) continue;
    const value_term<E> t = value_term_at<E>(g, e, w, du, hu, u3);
    const double k = weight[t.state];
    if (k == 0.0) continue;
    const Val& v = val[rv.term_value[e]];
    double w3B[E], w2h[E], h[E];
    predictor_trace3<E>(v.d3, Bp, w3B);
    const double w2B = predictor_trace2<E>(v.d2, Bp);
    if (t.leaf >= 0) {  // h = J B s1
      double row[joint_caps<E>::NQC];
      for (int a = 0; a < NQ; ++a) row[a] = B[a * NQ + t.leaf];
      leaves_to_predictors<E>(rv, NQ, row, h);
      out[t.leaf] += k * w2B;
    } else {
      double Bw[E], s2Bw[E];
      for (int a = 0; a < E; ++a) {
        h[a] = predictor_dot<E>(Bp + a * E, t.s1);
        Bw[a] = predictor_dot<E>(Bp + a * E, v.d1);
      }
      predictor_apply2<E>(t.s2, Bw, s2Bw);
      const double s2B = predictor_trace2<E>(t.s2, Bp);
      for (int c = 0; c < E; ++c) y[c] += k * (w2B * t.s1[c] + s2B * v.d1[c] + 2.0 * s2Bw[c]);
    }
    predictor_apply2<E>(v.d2, h, w2h);
    for (int c = 0; c < E; ++c) y[c] += k * (t.s * w3B[c] + 2.0 * w2h[c]);
  }
  add_predictors_to_leaves<E>(rv, NQ, y, out);
}

// out (NQ) += sum over the value terms of component `state` of D3[x, y, .] - w s3[x, y, .]
template <int E, class Val>
LAPLACE_HD void value_terms_d3_pair(const recursion_view& rv, const joint_step_layout& g, int NQ, const double* w,
                                    const Val* val, const double* du, const double* hu, const double* u3, int state,
                                    const double* x, const double* y, double* out) {
  double xp[E], yp[E], sum[E];
  leaves_to_predictors<E>(rv, NQ, x, xp);
  leaves_to_predictors<E>(rv, NQ, y, yp);
  for (int c = 0; c < E; ++c) sum[c] = 0.0;
  for (int e = 0; e < g.n_terms; ++e) {
    if (rv.term_value[e] < 0) continue;
    const value_term<E> t = value_term_at<E>(g, e, w, du, hu, u3);
    if (t.state != state) continue;
    const Val& v = val[rv.term_value[e]];
    double w3xy[E], w2x[E], w2y[E];
    predictor_apply3<E>(v.d3, xp, yp, w3xy);
    predictor_apply2<E>(v.d2, xp, w2x);
    predictor_apply2<E>(v.d2, yp, w2y);
    const double w2xy = predictor_dot<E>(w2x, yp);
    double s1x, s1y;
    if (t.leaf >= 0) {
      s1x = x[t.leaf], s1y = y[t.leaf];
      out[t.leaf] += w2xy;
    } else {
      s1x = predictor_dot<E>(t.s1, xp), s1y = predictor_dot<E>(t.s1, yp);
      double s2x[E], s2y[E];
      predictor_apply2<E>(t.s2, xp, s2x);
      predictor_apply2<E>(t.s2, yp, s2y);
      const double s2xy = predictor_dot<E>(s2x, yp);
      const double w1x = predictor_dot<E>(v.d1, xp), w1y = predictor_dot<E>(v.d1, yp);
      for (int c = 0; c < E; ++c) sum[c] += w2xy * t.s1[c] + s2xy * v.d1[c] + w1y * s2x[c] + w1x * s2y[c];
    }
    for (int c = 0; c < E; ++c) sum[c] += t.s * w3xy[c] + s1y * w2x[c] + s1x * w2y[c];
  }
  add_predictors_to_leaves<E>(rv, NQ, sum, out);
}

// out (packed over the leaf pairs a <= b) += sum over the value terms of weight[state] (D3[x, ., .] - w s3[x, ., .])
template <int E, class Val>
LAPLACE_HD void value_terms_d3_matrix(const recursion_view& rv, const joint_step_layout& g, int NQ, const double* w,
                                      const Val* val, const double* du, const double* hu, const double* u3,
                                      const double* weight, const double* x, double* out) {
  double xp[E];
  leaves_to_predictors<E>(rv, NQ, x, xp);
  double full[E * E];  // on the predictors, symmetric
  for (int c = 0; c < E * E; ++c) full[c] = 0.0;
  for (int e = 0; e < g.n_terms; ++e) {
    if (rv.term_value[e] < 0) continue;
    const value_term<E> t = value_term_at<E>(g, e, w, du, hu, u3);
    const double k = weight[t.state];
    if (k == 0.0) continue;
    const Val& v = val[rv.term_value[e]];
    double w2x[E], s2x[E];
    predictor_apply2<E>(v.d2, xp, w2x);
    double s1x, w1x = 0.0;
    if (t.leaf >= 0) {
      s1x = x[t.leaf];
      for (int a = 0; a < NQ; ++a) {  // (w2 x) s1' + s1 (w2 x)'
        const int ca = joint_leaf_predictor(a, E, rv);
        if (ca >= 0) out[sorted_pair(a, t.leaf, NQ)] += (a == t.leaf ? 2.0 : 1.0) * k * w2x[ca];
      }
    } else {
      s1x = predictor_dot<E>(t.s1, xp);
      w1x = predictor_dot<E>(v.d1, xp);
      predictor_apply2<E>(t.s2, xp, s2x);
    }
    for (int a = 0; a < E; ++a)
      for (int b = 0; b < E; ++b) {
        const int ab = sorted_pair(a, b, E);
        double m = s1x * v.d2[ab];
        for (int c = 0; c < E; ++c) m += t.s * v.d3[detail_outer::sorted_triple<E>(a, b, c)] * xp[c];
        if (t.leaf < 0) m += w2x[a] * t.s1[b] + t.s1[a] * w2x[b] + v.d1[a] * s2x[b] + s2x[a] * v.d1[b] + w1x * t.s2[ab];
        full[a * E + b] += k * m;
      }
  }
  for (int a = 0; a < NQ; ++a) {
    const int ca = joint_leaf_predictor(a, E, rv);
    if (ca < 0) continue;
    for (int b = a; b < NQ; ++b) {
      const int cb = joint_leaf_predictor(b, E, rv);
      if (cb >= 0) out[packed_pair(a, b, NQ)] += full[ca * E + cb];
    }
  }
}

// sum over the value terms of weight[state] (D4[B, x, y] - w s4[B, x, y])
template <int E, class Val>
LAPLACE_HD double value_terms_d4_trace(const recursion_view& rv, const joint_step_layout& g, int NQ, const double* w,
                                       const Val* val, const double* du, const double* hu, const double* u3,
                                       const double* weight, const double* x, const double* y, const double* B) {
  double Bp[E * E], xp[E], yp[E];
  leaf_matrix_to_predictors<E>(rv, NQ, B, Bp);
  leaves_to_predictors<E>(rv, NQ, x, xp);
  leaves_to_predictors<E>(rv, NQ, y, yp);
  double total = 0.0;
  for (int e = 0; e < g.n_terms; ++e) {
    if (rv.term_value[e] < 0) continue;
    const value_term<E> t = value_term_at<E>(g, e, w, du, hu, u3);
    const double k = weight[t.state];
    if (k == 0.0) continue;
    const Val& v = val[rv.term_value[e]];
    double w3B[E], w3xy[E], h[E];
    predictor_trace3<E>(v.d3, Bp, w3B);
    predictor_apply3<E>(v.d3, xp, yp, w3xy);
    double w4 = 0.0;
    for (int a = 0; a < E; ++a)
      for (int b = 0; b < E; ++b)
        for (int c = 0; c < E; ++c)
          for (int d = 0; d < E; ++d) w4 += v.d4[sorted_quad<E>(a, b, c, d)] * Bp[a * E + b] * xp[c] * yp[d];
    double s1x, s1y, more = 0.0;
    if (t.leaf >= 0) {
      s1x = x[t.leaf], s1y = y[t.leaf];
      double row[joint_caps<E>::NQC];
      for (int a = 0; a < NQ; ++a) row[a] = B[a * NQ + t.leaf];
      leaves_to_predictors<E>(rv, NQ, row, h);
    } else {
      s1x = predictor_dot<E>(t.s1, xp), s1y = predictor_dot<E>(t.s1, yp);
      double w2x[E], w2y[E], s2x[E], s2y[E], Bs2x[E], Bs2y[E], Bw[E], s3B[E], s3xy[E];
      predictor_apply2<E>(v.d2, xp, w2x);
      predictor_apply2<E>(v.d2, yp, w2y);
      predictor_apply2<E>(t.s2, xp, s2x);
      predictor_apply2<E>(t.s2, yp, s2y);
      for (int a = 0; a < E; ++a) {
        h[a] = predictor_dot<E>(Bp + a * E, t.s1);
        Bw[a] = predictor_dot<E>(Bp + a * E, v.d1);
        Bs2x[a] = predictor_dot<E>(Bp + a * E, s2x);
        Bs2y[a] = predictor_dot<E>(Bp + a * E, s2y);
      }
      predictor_trace3<E>(t.s3, Bp, s3B);
      predictor_apply3<E>(t.s3, xp, yp, s3xy);
      more = predictor_trace2<E>(v.d2, Bp) * predictor_dot<E>(s2x, yp) +
             predictor_dot<E>(w2x, yp) * predictor_trace2<E>(t.s2, Bp) +
             2.0 * (predictor_dot<E>(w2x, Bs2y) + predictor_dot<E>(w2y, Bs2x)) +
             predictor_dot<E>(v.d1, yp) * predictor_dot<E>(s3B, xp) +
             predictor_dot<E>(v.d1, xp) * predictor_dot<E>(s3B, yp) + 2.0 * predictor_dot<E>(s3xy, Bw);
    }
    total += k * (t.s * w4 + predictor_dot<E>(w3B, xp) * s1y + predictor_dot<E>(w3B, yp) * s1x +
                  2.0 * predictor_dot<E>(w3xy, h) + more);
  }
  return total;
}

}  // namespace laplace::engine::detail_recursion
