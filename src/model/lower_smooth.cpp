// The basis, the constraint and the penalty of a smooth (lower_smooth.hpp).
#include "lower_smooth.hpp"
#include "shared_rules.hpp"

#include <laplace/basis/bspline.hpp>
#include <laplace/basis/cyclic_bspline.hpp>
#include <laplace/basis/fourier.hpp>
#include <laplace/basis/legendre.hpp>
#include <laplace/basis/operator.hpp>
#include <laplace/basis/tensor.hpp>
#include <laplace/basis/transform.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace laplace::model::detail_lowering {

namespace lb = laplace::basis;

namespace {

using any_basis =
    std::variant<lb::bspline_basis_owner, lb::cyclic_bspline_basis_owner, lb::fourier_basis, lb::legendre_basis>;

// calls f with the basis itself, that of a spline being held by its owner
template <class F>
auto with_basis(const any_basis& b, F&& f) {
  return std::visit(
      [&](const auto& held) {
        if constexpr (requires { held.host(); })
          return f(held.host());
        else
          return f(held);
      },
      b);
}

lb::differential_operator operator_of(const smooth_penalty& p) {
  if (p.kind == smooth_penalty_kind::derivative) return lb::derivative_operator(p.order);
  if (p.kind == smooth_penalty_kind::oscillator) return lb::oscillator_operator(p.period, p.harmonics);
  return lb::harmonic_operator(p.period, p.harmonics);
}

// D'D, where D takes the differences of this order between K coefficients; the periodic ones go around
std::vector<double> difference_gram(int K, int order, bool periodic) {
  std::vector<double> weight{1.0};  // of a difference, up to its sign: 1, -1; 1, -2, 1; 1, -3, 3, -1
  for (int o = 0; o < order; ++o) {
    weight.push_back(0.0);
    for (std::size_t j = weight.size() - 1; j > 0; --j) weight[j] -= weight[j - 1];
  }
  std::vector<double> s(static_cast<std::size_t>(K) * K, 0.0);
  for (int r = 0; r < (periodic ? K : K - order); ++r)
    for (int a = 0; a <= order; ++a)
      for (int b = 0; b <= order; ++b)
        s[static_cast<std::size_t>((r + a) % K) + static_cast<std::size_t>((r + b) % K) * K] +=
            weight[static_cast<std::size_t>(a)] * weight[static_cast<std::size_t>(b)];
  return s;
}

lowered_margin completed(const smooth_margin& said, const std::vector<double>& x, bool surface) {
  const detail_shared::chosen_basis chosen = detail_shared::choose_basis(said, surface);
  lowered_margin m;
  m.basis = chosen.basis, m.dimension = chosen.dimension, m.degree = chosen.degree, m.penalty = chosen.penalty;
  const auto [low, high] = std::ranges::minmax_element(x);
  const value_range range = said.range.value_or(value_range{});
  m.lower = said.origin.value_or(range.from.value_or(*low));
  // validate() asks every periodic basis for its period
  m.upper = said.period ? m.lower + *said.period : range.to.value_or(*high);
  return m;
}

any_basis basis_of(const lowered_margin& m) {
  switch (m.basis) {
    case smooth_basis::cyclic:
      return lb::cyclic_bspline_basis_owner::uniform(m.lower, m.upper - m.lower, m.dimension, m.degree);
    case smooth_basis::fourier: return lb::make_fourier_basis(m.lower, m.upper - m.lower, (m.dimension - 1) / 2);
    case smooth_basis::legendre: return lb::make_legendre_basis(m.lower, m.upper, m.degree);
    case smooth_basis::bspline: break;
  }
  return spline_of(m);
}

// the rows of the product of two bases, the functions of `b` varying fastest
engine::design_entries product_rows(const engine::design_entries& a, const engine::design_entries& b, int b_dimension) {
  engine::design_entries d;
  d.width = a.width * b.width;
  const std::size_t n = a.value.size() / static_cast<std::size_t>(a.width);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i * a.width; j < (i + 1) * a.width; ++j)
      for (std::size_t k = i * b.width; k < (i + 1) * b.width; ++k) {
        d.value.push_back(a.value[j] * b.value[k]);
        d.coefficient.push_back(a.coefficient[j] * b_dimension + b.coefficient[k]);
      }
  return d;
}

// the rows of all the functions, those of the last margin varying fastest
engine::design_entries unconstrained_rows(const std::vector<any_basis>& bases, const std::vector<lowered_margin>& margins,
                                          const std::vector<std::vector<double>>& x) {
  engine::design_entries all;
  for (std::size_t m = 0; m < bases.size(); ++m) {
    engine::design_entries rows =
        with_basis(bases[m], [&](const auto& b) { return engine::design_basis(0, b, x[m], 0); });
    all = m == 0 ? std::move(rows) : product_rows(all, rows, margins[m].dimension);
  }
  return all;
}

// from the rows of all the functions to those of the coefficients of `s`
void constrain_rows(const lowered_smooth& s, engine::design_entries& rows) {
  if (s.dropped_column >= 0)
    for (int& c : rows.coefficient)
      if (c == s.dropped_column) c = -1;
  if (s.transform.empty()) return;
  const std::size_t width = static_cast<std::size_t>(rows.width), n = rows.value.size() / width;
  const std::size_t K = s.transform.size() / static_cast<std::size_t>(s.columns);
  engine::design_entries kept;
  kept.width = s.columns;
  for (std::size_t i = 0; i < n; ++i)
    for (int c = 0; c < s.columns; ++c) {
      double v = 0.0;
      for (std::size_t e = i * width; e < (i + 1) * width; ++e)
        v += rows.value[e] * s.transform[static_cast<std::size_t>(c) * K + static_cast<std::size_t>(rows.coefficient[e])];
      kept.value.push_back(v);
      kept.coefficient.push_back(c);
    }
  rows = std::move(kept);
}

// the first K - 1 rows and columns of a K by K matrix
std::vector<double> without_last(const std::vector<double>& s, int K) {
  std::vector<double> kept;
  for (int j = 0; j + 1 < K; ++j) kept.insert(kept.end(), s.begin() + j * K, s.begin() + j * K + K - 1);
  return kept;
}

// The first K - 1 functions of a basis that sums to one, each less its mean over the rows: T is the identity over a row of
// zeros, less a column of ones times the means. A penalty that leaves the constant free is the same as without the last
// function, and the constant that the curve gives up has a coefficient of one, so the marginal criterion of a single curve
// is that of the sparse form.
void centre_spline(smooth_rows& out, int K) {
  std::vector<double> mean(static_cast<std::size_t>(K), 0.0);
  const auto n = static_cast<double>(out.rows.value.size() / static_cast<std::size_t>(out.rows.width));
  for (std::size_t e = 0; e < out.rows.value.size(); ++e)
    mean[static_cast<std::size_t>(out.rows.coefficient[e])] += out.rows.value[e] / n;
  const auto q = static_cast<std::size_t>(K - 1);
  for (std::size_t c = 0; c < q; ++c)
    for (std::size_t k = 0; k <= q; ++k) out.smooth.transform.push_back((k == c ? 1.0 : 0.0) - mean[c]);
  for (std::vector<double>& s : out.smooth.penalty) {
    std::vector<double> sum(static_cast<std::size_t>(K), 0.0);  // S times a vector of ones
    double total = 0.0;
    for (std::size_t j = 0; j <= q; ++j)
      for (std::size_t i = 0; i <= q; ++i) sum[j] += s[i + j * (q + 1)];
    for (const double v : sum) total += v;
    s = without_last(s, K);
    for (std::size_t j = 0; j < q; ++j)
      for (std::size_t i = 0; i < q; ++i)
        s[i + j * q] += mean[i] * mean[j] * total - (mean[i] * sum[j] + mean[j] * sum[i]);
  }
}

}  // namespace

// The splines of a margin that is not periodic. The differences of the coefficients leave polynomials free only when the
// knots past the ends are equally spaced too; the curves on the interval are the same.
basis::bspline_basis_owner spline_of(const lowered_margin& m) {
  return m.penalty.kind == smooth_penalty_kind::difference
             ? lb::bspline_basis_owner::uniform_extended(m.lower, m.upper, m.dimension, m.degree)
             : lb::bspline_basis_owner::uniform_clamped(m.lower, m.upper, m.dimension, m.degree);
}

smooth_rows make_smooth_rows(const std::vector<smooth_margin>& margins, const std::vector<std::vector<double>>& x,
                             bool without_constant, bool common_to_margins, bool by_factor) {
  smooth_rows out;
  std::vector<any_basis> bases;
  int K = 1;
  for (std::size_t m = 0; m < margins.size(); ++m) {
    const lowered_margin margin = completed(margins[m], x[m], margins.size() > 1);
    bases.push_back(basis_of(margin));
    out.smooth.margins.push_back(margin);
    K *= margin.dimension;
  }
  out.rows = unconstrained_rows(bases, out.smooth.margins, x);

  // the penalty of each direction: the integral of the square of its operator, over the other directions too, or the
  // squared differences of its coefficients. A direction penalized by differences enters the penalties of the others
  // with the identity
  for (std::size_t m = 0; m < bases.size(); ++m) {
    std::vector<std::vector<double>> factor(bases.size());
    std::vector<lb::kronecker_factor> factors;
    for (std::size_t k = 0; k < bases.size(); ++k) {
      const lowered_margin& margin = out.smooth.margins[k];
      const int size = margin.dimension;
      if (margin.penalty.kind == smooth_penalty_kind::difference) {
        if (k == m) {
          factor[k] = difference_gram(size, margin.penalty.order, margin.basis == smooth_basis::cyclic);
        } else {
          factor[k].assign(static_cast<std::size_t>(size) * size, 0.0);
          for (int i = 0; i < size; ++i) factor[k][static_cast<std::size_t>(i) * (size + 1)] = 1.0;
        }
      } else {
        factor[k].resize(static_cast<std::size_t>(size) * size);
        with_basis(bases[k], [&](const auto& b) {
          if (k == m)
            lb::operator_penalty_matrix(b, operator_of(margin.penalty), factor[k].data());
          else
            b.cross_gram(0, 0, factor[k].data());
        });
      }
      factors.push_back({factor[k].data(), size, size});
    }
    std::vector<double> s(static_cast<std::size_t>(K) * K);
    lb::kronecker_product(factors, s.data());
    out.smooth.penalty.push_back(std::move(s));
  }
  if (common_to_margins) {
    std::vector<double> total(static_cast<std::size_t>(K) * K, 0.0);
    for (const std::vector<double>& s : out.smooth.penalty)
      for (std::size_t i = 0; i < total.size(); ++i) total[i] += s[i];
    out.smooth.penalty = {std::move(total)};
  }
  out.smooth.columns = K;
  if (!without_constant) return out;

  out.smooth.columns = K - 1;
  const smooth_basis only = out.smooth.margins.front().basis;
  if (bases.size() == 1 && (only == smooth_basis::bspline || only == smooth_basis::cyclic)) {
    // The functions sum to one, so without one of them they span the same curves up to a constant. One constant cannot
    // make up for the curves of several levels, nor for a penalty that weighs the constant of the curve.
    if (by_factor || out.smooth.margins.front().penalty.kind == smooth_penalty_kind::oscillator) {
      centre_spline(out, K);
      constrain_rows(out.smooth, out.rows);
      return out;
    }
    out.smooth.dropped_column = K - 1;
    constrain_rows(out.smooth, out.rows);
    for (std::vector<double>& s : out.smooth.penalty) s = without_last(s, K);
    return out;
  }

  // the curves whose values at the rows sum to zero
  using matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  const std::size_t n = x.front().size();
  matrix mean("laplace::model::smooth_constraint", 1, K);
  for (std::size_t e = 0; e < out.rows.value.size(); ++e)
    mean(0, out.rows.coefficient[e]) += out.rows.value[e] / static_cast<double>(n);
  const lb::basis_transform transform = lb::make_basis_transform(K, mean, matrix(), matrix(), 0);
  if (!transform.status().success) throw std::invalid_argument("the constraint of the curve could not be solved");
  const auto& T = transform.matrix();
  const int q = K - 1;
  for (std::vector<double>& s : out.smooth.penalty) {
    std::vector<double> reduced(static_cast<std::size_t>(q) * q);
    transform.congruence(s.data(), reduced.data());
    s = std::move(reduced);
  }
  for (int c = 0; c < q; ++c)
    for (int k = 0; k < K; ++k) out.smooth.transform.push_back(T(k, c));
  constrain_rows(out.smooth, out.rows);
  return out;
}

engine::design_entries smooth_rows_at(const lowered_smooth& smooth, const std::vector<std::vector<double>>& x) {
  std::vector<any_basis> bases;
  for (const lowered_margin& m : smooth.margins) bases.push_back(basis_of(m));
  engine::design_entries rows = unconstrained_rows(bases, smooth.margins, x);
  constrain_rows(smooth, rows);
  return rows;
}

}  // namespace laplace::model::detail_lowering
