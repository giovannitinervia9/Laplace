// The basis, the constraint and the penalty of a smooth (lower_smooth.hpp).
#include "lower_smooth.hpp"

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

// What the description leaves open: 10 functions (11 for Fourier, whose number is odd; 5 per direction of a surface),
// pieces of degree 3, the penalty on the second derivative; a statement that needs a higher degree or more functions
// gets them.
lowered_margin completed(const smooth_margin& said, const std::vector<double>& x, bool surface) {
  lowered_margin m;
  m.basis = said.basis.value_or(smooth_basis::bspline);
  if (said.dimension && *said.dimension < 2)
    throw model_error(model_error_code::invalid_number, {}, "a basis of one function has no curve",
                      "Give a dimension of at least 2");
  const int order = said.penalty ? operator_of(*said.penalty).order() : 0;
  const int usual = surface ? 5 : 10;
  if (m.basis == smooth_basis::fourier) {
    m.dimension = said.dimension.value_or(std::max(surface ? 5 : 11, 2 * ((order + 1) / 2) + 1));
    if (m.dimension % 2 == 0)
      throw model_error(model_error_code::invalid_number, {},
                        "a Fourier basis has the constant and pairs of a sine and a cosine, so its dimension is odd, not " +
                            std::to_string(m.dimension));
  } else if (m.basis == smooth_basis::legendre) {
    m.dimension = said.dimension.value_or(std::max(usual, order + 1));
    m.degree = m.dimension - 1;
  } else {
    const int degree = std::max(3, order);
    m.degree = said.degree.value_or(said.dimension ? std::min(degree, *said.dimension - 1) : degree);
    m.dimension = said.dimension.value_or(std::max(usual, m.degree + 2));
  }
  if (said.penalty) {
    m.penalty = *said.penalty;
  } else {
    if (m.basis != smooth_basis::fourier && m.degree < 1)
      throw model_error(model_error_code::invalid_number, {},
                        "pieces of degree 0 have no derivative to penalize", "Give a degree of at least 1");
    m.penalty = derivative_penalty(m.basis == smooth_basis::fourier ? 2 : std::min(2, m.degree));
  }
  const auto [low, high] = std::ranges::minmax_element(x);
  m.lower = said.origin.value_or(*low);
  m.upper = said.period ? m.lower + *said.period : *high;  // validate() asks every periodic basis for its period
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
  return lb::bspline_basis_owner::uniform_clamped(m.lower, m.upper, m.dimension, m.degree);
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

// the first K - 1 rows and columns of a K by K matrix
std::vector<double> without_last(const std::vector<double>& s, int K) {
  std::vector<double> kept;
  for (int j = 0; j + 1 < K; ++j) kept.insert(kept.end(), s.begin() + j * K, s.begin() + j * K + K - 1);
  return kept;
}

}  // namespace

smooth_rows make_smooth_rows(const std::vector<smooth_margin>& margins, const std::vector<std::vector<double>>& x,
                             bool without_constant) {
  smooth_rows out;
  std::vector<any_basis> bases;
  int K = 1;
  for (std::size_t m = 0; m < margins.size(); ++m) {
    const lowered_margin margin = completed(margins[m], x[m], margins.size() > 1);
    bases.push_back(basis_of(margin));
    engine::design_entries rows =
        with_basis(bases.back(), [&](const auto& b) { return engine::design_basis(0, b, x[m], 0); });
    out.rows = m == 0 ? std::move(rows) : product_rows(out.rows, rows, margin.dimension);
    out.smooth.margins.push_back(margin);
    K *= margin.dimension;
  }

  // the penalty of each direction: the integral of the square of its operator, over the other directions too
  for (std::size_t m = 0; m < bases.size(); ++m) {
    std::vector<std::vector<double>> factor(bases.size());
    std::vector<lb::kronecker_factor> factors;
    for (std::size_t k = 0; k < bases.size(); ++k) {
      const int size = out.smooth.margins[k].dimension;
      factor[k].resize(static_cast<std::size_t>(size) * size);
      with_basis(bases[k], [&](const auto& b) {
        if (k == m)
          lb::operator_penalty_matrix(b, operator_of(out.smooth.margins[k].penalty), factor[k].data());
        else
          b.cross_gram(0, 0, factor[k].data());
      });
      factors.push_back({factor[k].data(), size, size});
    }
    std::vector<double> s(static_cast<std::size_t>(K) * K);
    lb::kronecker_product(factors, s.data());
    out.smooth.penalty.push_back(std::move(s));
  }
  out.smooth.columns = K;
  if (!without_constant) return out;

  out.smooth.columns = K - 1;
  const smooth_basis only = out.smooth.margins.front().basis;
  if (bases.size() == 1 && (only == smooth_basis::bspline || only == smooth_basis::cyclic)) {
    // the functions sum to one, so without one of them they span the same curves up to a constant
    out.smooth.dropped_column = K - 1;
    for (int& c : out.rows.coefficient)
      if (c == K - 1) c = -1;
    for (std::vector<double>& s : out.smooth.penalty) s = without_last(s, K);
    return out;
  }

  // the curves whose values at the rows sum to zero
  using matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  const std::size_t n = x.front().size(), width = static_cast<std::size_t>(out.rows.width);
  matrix mean("laplace::model::smooth_constraint", 1, K);
  for (std::size_t e = 0; e < out.rows.value.size(); ++e)
    mean(0, out.rows.coefficient[e]) += out.rows.value[e] / static_cast<double>(n);
  const lb::basis_transform transform = lb::make_basis_transform(K, mean, matrix(), matrix(), 0);
  if (!transform.status().success) throw std::invalid_argument("the constraint of the curve could not be solved");
  const auto& T = transform.matrix();
  const int q = K - 1;
  engine::design_entries rows;
  rows.width = q;
  for (std::size_t i = 0; i < n; ++i)
    for (int c = 0; c < q; ++c) {
      double v = 0.0;
      for (std::size_t e = i * width; e < (i + 1) * width; ++e) v += out.rows.value[e] * T(out.rows.coefficient[e], c);
      rows.value.push_back(v);
      rows.coefficient.push_back(c);
    }
  out.rows = std::move(rows);
  for (std::vector<double>& s : out.smooth.penalty) {
    std::vector<double> reduced(static_cast<std::size_t>(q) * q);
    transform.congruence(s.data(), reduced.data());
    s = std::move(reduced);
  }
  for (int c = 0; c < q; ++c)
    for (int k = 0; k < K; ++k) out.smooth.transform.push_back(T(k, c));
  return out;
}

}  // namespace laplace::model::detail_lowering
