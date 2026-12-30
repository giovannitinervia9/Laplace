// The check of a law by its own functions (laplace::model): each is compared with the others at values inside the domains.
#pragma once

#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_expectation.hpp>
#include <laplace/distrib/multivariate_core.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/engine/unit_law_operations.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace laplace::model {

/**
 * \ingroup model_law_plugins
 * \brief Descriptor of one natural parameter of a law being checked.
 */
struct checked_parameter {
  std::string name;
  double lower;
  double upper;
  distrib::distrib_kinks axis_kinks;
};

/**
 * \ingroup model_law_plugins
 * \brief Declared structure and optional members of a univariate law.
 */
struct checked_law_shape {
  bool discrete = false;
  std::vector<checked_parameter> parameters;
  std::vector<std::string> data_fields;
  int density_orders = 4;             ///< Highest order of parameter derivatives of the log-density, 4 to 6.
  bool response_derivatives = false;  ///< Derivatives in the response, to total order 6.
  bool information = false;           ///< Expected Fisher information.
  bool information_derivatives = false;  ///< Derivatives of expected information to order 4.
  bool cumulative = false;            ///< Own log F and log(1 - F).
  bool cumulative_derivatives = false;   ///< Derivatives of log F and log(1 - F) to order 6.
  bool quantile = false;              ///< Own quantile function.
  bool generator = false;             ///< Own random draw generator.
  bool moments = false;               ///< Own mean and variance in closed form.
  bool moment_derivatives = false;    ///< Own first derivatives of the mean and the variance.
};

/**
 * \ingroup model_law_plugins
 * \brief Parameter values, per-unit data fields, and response value at which a law is evaluated.
 */
struct checked_point {
  const double* parameters;
  const double* data;
  double response;
};

/**
 * \ingroup model_law_plugins
 * \brief Support, centre, scale, response kinks, and point-mass atoms of a law at one parameter point.
 */
struct checked_law_range {
  double lower;
  double upper;
  double center;
  double scale;
  distrib::distrib_kinks response_kinks;
  std::vector<double> atom_points;
  std::vector<double> atom_log_masses;
};

class checkable_univariate_law;
class checkable_vector_law;

/// \ingroup model_law_plugins
/// \brief The functions of a law, for check_law(): one of the two pointers is not null.
class checkable_law {
 public:
  virtual ~checkable_law() = default;
  /// \brief The functions of a law of one number, or null.
  virtual const checkable_univariate_law* univariate() const { return nullptr; }
  /// \brief The functions of a law of several numbers, or null.
  virtual const checkable_vector_law* vector() const { return nullptr; }
};

/**
 * \ingroup model_law_plugins
 * \brief The functions of a law of one number, for check_law().
 *
 * Derivative tensors are returned packed in the lexicographic order of distrib::sym_tensor.
 */
class checkable_univariate_law : public checkable_law {
 public:
  const checkable_univariate_law* univariate() const final { return this; }
  /// \brief Declared shape and capabilities of the law.
  virtual checked_law_shape shape() const = 0;
  /// \brief Support, centre, scale, response kinks, and atoms at `at` (`at.response` is not read).
  virtual checked_law_range range(const checked_point& at) const = 0;
  /// \brief Non-smooth points in `parameter` placed by `at.response`.
  virtual distrib::distrib_kinks parameter_kinks(int parameter, const checked_point& at) const = 0;
  /// \brief Log-density or log-probability mass at `at`.
  virtual double log_density(const checked_point& at) const = 0;
  /// \brief Packed derivative tensor of order `in_response` in the response and `in_parameters` in the parameters.
  virtual std::vector<double> density_derivative(int in_response, int in_parameters, const checked_point& at) const = 0;
  /// \brief Expected information (`order == 0`) or its derivatives (`order` 1 to 4), pair after pair.
  virtual std::vector<double> information(int order, const checked_point& at) const = 0;
  /// \brief Logarithm of the cumulative function (`upper == false`) or of its complement (`upper == true`).
  virtual double log_cumulative(bool upper, const checked_point& at) const = 0;
  /// \brief Packed parameter derivatives of order `order` (1 to 6) of log F or log(1 - F).
  virtual std::vector<double> cumulative_derivative(int order, bool upper, const checked_point& at) const = 0;
  /// \brief Unit-level engine operations for this law.
  virtual const engine::unit_law_operations& operations() const = 0;
  /// \brief Serialized instance of the law for engine operations.
  virtual engine::row_distrib_instance instance() const = 0;
};

/// \ingroup model_law_plugins
/// \brief The parameters of a law of several numbers, and what a check of its density can do.
struct checked_vector_shape {
  std::vector<checked_parameter> parameters;  ///< One for each of the \f$P\f$ numbers, in the order of the law.
  bool counts_trials = false;                 ///< The number of trials is that of each unit.
  bool on_the_plane = false;                  ///< A density of two numbers on the whole plane.
};

/// \ingroup model_law_plugins
/// \brief The functions of a law of several numbers, for check_law(). `parameters` has \f$P\f$ numbers.
class checkable_vector_law : public checkable_law {
 public:
  const checkable_vector_law* vector() const final { return this; }
  /// \brief The parameters and their domains.
  virtual checked_vector_shape shape() const = 0;
  /// \brief The log-density \f$\ell\f$.
  virtual double log_density(const double* parameters, const double* response) const = 0;
  /// \brief The \f$P\f$ first derivatives of \f$\ell\f$.
  virtual std::vector<double> first(const double* parameters, const double* response) const = 0;
  /// \brief The \f$P \times P\f$ second derivatives of \f$\ell\f$, by rows.
  virtual std::vector<double> second(const double* parameters, const double* response) const = 0;
  /// \brief \f$\sum_t \ell_{pqt} u_t\f$, \f$P \times P\f$ by rows.
  virtual std::vector<double> third(const double* parameters, const double* response, const double* u) const = 0;
  /// \brief \f$\sum_{pqrs} \ell_{pqrs} v_p v_q u_r u_s\f$.
  virtual double fourth(const double* parameters, const double* response, const double* u, const double* v) const = 0;
  /// \brief Unit-level engine operations for this law.
  virtual const engine::unit_law_operations& operations() const = 0;
  /// \brief Serialized instance of the law for engine operations.
  virtual engine::row_distrib_instance instance() const = 0;
};

namespace detail_check_law {

template <class D>
concept has_order5 = requires(const D d) { d.logpdf_d5(0.0); } || requires(const D d) { d.logpmf_d5(0.0); };

template <class D>
concept has_order6 = requires(const D d) { d.logpdf_d6(0.0); } || requires(const D d) { d.logpmf_d6(0.0); };

template <class D>
concept has_response_derivatives = requires(const D d) { d.template logpdf_dy_dk<1, 0>(0.0); };

template <class D>
concept has_information = requires(const D d) { d.expected_info(); };

template <class D>
concept has_information_d4 = requires(const D d) { d.expected_info_d4(); };

template <class D>
concept has_cumulative = requires(const D d) {
  d.log_cdf(0.0);
  d.log_ccdf(0.0);
};

template <class D>
concept has_cumulative_derivatives = requires(const D d) {
  d.template log_cdf_dk<1>(0.0);
  d.template log_ccdf_dk<1>(0.0);
};

template <class D>
concept has_quantile = requires(const D d) { d.quantile(0.5); };

template <class D>
concept has_generator = requires(const D d) { d.rng(std::uint64_t{0}, std::uint64_t{0}); };

template <class D>
concept has_moment_derivatives = requires(const D d) { d.mean_and_variance_d1(); };

template <class D>
concept has_response_kinks = requires(const D d) { d.y_kinks(); };

template <class D>
concept has_parameter_kinks = requires(const D d) { d.param_kinks(0, 0.0); };

}  // namespace detail_check_law

/**
 * \ingroup model_law_plugins
 * \brief The functions of the law `D` for check_law(), of one number or, by the specialization, of several.
 * \tparam D Distribution type.
 */
template <class D>
class checkable_law_of final : public checkable_univariate_law {
 public:
  /// \brief Constructs the adapter from an instance of `D`.
  explicit checkable_law_of(const D& law) : law_(law) {}

  checked_law_shape shape() const override {
    checked_law_shape s;
    s.discrete = (D::kind == distrib::distrib_kind::discrete);
    s.parameters.reserve(static_cast<std::size_t>(D::n_params));
    for (int j = 0; j < D::n_params; ++j)
      s.parameters.push_back({D::params[j].name, D::params[j].lower, D::params[j].upper, D::params[j].axis_kinks});
    constexpr int Q = distrib::distrib_n_data<D>();
    if constexpr (Q > 0) {
      const auto* fields = distrib::distrib_data_fields<D>();
      s.data_fields.reserve(static_cast<std::size_t>(Q));
      for (int q = 0; q < Q; ++q) s.data_fields.emplace_back(fields[q].name);
    }
    if constexpr (detail_check_law::has_order6<D>) s.density_orders = 6;
    else if constexpr (detail_check_law::has_order5<D>) s.density_orders = 5;
    else s.density_orders = 4;
    s.response_derivatives = detail_check_law::has_response_derivatives<D>;
    s.information = detail_check_law::has_information<D>;
    s.information_derivatives = detail_check_law::has_information<D> && detail_check_law::has_information_d4<D>;
    s.cumulative = detail_check_law::has_cumulative<D>;
    s.cumulative_derivatives = detail_check_law::has_cumulative<D> && detail_check_law::has_cumulative_derivatives<D>;
    s.quantile = detail_check_law::has_quantile<D>;
    s.generator = detail_check_law::has_generator<D>;
    s.moments = distrib::declares_mean_and_variance<D>;
    s.moment_derivatives = detail_check_law::has_moment_derivatives<D>;
    return s;
  }

  checked_law_range range(const checked_point& p) const override {
    const D d = at(p);
    checked_law_range r;
    r.lower = d.support_lower();
    r.upper = d.support_upper();
    r.center = d.center();
    r.scale = d.scale();
    if constexpr (detail_check_law::has_response_kinks<D>) r.response_kinks = d.y_kinks();
    constexpr int na = distrib::distrib_n_atoms<D>();
    if constexpr (na > 0) {
      r.atom_points.reserve(static_cast<std::size_t>(na));
      r.atom_log_masses.reserve(static_cast<std::size_t>(na));
      for (int i = 0; i < na; ++i) {
        r.atom_points.push_back(distrib::distrib_atom_point(d, i));
        r.atom_log_masses.push_back(distrib::distrib_atom_log_mass(d, i));
      }
    }
    return r;
  }

  distrib::distrib_kinks parameter_kinks(int parameter, const checked_point& p) const override {
    if constexpr (detail_check_law::has_parameter_kinks<D>) {
      return at(p).param_kinks(parameter, p.response);
    } else {
      (void)parameter;
      (void)p;
      return {};
    }
  }

  double log_density(const checked_point& p) const override {
    return distrib::detail_generic::log_density(at(p), p.response);
  }

  std::vector<double> density_derivative(int in_response, int in_parameters, const checked_point& p) const override {
    if (in_response == 0) {
      if (in_parameters < 1 || in_parameters > 6) return {};
      const D d = at(p);
      std::vector<double> out;
      visit_order<1, 6>(in_parameters, [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        if constexpr (K <= 4 || (K == 5 && detail_check_law::has_order5<D>) ||
                      (K == 6 && detail_check_law::has_order6<D>)) {
          out = unpack(distrib::detail_generic::log_density_dk<K>(d, p.response));
        }
      });
      return out;
    }
    if constexpr (detail_check_law::has_response_derivatives<D>) {
      if (in_response < 1 || in_parameters < 0 || in_response + in_parameters > 6) return {};
      const D d = at(p);
      std::vector<double> out;
      visit_order<1, 6>(in_response, [&](auto j_tag) {
        constexpr int J = decltype(j_tag)::value;
        visit_order<0, 6 - J>(in_parameters, [&](auto k_tag) {
          constexpr int K = decltype(k_tag)::value;
          out = unpack(d.template logpdf_dy_dk<J, K>(p.response));
        });
      });
      return out;
    }
    return {};
  }

  std::vector<double> information(int order, const checked_point& p) const override {
    if (order == 0) {
      if constexpr (detail_check_law::has_information<D>) return unpack(at(p).expected_info());
      return {};
    }
    if constexpr (detail_check_law::has_information<D> && detail_check_law::has_information_d4<D>) {
      if (order < 1 || order > 4) return {};
      const D d = at(p);
      std::vector<double> out;
      auto pack = [&](const auto& tensor) {
        using T = std::decay_t<decltype(tensor)>;
        constexpr int sub_size = std::decay_t<decltype(tensor.pair[0])>::size;
        out.reserve(static_cast<std::size_t>(T::n_pairs) * static_cast<std::size_t>(sub_size));
        for (int i = 0; i < T::n_pairs; ++i)
          out.insert(out.end(), tensor.pair[i].v, tensor.pair[i].v + sub_size);
      };
      if (order == 1) pack(d.expected_info_d1());
      else if (order == 2) pack(d.expected_info_d2());
      else if (order == 3) pack(d.expected_info_d3());
      else if (order == 4) pack(d.expected_info_d4());
      return out;
    }
    return {};
  }

  double log_cumulative(bool upper, const checked_point& p) const override {
    if constexpr (detail_check_law::has_cumulative<D>) {
      const D d = at(p);
      return upper ? d.log_ccdf(p.response) : d.log_cdf(p.response);
    } else {
      (void)upper;
      (void)p;
      return std::numeric_limits<double>::quiet_NaN();
    }
  }

  std::vector<double> cumulative_derivative(int order, bool upper, const checked_point& p) const override {
    if constexpr (detail_check_law::has_cumulative<D> && detail_check_law::has_cumulative_derivatives<D>) {
      if (order < 1 || order > 6) return {};
      const D d = at(p);
      std::vector<double> out;
      visit_order<1, 6>(order, [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        out = unpack(upper ? d.template log_ccdf_dk<K>(p.response) : d.template log_cdf_dk<K>(p.response));
      });
      return out;
    }
    return {};
  }

  const engine::unit_law_operations& operations() const override { return engine::unit_law_operations_on<D>(); }

  engine::row_distrib_instance instance() const override { return engine::make_row_distrib_instance(law_); }

 private:
  D law_;

  D at(const checked_point& p) const { return distrib::distrib_at_unit(law_, p.parameters, p.data); }

  template <int K>
  static std::vector<double> unpack(const distrib::sym_tensor<D::n_params, K>& t) {
    return std::vector<double>(t.v, t.v + distrib::sym_tensor<D::n_params, K>::size);
  }

  template <int First, int... Offsets, class F>
  static void visit_order_impl(int k, F&& f, std::integer_sequence<int, Offsets...>) {
    (((First + Offsets == k) ? (f(std::integral_constant<int, First + Offsets>{}), 0) : 0), ...);
  }

  template <int First, int Last, class F>
  static void visit_order(int k, F&& f) {
    if (k < First || k > Last) return;
    visit_order_impl<First>(k, std::forward<F>(f), std::make_integer_sequence<int, Last - First + 1>{});
  }
};

/// \ingroup model_law_plugins
/// \brief The functions of the law `D` of several numbers, by the kernel that a fit reads.
template <distrib::multivariate_distrib D>
class checkable_law_of<D> final : public checkable_vector_law {
 public:
  /// \brief Constructs the adapter from an instance of `D`.
  explicit checkable_law_of(const D& law) : law_(law) {}

  checked_vector_shape shape() const override {
    checked_vector_shape s;
    for (int j = 0; j < D::n_params; ++j) {
      const auto kind = D::params[j].kind;
      // the coordinates of a simplex and of the parameters of a matrix are on the whole line
      const bool declared = kind == distrib::distrib_mv_param_kind::scalar || kind == distrib::distrib_mv_param_kind::vector;
      const int n = law_.param_size(j);
      for (int i = 0; i < n; ++i)
        s.parameters.push_back({D::params[j].name + (n > 1 ? "[" + std::to_string(i + 1) + "]" : std::string()),
                                declared ? distrib::mv_coord_lower(law_, j, i) : -distrib::distrib_infinity,
                                declared ? distrib::mv_coord_upper(law_, j, i) : distrib::distrib_infinity,
                                {}});
    }
    if constexpr (distrib::mv_unit_counts_trials<D>) s.counts_trials = law_.size == 0.0;
    s.on_the_plane = D::kind == distrib::distrib_kind::continuous && law_.dim() == 2 && law_.y_coord_size() == 2;
    return s;
  }

  double log_density(const double* p, const double* y) const override {
    const unit at(law_, p, y, 0, 0);
    return at.kernel.value(at.u);
  }
  std::vector<double> first(const double* p, const double* y) const override {
    const unit at(law_, p, y, 1, 0);
    std::vector<double> g(at.size());
    at.kernel.d1(at.u, g.data());
    return g;
  }
  std::vector<double> second(const double* p, const double* y) const override {
    const unit at(law_, p, y, 2, 0);
    std::vector<double> h(at.size() * at.size());
    at.kernel.d2(at.u, h.data());
    return h;
  }
  std::vector<double> third(const double* p, const double* y, const double* u) const override {
    unit at(law_, p, y, 3, 1);
    at.kernel.set_directions(at.u, u);
    const std::vector<double> weights(at.size() * at.size());
    std::vector<double> trace(at.size()), c(at.size() * at.size());
    at.kernel.d3_contracted(at.u, weights.data(), trace.data(), c.data());
    return c;
  }
  double fourth(const double* p, const double* y, const double* u, const double* v) const override {
    unit at(law_, p, y, 4, 1);
    at.kernel.set_directions(at.u, u);
    const std::size_t n = at.size();
    std::vector<double> weights(n * n);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) weights[i * n + j] = v[i] * v[j];
    double sum = 0.0;
    at.kernel.d4_contracted(at.u, weights.data(), &sum);
    return sum;
  }

  const engine::unit_law_operations& operations() const override { return engine::unit_law_operations_on<D>(); }
  engine::row_distrib_instance instance() const override { return engine::make_row_distrib_instance(law_); }

 private:
  using kernel_type = distrib::mv_unit_kernel<D>;
  struct unit {
    kernel_type kernel;
    std::vector<double> scratch;
    typename kernel_type::unit_type u;
    unit(const D& law, const double* p, const double* y, int order, int directions)
        : kernel(law), scratch(static_cast<std::size_t>(kernel.scratch_size(order, directions)) + 1),
          u(kernel.prepare(y, p, order, directions, scratch.data())) {}
    std::size_t size() const { return static_cast<std::size_t>(kernel.param_size()); }
  };
  D law_;
};

/**
 * \ingroup model_law_plugins
 * \brief Result of one consistency check run by check_law().
 */
struct law_check_row {
  std::string law;      ///< The name of the law.
  std::string check;    ///< What was checked, in words.
  bool passed = false;  ///< False when not checked, with `reason` explaining why; a failing check throws.
  std::string reason;   ///< Note on what was not checked or not decided.
};

/**
 * \ingroup model_law_plugins
 * \brief Callback invoked with the name of each check before it is run.
 */
using law_check_step = std::function<void(const std::string& check)>;

/**
 * \ingroup model_law_plugins
 * \brief Checks the functions of a law against one another at points inside its parameter domains.
 *
 * Compares the functions of `law` with one another at values inside the declared domains of its parameters,
 * throwing model_error with code `law_check_failed` at the first disagreement. Does not probe near the ends
 * of the parameter domains. Kokkos must be running.
 * \param name Display name of the law used in rows and error messages.
 * \param law The law to check.
 * \param step Optional callback invoked before each check begins.
 * \return One row per check that passed or was skipped.
 */
std::vector<law_check_row> check_law(const std::string& name, const checkable_law& law, const law_check_step& step = {});

}  // namespace laplace::model
