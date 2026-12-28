// The law of every unit after a fit: its distribution function, quantiles, mean and variance, and draws, for a law known
// only at run time.
//
// The functions read the parameters of the law of each unit and no row model, so they serve a fit read from a file.
#pragma once

#include <laplace/engine/detail/unit_law_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <vector>

namespace laplace::engine {

/**
 * \ingroup engine_unit_law
 * \brief The units whose laws are asked: the parameters of each, its data and its window.
 */
struct unit_law_rows {
  int n_units = 0;                 ///< \f$n\f$
  std::vector<double> parameters;  ///< \f$n \times P\f$ by rows, the natural parameters in the order of the law
  /// \f$n \times Q\f$ by rows, the data fields of the law (a binomial size); empty when it has none. For a multinomial law
  /// with `size = 0`, one number per unit: its number of trials, a whole number not below \f$0\f$.
  std::vector<double> data;
  /// \f$n \times 2\f$ by rows: the unit's response is greater than the first number and at most the second, and the law is
  /// the one given that. Infinite ends leave a side open; empty: no unit has a window.
  std::vector<double> window;
};

/**
 * \ingroup engine_unit_law
 * \brief What the operations of a law can give; the others are refused.
 */
struct unit_law_abilities {
  bool log_probabilities = false;     ///< unit_law_operations::unit_log_probabilities()
  bool quantiles = false;             ///< unit_law_operations::unit_quantiles()
  bool means_and_variances = false;   ///< unit_law_operations::unit_means_and_variances()
  bool draws = false;                 ///< unit_law_operations::unit_draws()
  bool window = false;                ///< a window per unit is admitted
  bool moment_derivatives = false;    ///< unit_law_operations::unit_mean_and_variance_derivatives()
};

/**
 * \ingroup engine_unit_law
 * \brief The quantities of the law of every unit, for one type of law.
 *
 * `law` is an instance of that type, as row_model_spec::distrib_instance holds it, never the censored or windowed form of
 * a model: the window goes in unit_law_rows. An instance without bytes stands for `D{}`. A unit with a NaN among its
 * parameters, its data or its value, or whose window holds no probability, gives NaN and leaves the others as they are.
 *
 * Every function throws `std::invalid_argument` for arrays of a wrong length, an instance of another type, a window that
 * the law does not admit or whose ends are not in order, and a quantity that the law does not give (abilities()).
 * \see unit_law_operations_on(), \ref engine_unit_law
 */
class unit_law_operations {
 public:
  virtual ~unit_law_operations() = default;

  /// \brief What the law gives.
  virtual unit_law_abilities abilities() const = 0;

  /**
   * \brief The distribution function on the two sides of a value, with the complements, as logarithms.
   * \param law The instance of the law.
   * \param rows The units.
   * \param response The value of each unit, \f$y_i\f$.
   * \return \f$n \times 4\f$ by rows: \f$\log F(y_i^-)\f$, \f$\log F(y_i)\f$, \f$\log(1 - F(y_i^-))\f$,
   *         \f$\log(1 - F(y_i))\f$, with \f$F(y^-)\f$ the probability of a value below \f$y\f$.
   */
  virtual std::vector<double> unit_log_probabilities(const row_distrib_instance& law, const unit_law_rows& rows,
                                                     const std::vector<double>& response) const = 0;

  /**
   * \brief The quantile of the law of each unit.
   * \param law The instance of the law.
   * \param rows The units.
   * \param probability The probability of each unit.
   * \return \f$n\f$ values; the ends of the support at 0 and 1, NaN outside \f$[0, 1]\f$.
   */
  virtual std::vector<double> unit_quantiles(const row_distrib_instance& law, const unit_law_rows& rows,
                                             const std::vector<double>& probability) const = 0;

  /**
   * \brief The mean and the variance of the law of each unit.
   * \param law The instance of the law.
   * \param rows The units.
   * \return \f$n \times 2d\f$ by rows: the means of the \f$d\f$ components of the response, then their variances. An
   *         infinite moment is infinite; one that does not exist is NaN.
   */
  virtual std::vector<double> unit_means_and_variances(const row_distrib_instance& law, const unit_law_rows& rows) const = 0;

  /**
   * \brief A draw from the law of each unit.
   *
   * Unit \f$i\f$ reads the uniform numbers of `counter_uniform_source{seed, first_index + i}`: the draws do not depend on
   * the number of threads, nor on how the units are divided among calls.
   * \param law The instance of the law.
   * \param rows The units.
   * \param seed The seed.
   * \param first_index The index of the first unit; `first_index + n` is at most \f$2^{32}\f$.
   * \return \f$n \times d\f$ by rows.
   */
  virtual std::vector<double> unit_draws(const row_distrib_instance& law, const unit_law_rows& rows, std::uint64_t seed,
                                         std::uint64_t first_index) const = 0;

  /**
   * \brief Parameter derivatives of the mean and the variance of the law of each unit.
   * \param law The instance of the law.
   * \param rows The units.
   * \return \f$n \times 2d \times P\f$ by rows: the \f$P\f$ derivatives of each of the \f$d\f$ means, then of each of
   *         the \f$d\f$ variances. Every derivative of a non-finite moment, or of an integral that does not converge, is NaN.
   */
  virtual std::vector<double> unit_mean_and_variance_derivatives(const row_distrib_instance& law,
                                                                 const unit_law_rows& rows) const = 0;

  /**
   * \brief Parameter derivatives of the quantile of the law of each unit.
   * \param law The instance of the law.
   * \param rows The units.
   * \param probability The probability of each unit.
   * \return \f$n \times P\f$ by rows; NaN for a discrete law, a probability outside \f$[0, 1]\f$, an atom point, a
   *         non-finite quantile or log-density, or a tail that does not converge; 0 at a finite support end.
   */
  virtual std::vector<double> unit_quantile_derivatives(const row_distrib_instance& law, const unit_law_rows& rows,
                                                        const std::vector<double>& probability) const = 0;

  /**
   * \brief Parameter derivatives of the distribution function \f$F(y)\f$ of the law of each unit.
   * \param law The instance of the law.
   * \param rows The units.
   * \param response The value of each unit, \f$y_i\f$.
   * \return \f$n \times P\f$ by rows; NaN when \f$y_i\f$ is NaN or the tail does not converge, 0 where the tail has
   *         probability 0.
   */
  virtual std::vector<double> unit_probability_derivatives(const row_distrib_instance& law, const unit_law_rows& rows,
                                                           const std::vector<double>& response) const = 0;
};

/**
 * \ingroup engine_unit_law
 * \brief The operations of the laws of type `D`, each a Kokkos kernel over the units.
 * \tparam D A distrib, not censored and without a window per unit: these are refused at compile time.
 * \see unit_law_operations_on()
 */
template <class D>
class unit_law_operations_of final : public unit_law_operations {
  static_assert(!distrib::distrib_is_censored<D>(),
                "unit_law_operations_of: name the law that censored_distrib or mv_censored_distrib wraps; the quantities "
                "are those of the response before censoring");
  static_assert(!distrib::detail_truncated::is_unit_truncated<D>::value,
                "unit_law_operations_of: name the law that unit_truncated_distrib wraps and give the window in "
                "unit_law_rows");
  static_assert(std::is_trivially_copyable_v<D>, "a law is copied by value into the kernels and must be trivially copyable");

  static constexpr bool is_vector = distrib::multivariate_distrib<D>;

 public:
  unit_law_abilities abilities() const override {
    unit_law_abilities a;
    a.log_probabilities = a.quantiles = !is_vector;
    a.means_and_variances = detail_unit_law::admits_moments<D>();
    if constexpr (is_vector) a.draws = detail_unit_law::vector_draws<D>;
    else a.draws = true;
    a.window = detail_unit_law::admits_window<D>();
    a.moment_derivatives = detail_unit_law::admits_moment_derivatives<D>();
    return a;
  }

  std::vector<double> unit_log_probabilities(const row_distrib_instance& law, const unit_law_rows& rows,
                                             const std::vector<double>& response) const override {
    const std::string who = "unit_log_probabilities";
    if constexpr (is_vector) {
      refuse(who, "a law of several numbers has no distribution function here: only means, variances and draws");
    } else {
      const auto units = check(who, law, rows);
      check_length(who, "response", response.size(), rows.n_units, 1);
      return detail_unit_law::run_units(
          "laplace::engine::unit_log_probabilities", rows.n_units,
          detail_unit_law::log_probability_kernel<D>{units, detail_unit_law::copy_rows("response", response, 1),
                                                     output(rows.n_units, 4)});
    }
  }

  std::vector<double> unit_quantiles(const row_distrib_instance& law, const unit_law_rows& rows,
                                     const std::vector<double>& probability) const override {
    const std::string who = "unit_quantiles";
    if constexpr (is_vector) {
      refuse(who, "a law of several numbers has no quantiles here: only means, variances and draws");
    } else {
      const auto units = check(who, law, rows);
      check_length(who, "probability", probability.size(), rows.n_units, 1);
      return detail_unit_law::run_units(
          "laplace::engine::unit_quantiles", rows.n_units,
          detail_unit_law::quantile_kernel<D>{units, detail_unit_law::copy_rows("probability", probability, 1),
                                              output(rows.n_units, 1)});
    }
  }

  std::vector<double> unit_means_and_variances(const row_distrib_instance& law, const unit_law_rows& rows) const override {
    const std::string who = "unit_means_and_variances";
    if constexpr (!detail_unit_law::admits_moments<D>()) {
      if constexpr (is_vector)
        refuse(who, "this law of several numbers has no mean and covariance in closed form");
      else if constexpr (distrib::detail_generic::wraps_an_angle<D>())
        refuse(who, "the law of an angle has no mean and no variance on the line");
      else
        refuse(who, "a transformed law has none here: the transformation can make them infinite, and nothing says when");
    } else if constexpr (is_vector) {
      const D instance = checked_instance(who, law);
      check_vector(who, instance, rows);
      return detail_unit_law::run_vector_units(
          "laplace::engine::unit_means_and_variances", rows.n_units,
          detail_unit_law::vector_moment_kernel<D>{
              instance, parameters(rows), detail_unit_law::copy_rows("data", rows.data, 1), output(rows.n_units, 2 * instance.dim())});
    } else {
      const auto units = check(who, law, rows);
      return detail_unit_law::run_units("laplace::engine::unit_means_and_variances", rows.n_units,
                                        detail_unit_law::moment_kernel<D>{units, output(rows.n_units, 2)});
    }
  }

  std::vector<double> unit_draws(const row_distrib_instance& law, const unit_law_rows& rows, std::uint64_t seed,
                                 std::uint64_t first_index) const override {
    const std::string who = "unit_draws";
    constexpr std::uint64_t indices = std::uint64_t{1} << 32;  // the width of counter_uniform_source::index
    if (rows.n_units >= 0 && (first_index > indices || indices - first_index < static_cast<std::uint64_t>(rows.n_units)))
      refuse(who, "first_index plus the number of units is above 2^32, the number of indices of a seed");
    if constexpr (!is_vector) {
      const auto units = check(who, law, rows);
      return detail_unit_law::run_units(
          "laplace::engine::unit_draws", rows.n_units,
          detail_unit_law::draw_kernel<D>{units, seed, first_index, output(rows.n_units, 1)});
    } else if constexpr (detail_unit_law::vector_draws<D>) {
      const D instance = checked_instance(who, law);
      check_vector(who, instance, rows);
      return detail_unit_law::run_vector_units(
          "laplace::engine::unit_draws", rows.n_units,
          detail_unit_law::vector_draw_kernel<D>{instance, parameters(rows),
                                                 detail_unit_law::copy_rows("data", rows.data, 1), seed, first_index,
                                                 output(rows.n_units, instance.dim())});
    } else {
      refuse(who, "this law of several numbers has no generator");
    }
  }

  std::vector<double> unit_mean_and_variance_derivatives(const row_distrib_instance& law,
                                                         const unit_law_rows& rows) const override {
    const std::string who = "unit_mean_and_variance_derivatives";
    if constexpr (!detail_unit_law::admits_moment_derivatives<D>()) {
      if constexpr (is_vector) {
        if constexpr (detail_unit_law::admits_moments<D>())
          refuse(who, "this law of several numbers has no derivatives of its mean and covariance");
        else
          refuse(who, "this law of several numbers has no mean and covariance in closed form");
      } else if constexpr (distrib::detail_generic::wraps_an_angle<D>()) {
        refuse(who, "the law of an angle has no mean and no variance on the line");
      } else {
        refuse(who, "a transformed law has none here: the transformation can make them infinite, and nothing says when");
      }
    } else if constexpr (is_vector) {
      const D instance = checked_instance(who, law);
      check_vector(who, instance, rows);
      const int P = distrib::mv_unit_kernel<D>(instance).param_size();
      return detail_unit_law::run_vector_units(
          "laplace::engine::unit_mean_and_variance_derivatives", rows.n_units,
          detail_unit_law::vector_moment_d1_kernel<D>{instance, parameters(rows),
                                                      detail_unit_law::copy_rows("data", rows.data, 1),
                                                      output(rows.n_units, 2 * instance.dim() * P)});
    } else {
      const auto units = check(who, law, rows);
      return detail_unit_law::run_units("laplace::engine::unit_mean_and_variance_derivatives", rows.n_units,
                                        detail_unit_law::moment_d1_kernel<D>{units, output(rows.n_units, 2 * D::n_params)});
    }
  }

  std::vector<double> unit_quantile_derivatives(const row_distrib_instance& law, const unit_law_rows& rows,
                                                const std::vector<double>& probability) const override {
    const std::string who = "unit_quantile_derivatives";
    if constexpr (is_vector) {
      refuse(who, "a law of several numbers has no quantiles here: only means, variances and draws");
    } else {
      const auto units = check(who, law, rows);
      check_length(who, "probability", probability.size(), rows.n_units, 1);
      return detail_unit_law::run_units(
          "laplace::engine::unit_quantile_derivatives", rows.n_units,
          detail_unit_law::quantile_d1_kernel<D>{units, detail_unit_law::copy_rows("probability", probability, 1),
                                                 output(rows.n_units, D::n_params)});
    }
  }

  std::vector<double> unit_probability_derivatives(const row_distrib_instance& law, const unit_law_rows& rows,
                                                   const std::vector<double>& response) const override {
    const std::string who = "unit_probability_derivatives";
    if constexpr (is_vector) {
      refuse(who, "a law of several numbers has no distribution function here: only means, variances and draws");
    } else {
      const auto units = check(who, law, rows);
      check_length(who, "response", response.size(), rows.n_units, 1);
      return detail_unit_law::run_units(
          "laplace::engine::unit_probability_derivatives", rows.n_units,
          detail_unit_law::probability_d1_kernel<D>{units, detail_unit_law::copy_rows("response", response, 1),
                                                    output(rows.n_units, D::n_params)});
    }
  }

 private:
  [[noreturn]] static void refuse(const std::string& who, const std::string& what) {
    throw std::invalid_argument(who + ": " + what);
  }

  static void check_length(const std::string& who, const char* what, std::size_t size, int n, int columns) {
    const std::size_t expected = static_cast<std::size_t>(n) * static_cast<std::size_t>(columns);
    if (size != expected)
      refuse(who, std::string(what) + " has " + std::to_string(size) + " numbers, not " + std::to_string(expected) + " (" +
                      std::to_string(n) + " units by " + std::to_string(columns) + ")");
  }

  static detail_unit_law::rows_view output(int n, int columns) {
    return detail_unit_law::rows_view(Kokkos::view_alloc(Kokkos::WithoutInitializing, "unit_law_output"), n, columns);
  }

  static detail_unit_law::rows_view parameters(const unit_law_rows& rows) {
    const int P = rows.n_units > 0 ? static_cast<int>(rows.parameters.size() / static_cast<std::size_t>(rows.n_units)) : 1;
    return detail_unit_law::copy_rows("parameters", rows.parameters, P > 0 ? P : 1);
  }

  static D checked_instance(const std::string& who, const row_distrib_instance& law) {
    D d{};
    if (law.bytes.empty()) {
      if constexpr (distrib::declares_at_unit<D> || is_vector)
        refuse(who, "the law holds more than its parameters and data fields: give its instance "
                    "(make_row_distrib_instance())");
      return d;
    }
    if (law.bytes.size() != sizeof(D) || law.type_hash != typeid(D).hash_code())
      refuse(who, "the instance is not of the law of these operations; the censored or windowed law of a model is not "
                  "either: give the law that it wraps");
    std::memcpy(static_cast<void*>(&d), law.bytes.data(), sizeof(D));
    return d;
  }

  static void check_vector(const std::string& who, const D& instance, const unit_law_rows& rows) {
    if (rows.n_units < 0) refuse(who, "the number of units is negative");
    if (!rows.window.empty()) refuse(who, "a law of several numbers admits no window");
    check_length(who, "data", rows.data.size(), rows.n_units, detail_unit_law::trials_per_unit(instance) ? 1 : 0);
    for (std::size_t i = 0; i < rows.data.size(); ++i) {
      const double n = rows.data[i];
      if (n < 0.0 || std::isinf(n) || (n == n && n != std::floor(n)))
        refuse(who, "the number of trials of unit " + std::to_string(i) + " is " + std::to_string(n) +
                        ", not a whole number from 0 up");
    }
    check_length(who, "parameters", rows.parameters.size(), rows.n_units,
                 distrib::mv_unit_kernel<D>(instance).param_size());
  }

  static auto check(const std::string& who, const row_distrib_instance& law, const unit_law_rows& rows) {
    constexpr int Q = distrib::distrib_n_data<D>();
    const D instance = checked_instance(who, law);
    if (rows.n_units < 0) refuse(who, "the number of units is negative");
    check_length(who, "parameters", rows.parameters.size(), rows.n_units, D::n_params);
    check_length(who, "data", rows.data.size(), rows.n_units, Q);
    if (!rows.window.empty()) {
      if constexpr (distrib::detail_truncated::is_truncated<D>::value)
        refuse(who, "the law has constant bounds and admits no window: give the law without them and the intersection of "
                    "the bounds with the window of each unit");
      else if constexpr (!detail_unit_law::admits_window<D>())
        refuse(who, "the law of an angle admits no window");
      check_length(who, "window", rows.window.size(), rows.n_units, 2);
      for (int i = 0; i < rows.n_units; ++i) {
        const double after = rows.window[2 * static_cast<std::size_t>(i)];
        const double up_to = rows.window[2 * static_cast<std::size_t>(i) + 1];
        if (!(after < up_to))
          refuse(who, "the window of unit " + std::to_string(i) + " is empty: it goes from " + std::to_string(after) +
                          ", not included, to " + std::to_string(up_to));
      }
    }
    return detail_unit_law::unit_law_view<D>{instance, detail_unit_law::copy_rows("parameters", rows.parameters, D::n_params),
                                             Q > 0 ? detail_unit_law::copy_rows("data", rows.data, Q)
                                                   : detail_unit_law::rows_view(),
                                             detail_unit_law::copy_rows("window", rows.window, 2)};
  }
};

/**
 * \ingroup engine_unit_law
 * \brief The operations of the laws of type `D`. Naming it compiles the kernels of `D`.
 * \tparam D The type of the law (unit_law_operations_of).
 * \return One object per type, valid for the life of the program.
 */
template <class D>
const unit_law_operations& unit_law_operations_on() {
  static const unit_law_operations_of<D> operations;
  return operations;
}

}  // namespace laplace::engine
