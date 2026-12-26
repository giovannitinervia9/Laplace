// A multivariate Gaussian unit some of whose components are known only to lie in an interval
// (laplace::distrib).
//
// With o the observed and c the censored components, the unit contributes
//
//   l(y; theta) = log f(y_o; theta) + log P(lower_c <= Y_c <= upper_c | Y_o = y_o; theta),
//
// f the density of the observed components. The unit's record holds the d lower ends, in place of the
// response, and then the d upper ones.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/detail/censored_unit.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/multivariate_unit_missing.hpp>
#include <laplace/distrib/multivariate_unit_triples.hpp>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace laplace::distrib {

namespace detail_mv_unit {

// How a law reads the two ends of one component of a unit, for mv_censored_distrib<D>. A specialization sets
// `available = true` and gives `static int state(const D& law, int j, double lower, double upper)` (host) with the
// codes of component_code.
template <class D>
struct censored_component {
  static constexpr bool available = false;
};

struct component_code {
  static constexpr int invalid = -1, observed = 0, censored = 1, missing = 2, two_ends = 3, impossible = 4;
};

template <class D>
  requires(std::is_same_v<D, mvgaussian1_distrib<log_chol>> || std::is_same_v<D, mvgaussian2_distrib<log_chol>>)
struct censored_component<D> {
  static constexpr bool available = true;
  static constexpr const char* counted = "censored components";  // what the limit of max_censored counts, for the messages
  static int state(const D&, int, double lower, double upper) {
    return censored_gaussian<false>::component_state(lower, upper);
  }
};

template <class State>
void check_unit_records(const char* name, bool ends, int d, int n, int size, const double* record, const int* unit,
                        const char* counted, State&& state) {
  auto refuse = [name](const std::string& what) { throw std::invalid_argument(std::string(name) + ": " + what); };
  if (ends) {
    if (size != 2 * d)
      refuse("a unit needs " + std::to_string(d) + " lower ends, in the response, and as many upper ends, in the data "
             "fields; its record has " + std::to_string(size) + " numbers");
  } else {
    if (size != d)
      refuse("a unit needs " + std::to_string(d) + " numbers; its record has " + std::to_string(size));
  }
  std::vector<char> seen(static_cast<std::size_t>(d), 0);
  for (int i = 0; i < n; ++i) {
    const double* const lower = record + static_cast<std::size_t>(i) * size;
    const double* const upper = ends ? lower + d : lower;
    const std::string who = "unit " + std::to_string(unit != nullptr ? unit[i] : i);
    int k = 0;
    for (int j = 0; j < d; ++j) {
      const int st = state(j, lower[j], upper[j]);
      const std::string where = who + ", component " + std::to_string(j) + ": ";
      if (st < 0) {
        if (lower[j] != lower[j])
          refuse(where + "the lower end is NaN and the upper end is finite; a left-censored value has the lower end "
                 "-inf, a missing one no finite upper end");
        if (upper[j] != upper[j]) refuse(where + "the upper end is NaN");
        if (lower[j] > upper[j]) refuse(where + "the lower end is above the upper one");
        refuse(where + "both ends are the same infinity");
      }
      if (st == component_code::two_ends)
        refuse(where + "both ends are finite and inside the support of the component's law; one side must be open in this version");
      if (st == component_code::impossible)
        refuse(where + (ends ? "no value of the component's law lies in the interval"
                             : "the value is not one of the component's law"));
      if (st != component_code::missing) seen[j] = 1;
      if (st == component_code::censored) ++k;
    }
    if (k > max_censored)
      refuse(who + " has " + std::to_string(k) + " " + counted + "; at most " + std::to_string(max_censored) +
             " are admitted");
  }
  for (int j = 0; n > 0 && j < d; ++j)
    if (!seen[j]) refuse("component " + std::to_string(j) + " is missing in every unit");
}

}  // namespace detail_mv_unit

/**
 * \ingroup distrib_mv_censored
 * \brief A multivariate Gaussian law for units with exact, left-, right- and interval-censored components.
 *
 * Component \f$j\f$ of a unit lies in \f$[\mathrm{lower}_j, \mathrm{upper}_j]\f$. The record of a unit holds the
 * \f$d\f$ lower ends in place of the response and then the \f$d\f$ upper ends. Equal ends are an observed component;
 * a lower end \f$-\infty\f$ or an upper end \f$+\infty\f$ leaves that side open. A component is missing when both
 * sides are open, a NaN lower end counting as open if the upper one is not finite.
 *
 * Over a copula the ends are on the scale of the response, and a component whose two ends are finite and inside the
 * support of its law is refused.
 *
 * The law of the parameters, the start and the matrix structure are those of `D`. It declares no expected information.
 *
 * \tparam D `mvgaussian1_distrib` or `mvgaussian2_distrib` over `unstructured_pdmat<log_cholesky_bijector>`, or an
 * `elliptical_copula_distrib` with a Gaussian copula.
 */
template <class D>
struct mv_censored_distrib : D {
  static_assert(detail_mv_unit::censored_component<D>::available,
                "mv_censored_distrib needs a multivariate Gaussian over a log-Cholesky matrix or a Gaussian copula");

  /// The law of the uncensored response.
  using uncensored_type = D;
  /// Marks the law as censored: its value holds log-probabilities of intervals.
  static constexpr bool is_censored = true;
  /// Largest number of censored components of a unit.
  static constexpr int max_censored = detail_mv_unit::max_censored;

  mv_censored_distrib() = default;
  /**
   * \brief Construct from the law of the uncensored response.
   * \param law Instance of `D`.
   */
  LAPLACE_HD explicit mv_censored_distrib(const D& law) : D(law) {}

  /// \brief Data fields of a unit's record after its response: the \f$d\f$ upper ends. \return \f$d\f$.
  LAPLACE_HD int unit_data_size() const { return this->dim(); }

  /**
   * \brief Whether a unit has the derivatives of order 5 that the cubic correction of a kinked penalty reads.
   *
   * With three censored components they can lose more digits than the library admits.
   * \param record The unit's record.
   * \param size Its doubles, \f$2d\f$.
   * \return `false` for a unit with more than two censored components.
   */
  static bool admits_cubic_correction(const double* record, int size) {
    int k = 0;
    for (int j = 0; j < size / 2; ++j)
      if (detail_mv_unit::censored_gaussian<false>::component_state(record[j], record[size / 2 + j]) == 1) ++k;
    return k <= 2;
  }

  /// A censored law has no expected information.
  template <int K, class... Args>
  bool expected_info_dk(Args&&...) const = delete;

  /**
   * \brief Refuse the records of a sample that the law does not admit (host).
   *
   * Throws `std::invalid_argument`, with the unit and the component, for a record without upper ends, a NaN lower end
   * with a finite upper one, a NaN upper end with a finite or infinite lower one, a lower end above the upper, equal
   * infinite ends, both ends finite and inside the support of the component's law (over a copula), an interval
   * containing no value of the component's law, a unit with more than `max_censored` censored components, or a
   * component missing in every unit.
   *
   * \param n Number of units.
   * \param size Doubles of a record.
   * \param record The records, \f$n \times \mathrm{size}\f$ by rows.
   * \param unit Number of each record's unit, for the messages, or `nullptr` for the row itself.
   */
  void check_records(int n, int size, const double* record, const int* unit) const {
    detail_mv_unit::check_unit_records("mv_censored_distrib", true, this->dim(), n, size, record, unit,
                                       detail_mv_unit::censored_component<D>::counted,
                                       [this](int j, double lower, double upper) {
                                         return detail_mv_unit::censored_component<D>::state(*this, j, lower, upper);
                                       });
  }
};

/**
 * \ingroup distrib_mv_censored
 * \brief The censored law of a multivariate Gaussian.
 * \param law Instance of the law of the uncensored response.
 * \return `mv_censored_distrib<D>{law}`.
 */
template <class D>
LAPLACE_HD mv_censored_distrib<D> mv_censored(const D& law) {
  return mv_censored_distrib<D>{law};
}

namespace detail_mv_unit {

template <class D>
inline constexpr bool is_precision_form = std::is_same_v<D, mvgaussian2_distrib<log_chol>>;

// Units whose components are all observed go to the kernel of D, the others to the rule of the censored unit.
template <class D>
struct censored_unit_kernel {
  using part_type = rule_unit_kernel<censored_gaussian<is_precision_form<D>>>;
  mv_unit_kernel<D> complete;
  part_type part;
  int d;

  struct unit_type {
    typename mv_unit_kernel<D>::unit_type full{};
    typename part_type::unit_type part{};
    bool incomplete = false;
  };

  LAPLACE_HD explicit censored_unit_kernel(const D& law) : complete(law), part(law.dim()), d(law.dim()) {}

  LAPLACE_HD int param_size() const { return complete.param_size(); }

  LAPLACE_HD int scratch_size(int order, int A) const {
    const int a = complete.scratch_size(order, A), b = part.scratch_size(order, A);
    return a > b ? a : b;
  }

  LAPLACE_HD unit_type prepare(const double* y, const double* par, int order, int A, double* w) const {
    unit_type u;
    for (int j = 0; j < d; ++j)
      if (part_type_state(y[j], y[d + j]) != 0) u.incomplete = true;
    if (u.incomplete) u.part = part.prepare(y, par, order, A, w);
    else u.full = complete.prepare(y, par, order, A, w);
    return u;
  }

  LAPLACE_HD double value(const unit_type& u) const {
    return u.incomplete ? part.value(u.part) : complete.value(u.full);
  }
  LAPLACE_HD void d1(const unit_type& u, double* g) const {
    if (u.incomplete) part.d1(u.part, g);
    else complete.d1(u.full, g);
  }
  LAPLACE_HD void d2(const unit_type& u, double* H) const {
    if (u.incomplete) part.d2(u.part, H);
    else complete.d2(u.full, H);
  }
  LAPLACE_HD void set_directions(unit_type& u, const double* xi) const {
    if (u.incomplete) part.set_directions(u.part, xi);
    else complete.set_directions(u.full, xi);
  }
  LAPLACE_HD void d3_contracted(const unit_type& u, const double* M, double* c3, double* C) const {
    if (u.incomplete) part.d3_contracted(u.part, M, c3, C);
    else complete.d3_contracted(u.full, M, c3, C);
  }
  LAPLACE_HD void d4_contracted(const unit_type& u, const double* M, double* n) const {
    if (u.incomplete) part.d4_contracted(u.part, M, n);
    else complete.d4_contracted(u.full, M, n);
  }

 private:
  LAPLACE_HD static int part_type_state(double lower, double upper) {
    return censored_gaussian<is_precision_form<D>>::component_state(lower, upper);
  }
};

}  // namespace detail_mv_unit

/**
 * \ingroup distrib_mv_censored
 * \brief Unit-derivative kernel of a censored multivariate Gaussian; the interface is that of mv_unit_block_kernel.
 *
 * The response `y` of `prepare()` is the record of \f$2d\f$ numbers. A record that `check_records()` refuses gives NaN.
 */
template <class D>
struct mv_unit_kernel<mv_censored_distrib<D>> : detail_mv_unit::censored_unit_kernel<D> {
  /**
   * \brief Construct the kernel from a distribution instance.
   * \param law Distribution instance.
   */
  LAPLACE_HD explicit mv_unit_kernel(const mv_censored_distrib<D>& law) : detail_mv_unit::censored_unit_kernel<D>(law) {}
};

template <class D>
  requires mv_unit_has_triples<D>
struct mv_unit_triples_rule<mv_censored_distrib<D>> : detail_mv_unit::censored_gaussian<detail_mv_unit::is_precision_form<D>> {
  static constexpr bool available = true;
  LAPLACE_HD explicit mv_unit_triples_rule(const mv_censored_distrib<D>& law)
      : detail_mv_unit::censored_gaussian<detail_mv_unit::is_precision_form<D>>(law.dim()) {}
};

// The kernel of the censored law reads its missing components itself.
template <class D>
struct mv_unit_missing_rule<mv_censored_distrib<D>> {
  static constexpr bool available = true;
};
template <class D>
struct mv_unit_incomplete_kernel<mv_censored_distrib<D>> : mv_unit_kernel<mv_censored_distrib<D>> {
  using kernel_type = mv_unit_kernel<mv_censored_distrib<D>>;
  static constexpr bool admits = true;
  static constexpr bool keeps_table = false;
  static_assert(!detail_mv_unit::keeps_lambda_table<mv_unit_kernel<D>>,
                "the kernel of a censored unit writes over the workspace that would hold the kept table");

  LAPLACE_HD mv_unit_incomplete_kernel(const mv_censored_distrib<D>& law, bool) : kernel_type(law) {}

  // `reuse` has no effect: no table is kept.
  LAPLACE_HD typename kernel_type::unit_type prepare(const double* y, const double* par, int order, int A, double* w,
                                                     bool reuse = false) const {
    (void)reuse;
    return kernel_type::prepare(y, par, order, A, w);
  }
};
template <class D>
struct mv_unit_incomplete_triples<mv_censored_distrib<D>> : mv_unit_triples<mv_censored_distrib<D>> {
  LAPLACE_HD mv_unit_incomplete_triples(const mv_censored_distrib<D>& law, bool)
      : mv_unit_triples<mv_censored_distrib<D>>(law) {}
};

}  // namespace laplace::distrib
