// Entering the break-point fit of a law in the table of laplace::model: the unit that names
// LAPLACE_REGISTER_BREAK_POINT_LAW compiles fit_break_points() for that law, and the non-template interface finds it by
// the name of the law.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include <laplace/engine/break_point_fit.hpp>
#include <laplace/model/break_point_laws.hpp>

namespace laplace::model {

/// \ingroup model_compiled_forms
/// \brief One entry of the outer vector whose confidence interval is asked for.
struct asked_break_point_interval {
  int entry = 0;                                             ///< in the outer vector: hyperparameters, then shared coefficients
  int term = -1;                                             ///< the break_point_term whose average position the entry is, or \f$-1\f$
  int break_point = 0;                                       ///< the break-point of that term
  double lower = -std::numeric_limits<double>::infinity();   ///< the search does not go below it
  double upper = std::numeric_limits<double>::infinity();    ///< the search does not go above it
};

/// \ingroup model_compiled_forms
/// \brief What a unit needs to fit a model with break-points.
struct break_point_problem {
  const engine::row_model* model = nullptr;                 ///< built, with its law attached; never null
  std::vector<engine::break_point_term> terms;              ///< the break-points
  std::vector<engine::penalty_term> penalties;              ///< the laws of the effects of the subjects
  std::vector<engine::penalty_hyperparameter> hyperparameters;  ///< the free numbers of those laws
  engine::break_point_subjects_options integration;         ///< how the effects are integrated out
  std::vector<std::vector<double>> starts;                  ///< starts of the outer vector: hyperparameters, then shared coefficients
  engine::break_point_fit_options fit;                      ///< the search, its accuracy, its intervals and its progress
  std::vector<asked_break_point_interval> intervals;        ///< found after the fit has converged, by `fit.interval`; with any, `moments` is left empty
};

/// \ingroup model_compiled_forms
/// \brief What a unit returns.
struct break_point_solution {
  engine::break_point_fit_result fit;                       ///< the estimates and what was checked
  engine::break_point_route route = engine::break_point_route::automatic;  ///< the route that ran, never `automatic`
  std::string no_histories;                                 ///< why the merged histories did not run; empty when they did
  std::vector<engine::break_point_effect_place> effects;    ///< what the entries of `moments` are
  std::vector<engine::break_point_effect_moments> moments;  ///< by subject, at the estimates; empty when the likelihood has no value there
  std::vector<engine::break_point_effect_mean_derivatives> mean_derivatives;  ///< how the means of `moments` move with the outer vector; empty with them
  std::vector<engine::break_point_interval> intervals;      ///< one for each asked, in the same order; fewer when `progress` stopped them
};

/// \ingroup model_compiled_forms
/// \brief Fits a model with break-points for one law and computes the moments of the subject effects at the estimates and the intervals that `intervals` asks for.
/// \tparam D The law, a univariate distrib without wrappers.
/// \param p The problem to fit.
/// \return The estimates, the route that ran, and the subject effect moments when the log-likelihood is finite.
/// \throw laplace::engine::break_point_refusal As `break_point_subjects`, which also refuses a model that holds another
/// law.
template <class D>
break_point_solution solve_break_points(const break_point_problem& p) {
  engine::break_point_subjects<engine::distrib_list<D>> subjects(*p.model, p.terms, p.penalties, p.hyperparameters,
                                                                 p.integration);
  break_point_solution s;
  s.fit = engine::fit_break_points(subjects, p.starts, p.fit);
  s.route = subjects.route();
  s.no_histories = subjects.no_histories();
  s.effects = subjects.effects();
  if (p.intervals.empty() && std::isfinite(s.fit.log_likelihood)) {
    optimizers::optimizer_vector point("u", s.fit.estimate.size());
    std::copy(s.fit.estimate.begin(), s.fit.estimate.end(), point.data());
    s.moments = subjects.effect_moments(point);
    s.mean_derivatives = subjects.effect_mean_derivatives(point);
  }
  if (s.fit.converged)
    for (const asked_break_point_interval& a : p.intervals) {
      std::vector<double> weights(s.fit.estimate.size(), 0.0);
      weights[static_cast<std::size_t>(a.entry)] = 1.0;
      s.intervals.push_back(
          engine::break_point_profile_interval(subjects, s.fit, weights, a.lower, a.upper, p.fit, a.term, a.break_point));
      if (s.intervals.back().stopped) break;
    }
  return s;
}

/// \ingroup model_compiled_forms
/// \brief Compiles the break-point solver of a law and enters it in the table of the program.
/// \tparam D The law, a univariate distrib without wrappers.
/// \param law The name of the law.
/// \return `true`, so that a constant with static storage can call it.
/// \throw laplace::model::model_error As enter_break_point_solver().
/// \see LAPLACE_REGISTER_BREAK_POINT_LAW
template <class D>
bool enter_break_point_law(const std::string& law) {
  return enter_break_point_solver(law, &solve_break_points<D>);
}

}  // namespace laplace::model

#define LAPLACE_BREAK_POINT_JOIN_(a, b) a##b
#define LAPLACE_BREAK_POINT_JOIN(a, b) LAPLACE_BREAK_POINT_JOIN_(a, b)

/// \ingroup model_compiled_forms
/// \brief Enters the break-point solver of a law when the program, or the shared library that contains the unit, is
/// loaded.
///
/// `LAPLACE_REGISTER_BREAK_POINT_LAW(name, type)`, outside every namespace: the name of the law and its type.
/// \see laplace::model::enter_break_point_law()
#define LAPLACE_REGISTER_BREAK_POINT_LAW(name, ...)                                                  \
  namespace {                                                                                        \
  [[maybe_unused]] const bool LAPLACE_BREAK_POINT_JOIN(laplace_break_point_entered_, __COUNTER__) =  \
      ::laplace::model::enter_break_point_law<__VA_ARGS__>(name);                                    \
  }
