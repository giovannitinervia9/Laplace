# The probabilities of the components of a mixture and of the hidden states, given the data.

#' Posterior component probabilities of a mixture model
#'
#' Gives, for a model fitted with \code{\link{mixture_distrib}}, the posterior probability that each row or group of rows
#' belongs to each mixture component.
#'
#' Treating the parameter estimates as known (Redner and Walker, 1984; McLachlan, Lee and Rathnayake, 2019), let \eqn{K}
#' be the number of components, \eqn{\hat{\pi}} the component weights, and \eqn{f_D} the component density or mass.
#' For row \eqn{i}, the posterior probability of component \eqn{k} is
#' \deqn{
#'   p_{ik} = \frac{\hat{\pi}_{ik} f_D(y_i; \hat{\theta}_{ik})}
#'     {\sum_{j=1}^K \hat{\pi}_{ij} f_D(y_i; \hat{\theta}_{ij})}.
#' }
#' When `by` in \code{\link{mixture_distrib}} groups rows into latent classes, the posterior probability for group
#' \eqn{g} is
#' \deqn{
#'   p_{gk} = \frac{\hat{\pi}_{gk} \prod_{i \in g} f_D(y_i; \hat{\theta}_{ik})^{w_i}}
#'     {\sum_{j=1}^K \hat{\pi}_{gj} \prod_{i \in g} f_D(y_i; \hat{\theta}_{ij})^{w_i}},
#' }
#' where \eqn{w_i} is the weight of row \eqn{i}.
#'
#' @param object A model fitted by \code{\link{laplace}} with \code{\link{mixture_distrib}}.
#'
#' @return A data frame with one column per component (`component[1]`, `component[2]`, ...). It has one row per data row,
#'   or one row per group with columns `grouping` and `level` when `by` was given in \code{\link{mixture_distrib}}.
#' @references
#' Redner, R. A. and Walker, H. F. (1984). Mixture densities, maximum likelihood and the EM algorithm. *SIAM Review*, 26(2),
#' 195--239. \doi{10.1137/1026034}
#'
#' McLachlan, G. J., Lee, S. X. and Rathnayake, S. I. (2019). Finite mixture models. *Annual Review of Statistics and Its
#' Application*, 6(1), 355--378. \doi{10.1146/annurev-statistics-031017-100325}
#' @seealso \code{\link{mixture_distrib}}, \code{\link{state_probabilities}}, \code{\link{predict.laplace_fit}},
#'   \code{\link{laplace}}
#' @examples
#' \dontrun{
#' yearly <- data.frame(count = as.numeric(discoveries))
#' m <- laplace_model(
#'   response = count,
#'   distrib = mixture_distrib(distrib = poisson_distrib(), components = 2),
#'   formula = list(mu ~ 1)
#' )
#' f <- laplace(model = m, data = yearly, outer_criterion = NULL, seed = 1)
#' component_probabilities(object = f)
#' }
#' @export
component_probabilities <- function(object) {
  exact_arguments("component_probabilities")
  where <- "`component_probabilities()`"
  check_required(missing(object), "object", where)
  check_object(object, fit_class, "object", where, "laplace()")
  row_probabilities(ask_fit(object, "component_probabilities", where = where)$component_probabilities, "component")
}

#' Hidden state probabilities of a hidden Markov model
#'
#' Gives, for a model fitted with \code{\link{hidden_markov_distrib}}, the probability of each hidden state at each row of
#' the data.
#'
#' Treating the parameter estimates as known, let \eqn{S_t} be the hidden state at row \eqn{t} and \eqn{Y_{1:T}} the
#' responses of its series (Baum et al., 1970; Rabiner, 1989; Zucchini, MacDonald and Langrock, 2016).
#' For each state \eqn{k}, the function returns \eqn{P(S_t = k \mid Y_{1:T})} for \code{\link{whole_series}},
#' \eqn{P(S_t = k \mid Y_{1:t})} for \code{\link{series_so_far}}, or \eqn{P(S_t = k \mid Y_{1:t-1})} for
#' \code{\link{earlier_rows}} (the initial state probability at \eqn{t = 1}).
#'
#' @param object A model fitted by \code{\link{laplace}} with \code{\link{hidden_markov_distrib}}.
#' @param given Result of \code{\link{whole_series}}, \code{\link{series_so_far}}, or \code{\link{earlier_rows}}.
#'
#' @return A data frame with one row per data row and one column per hidden state (`state[1]`, `state[2]`, ...).
#' @references
#' Baum, L. E., Petrie, T., Soules, G. and Weiss, N. (1970). A maximization technique occurring in the statistical analysis
#' of probabilistic functions of Markov chains. *The Annals of Mathematical Statistics*, 41(1), 164--171.
#' \doi{10.1214/aoms/1177697196}
#'
#' Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition.
#' *Proceedings of the IEEE*, 77(2), 257--286. \doi{10.1109/5.18626}
#'
#' Zucchini, W., MacDonald, I. L. and Langrock, R. (2016). Hidden Markov Models for Time Series: An Introduction Using R,
#' 2nd edition. Chapman and Hall/CRC. \doi{10.1201/b20790}
#' @seealso \code{\link{hidden_markov_distrib}}, \code{\link{transition_probabilities}}, \code{\link{whole_series}},
#'   \code{\link{series_so_far}}, \code{\link{earlier_rows}}
#' @examples
#' \dontrun{
#' yearly <- data.frame(count = as.numeric(discoveries))
#' m <- laplace_model(
#'   response = count,
#'   distrib = hidden_markov_distrib(distrib = poisson_distrib(), states = 2),
#'   formula = list(mu ~ 1)
#' )
#' f <- laplace(model = m, data = yearly, outer_criterion = NULL, seed = 1)
#' state_probabilities(object = f, given = series_so_far())
#' }
#' @export
state_probabilities <- function(object, given = whole_series()) {
  exact_arguments("state_probabilities")
  where <- "`state_probabilities()`"
  check_required(missing(object), "object", where)
  check_object(object, fit_class, "object", where, "laplace()")
  check_object(given, series_class, "given", where, "whole_series()")
  known <- c(whole_series = "whole_series", series_so_far = "rows_so_far", earlier_rows = "earlier_rows")
  row_probabilities(ask_fit(object, "state_probabilities", given = known[[given@name]], where = where)$state_probabilities, "state")
}

#' Use the whole series for state probabilities
#'
#' Builds a series specification that uses all responses in the series (smoothing) when passed to `given` of
#' \code{\link{state_probabilities}}.
#'
#' Computes the smoothed state probabilities \eqn{P(S_t = k \mid Y_{1:T})} given the full observed series \eqn{Y_{1:T}}
#' of length \eqn{T} (Zucchini, MacDonald and Langrock, 2016), where \eqn{S_t} is the hidden state at row \eqn{t}.
#'
#' @return A series specification of class `laplace_series`.
#' @references
#' Zucchini, W., MacDonald, I. L. and Langrock, R. (2016). Hidden Markov Models for Time Series: An Introduction Using R,
#' 2nd edition. Chapman and Hall/CRC. \doi{10.1201/b20790}
#' @seealso \code{\link{state_probabilities}}, \code{\link{series_so_far}}, \code{\link{earlier_rows}},
#'   \code{\link{hidden_markov_distrib}}
#' @examples
#' whole_series()
#' @export
whole_series <- function() {
  exact_arguments("whole_series")
  series_class(name = "whole_series", values = list())
}

#' Use responses up to the current row for state probabilities
#'
#' Builds a series specification that uses the responses up to and including each row (filtering) when passed to `given` of
#' \code{\link{state_probabilities}}.
#'
#' Computes the filtered state probabilities \eqn{P(S_t = k \mid Y_{1:t})} given the responses \eqn{Y_{1:t}} up to and
#' including row \eqn{t} (Zucchini, MacDonald and Langrock, 2016), where \eqn{S_t} is the hidden state at row \eqn{t}.
#'
#' @return A series specification of class `laplace_series`.
#' @references
#' Zucchini, W., MacDonald, I. L. and Langrock, R. (2016). Hidden Markov Models for Time Series: An Introduction Using R,
#' 2nd edition. Chapman and Hall/CRC. \doi{10.1201/b20790}
#' @seealso \code{\link{state_probabilities}}, \code{\link{whole_series}}, \code{\link{earlier_rows}},
#'   \code{\link{hidden_markov_distrib}}
#' @examples
#' series_so_far()
#' @export
series_so_far <- function() {
  exact_arguments("series_so_far")
  series_class(name = "series_so_far", values = list())
}

#' Use earlier responses for state probabilities
#'
#' Builds a series specification that uses only the responses strictly before each row, as in one-step-ahead forecasting,
#' when passed to `given` of \code{\link{state_probabilities}}.
#'
#' Computes the predicted state probabilities \eqn{P(S_t = k \mid Y_{1:t-1})} given the responses strictly before row
#' \eqn{t} (Zucchini, MacDonald and Langrock, 2016), where \eqn{S_t} is the hidden state at row \eqn{t}, and returns the
#' initial state distribution at \eqn{t = 1}.
#'
#' @return A series specification of class `laplace_series`.
#' @references
#' Zucchini, W., MacDonald, I. L. and Langrock, R. (2016). Hidden Markov Models for Time Series: An Introduction Using R,
#' 2nd edition. Chapman and Hall/CRC. \doi{10.1201/b20790}
#' @seealso \code{\link{state_probabilities}}, \code{\link{whole_series}}, \code{\link{series_so_far}},
#'   \code{\link{hidden_markov_distrib}}
#' @examples
#' earlier_rows()
#' @export
earlier_rows <- function() {
  exact_arguments("earlier_rows")
  series_class(name = "earlier_rows", values = list())
}

#' Transition probabilities between hidden states
#'
#' Gives the transition probability matrix between hidden states for a model fitted with
#' \code{\link{hidden_markov_distrib}}.
#'
#' Let \eqn{\eta_{jk}} be the equation value for `transition[j, k]` (\eqn{k \neq j}), with \eqn{\eta_{jj} = 0}.
#' The transition probability from state \eqn{j} to state \eqn{k} is
#' \deqn{\Gamma_{jk} = \frac{\exp(\eta_{jk})}{1 + \sum_{l \neq j} \exp(\eta_{jl})}}
#' (Baum et al., 1970; Rabiner, 1989; Zucchini, MacDonald and Langrock, 2016).
#' When the transition equations contain explanatory variables, the probabilities vary by row and `newdata` must be
#' supplied.
#'
#' @param object A model fitted by \code{\link{laplace}} with \code{\link{hidden_markov_distrib}}.
#' @param newdata Data frame or named list of columns with the same number of rows containing the variables that the
#'   model reads, or `NULL`, which is accepted only when transition probabilities are constant across rows. Missing values
#'   are refused.
#'
#' @return When `newdata` is `NULL`, a square matrix with rows for the state at the current row, columns for the state at
#'   the next row, and rows that sum to `1`. When `newdata` is supplied, a three-dimensional array of such matrices whose
#'   slice `[, , i]` gives the matrix for row `i` of `newdata`.
#' @references
#' Baum, L. E., Petrie, T., Soules, G. and Weiss, N. (1970). A maximization technique occurring in the statistical analysis
#' of probabilistic functions of Markov chains. *The Annals of Mathematical Statistics*, 41(1), 164--171.
#' \doi{10.1214/aoms/1177697196}
#'
#' Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition.
#' *Proceedings of the IEEE*, 77(2), 257--286. \doi{10.1109/5.18626}
#'
#' Zucchini, W., MacDonald, I. L. and Langrock, R. (2016). Hidden Markov Models for Time Series: An Introduction Using R,
#' 2nd edition. Chapman and Hall/CRC. \doi{10.1201/b20790}
#' @seealso \code{\link{hidden_markov_distrib}}, \code{\link{state_probabilities}}, \code{\link{predict.laplace_fit}},
#'   \code{\link{laplace}}
#' @examples
#' \dontrun{
#' yearly <- data.frame(count = as.numeric(discoveries))
#' m <- laplace_model(
#'   response = count,
#'   distrib = hidden_markov_distrib(distrib = poisson_distrib(), states = 2),
#'   formula = list(mu ~ 1)
#' )
#' f <- laplace(model = m, data = yearly, outer_criterion = NULL, seed = 1)
#' transition_probabilities(object = f)
#' }
#' @export
transition_probabilities <- function(object, newdata = NULL) {
  exact_arguments("transition_probabilities")
  where <- "`transition_probabilities()`"
  check_required(missing(object), "object", where)
  check_object(object, fit_class, "object", where, "laplace()")
  if (is.null(newdata)) {
    if (has_varying_transitions(object)) {
      stop_laplace(
        "missing_argument", "the probabilities of moving between the states change from row to row.",
        "Give the rows as `newdata`.", where, "newdata"
      )
    }
    return(transitions_of(object, list(columns = list(row = 0)), where)[, , 1L])
  }
  made <- new_rows(object@data$learned, newdata, where)
  if (length(made$columns) == 0L) made$columns <- list(row = double(made$rows))
  made$matrices <- object@data$matrices
  transitions_of(object, made, where)
}

has_varying_transitions <- function(f) {
  any(vapply(
    f@data$model@equations,
    function(eq) {
      without_index(eq@parameter) == "transition" && (length(eq@terms) > 0L || length(setdiff(eq@columns, "(Intercept)")) > 0L)
    },
    TRUE
  ))
}

# An array: the state at a row, the state at the next one, the rows.
transitions_of <- function(f, data, where) {
  t <- ask_fit(f, "transition_probabilities", data = data, where = where)$transition_probabilities
  t <- as.matrix(t[startsWith(names(t), "transition[")])
  k <- as.integer(round(sqrt(ncol(t))))
  states <- paste0("state[", seq_len(k), "]")
  aperm(array(t(t), c(k, k, nrow(t)), list(to = states, from = states, NULL)), c(2L, 1L, 3L))
}

row_probabilities <- function(table, what) {
  names(table) <- sub(paste0("^", what, "_probability"), what, names(table))
  table$row <- NULL
  table
}
