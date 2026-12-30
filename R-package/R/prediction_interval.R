#' Prediction interval for a new response
#'
#' Builds a prediction interval specification for `interval` of \code{\link{predict.laplace_fit}}, alone or in a list with
#' \code{\link{confidence_interval}}.
#' It predicts where a new response falls at the explanatory variables of a row, whereas \code{\link{confidence_interval}}
#' estimates where a parameter or a mean lies.
#'
#' Let \eqn{F(q \mid \theta)} be the distribution function of the response in a row with parameters \eqn{\theta}. The end of
#' the interval at probability \eqn{p} is the smallest value \eqn{q} such that
#' \deqn{E\{F(q \mid \theta)\} \ge p,}
#' for \eqn{p = (1 - \mathrm{level})/2} and \eqn{p = (1 + \mathrm{level})/2}.
#' The expectation \eqn{E} is taken over a Gaussian distribution for the values of the model equations on the link scale.
#' The mean vector of this distribution is the vector of estimates, and its covariance matrix is the covariance matrix of
#' those estimates.
#' The interval therefore includes both the variation of the response and the uncertainty of the parameter estimates.
#' An interval between two quantiles from \code{\link{quantile_values}} omits the uncertainty of the estimates, so it is
#' shorter.
#' For a Gaussian response with known standard deviation \eqn{\sigma}, estimated mean \eqn{\hat{\mu}}, and standard error
#' \eqn{\mathrm{se}(\hat{\mu})}, the interval is \eqn{\hat{\mu} \pm z\, \sqrt{\sigma^2 + \mathrm{se}(\hat{\mu})^2}}, where
#' \eqn{z} is the standard normal quantile at probability \eqn{(1 + \mathrm{level})/2}.
#'
#' For a discrete response, the ends are values that the response can take, and the probability inside the interval is at
#' least `level`.
#' When `interval` is a list that contains \code{\link{confidence_interval}}, `prediction_interval()` uses the covariance
#' matrix of that \code{\link{confidence_interval}}.
#' When `prediction_interval()` is passed alone, it uses \code{\link{full_covariance}}.
#' With \code{\link{estimated_effects}}, the new response belongs to a group observed in the fit data.
#' With \code{\link{zero_effects}}, it belongs to a group whose random effects are `0`.
#' Neither interval counts the variation between groups.
#' \code{\link{predict.laplace_fit}} refuses `prediction_interval()` with \code{\link{averaged_effects}}, with
#' \code{\link{box_cox_response}} or \code{\link{yeo_johnson_response}}, and for a response of more than one number.
#' For any row where the interval cannot be computed accurately, its ends are `NaN` and a warning gives the reason.
#'
#' @param level A finite number strictly between `0` and `1` for the probability that the interval contains the new response.
#'   The default is `0.95`.
#'
#' @return A `laplace_interval` specification. With it, \code{\link{predict.laplace_fit}} adds `response.lower` and
#'   `response.upper` as the last two columns, with one interval for each row.
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{confidence_interval}}, \code{\link{quantile_values}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = waiting,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + eruptions)
#' )
#' f <- laplace(model = m, data = faithful)
#' predict(
#'   object = f,
#'   newdata = data.frame(eruptions = c(2, 4)),
#'   interval = prediction_interval(level = 0.9)
#' )
#' predict(
#'   object = f,
#'   newdata = data.frame(eruptions = c(2, 4)),
#'   interval = list(confidence_interval(level = 0.9), prediction_interval(level = 0.9))
#' )
#' }
#' @export
prediction_interval <- function(level = 0.95) {
  exact_arguments("prediction_interval")
  level <- check_number(level, "level", "`prediction_interval()`", lower = 0, upper = 1, closed = FALSE)
  interval_class(name = "prediction_interval", values = list(level = level))
}

# The intervals of `predict()` by their name, at most one of each kind.
check_intervals <- function(interval, effects, object, where) {
  if (is.null(interval)) return(list())
  if (!is.list(interval) || S7::S7_inherits(interval)) interval <- list(interval)
  for (one in interval) check_object(one, interval_class, "interval", where, "confidence_interval()` or `prediction_interval()")
  names(interval) <- vapply(interval, function(one) one@name, "")
  if (anyDuplicated(names(interval))) {
    stop_laplace("invalid_value", paste0("`interval` has two `", names(interval)[anyDuplicated(names(interval))], "()`."), where = where, argument = "interval")
  }
  if (!is.null(interval$prediction_interval)) {
    if (effects@name == "averaged_effects") {
      stop_laplace(
        "not_available", "`averaged_effects()` has no `prediction_interval()` in this version of the package.",
        "Use `estimated_effects()` or `zero_effects()`.", where, "interval"
      )
    }
    if (object@data$model@response@name %in% transformed_responses) {
      stop_laplace("not_available", paste0("a model with `", object@data$model@response@name, "()` has no `prediction_interval()` in this version of the package."), where = where, argument = "interval")
    }
    if (is_vector_distrib(object@data$model@distrib)) {
      stop_laplace("invalid_value", "`prediction_interval()` is for a response that is one number.", where = where, argument = "interval")
    }
  }
  interval
}

predictive_quantiles <- function(interval) {
  if (is.null(interval)) return(NULL)
  lapply(c(1 - interval@values$level, 1 + interval@values$level) / 2, function(p) list(kind = "predictive_quantile", probability = p))
}

# The ends of the prediction interval, and why a row has none.
prediction_columns <- function(table, where) {
  ends <- table[startsWith(names(table), "predictive_quantile(")]
  at <- as.numeric(gsub("^predictive_quantile\\(|\\)$", "", names(ends)))
  ends <- stats::setNames(ends[order(at)], c("response.lower", "response.upper"))
  lost <- is.na(ends[[1L]]) | is.na(ends[[2L]])
  if (any(lost)) {
    why <- setdiff(table$no_error_because[lost], "")
    warning(warningCondition(
      paste0(where, ": no prediction interval for ", counted(sum(lost), "row"), if (length(why) > 0L) paste0(": ", plain_words(why[1L])), "."),
      class = c("laplace_warning_no_interval", "laplace_warning"), call = NULL
    ))
  }
  ends
}
