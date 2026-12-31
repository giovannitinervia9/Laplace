#' Hyperparameters that depend on explanatory variables
#'
#' Gives the values of the hyperparameters of random effects that have an equation, such as a standard deviation that is not
#' the same in two groups of patients, for each level of the grouping variable or for each row of new data.
#'
#' In `random(1 | patient, subformulas = list(sigma ~ 1 + treated))`, the standard deviation of the effect of patient
#' \eqn{g} is \eqn{\sigma_g = \exp(\alpha_0 + \alpha_1 w_g)}, where \eqn{w_g} is 1 for a treated patient and 0 for the
#' others, and \eqn{\alpha_0} and \eqn{\alpha_1} are the coefficients that \code{\link{summary.laplace_fit}} and
#' \code{\link{coef.laplace_fit}} show. This function gives \eqn{\sigma_g}.
#'
#' The standard error is that of the delta method. The interval is a Wald interval on the scale of the link, transformed back.
#'
#' With three or more correlated effects for each level, the table also has their correlations, because the equation of one
#' number of the correlation matrix can change several correlations.
#'
#' @param object A model fitted by \code{\link{laplace}} with an equation for at least one hyperparameter of its random
#'   effects. Other models are refused.
#' @param newdata Data frame with the explanatory variables of these equations, or `NULL`. The default is `NULL`, which gives
#'   a row for each level of the grouping variable in the fit. Missing values are refused.
#' @param level Probability level of the confidence intervals, strictly between `0` and `1`.
#'
#' @return A data frame with the column `name`, such as `"mu:random(1 | patient):sigma"`; the column `level` with the
#'   level of the grouping variable, or with `newdata` one column for each explanatory variable; and the columns `estimate`,
#'   `se`, `lower`, `upper` and `state`. The state is `"estimated"`, `"held"`, or `"boundary"`. A `"boundary"` value lies
#'   at the end of its domain, such as a standard deviation that goes to 0, and has no standard error and no interval.
#' @seealso \code{\link{random}}, \code{\link{joint_random}}, \code{\link{summary.laplace_fit}},
#'   \code{\link{random_effects}}
#' @examples
#' \dontrun{
#' d <- transform(ChickWeight, high_protein = Diet %in% c("3", "4"))
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gamma1_distrib(),
#'   formula = list(
#'     mu ~ 1 + Time * high_protein + random(0 + Time | Chick, subformulas = list(sigma ~ 1 + high_protein))
#'   )
#' )
#' f <- laplace(model = m, data = d)
#' hyperparameter_values(object = f, newdata = data.frame(high_protein = c(FALSE, TRUE)))
#' }
#' @export
hyperparameter_values <- function(object, newdata = NULL, level = 0.95) {
  exact_arguments("hyperparameter_values")
  where <- "`hyperparameter_values()`"
  check_required(missing(object), "object", where)
  check_object(object, fit_class, "object", where, "laplace()")
  check_number(level, "level", where, lower = 0, upper = 1, closed = FALSE)
  known <- do.call(rbind, object@names$hyper_names)
  equations <- unique(known$path[known$equation])
  if (length(equations) == 0L) {
    stop_laplace(
      "not_applicable", "no hyperparameter of the fit has an equation.", "`summary()` shows their estimates.", where, "object"
    )
  }
  if (is.null(newdata)) {
    t <- ask_fit(object, "hyper_values", level = level, where = where)$hyper_values
    at <- data.frame(level = t$level)
  } else {
    columns <- unique(unlist(lapply(object@data$linear[equations], function(l) unname(l$columns))))
    made <- new_rows(object@data$learned, newdata, where, columns)
    made$matrices <- object@data$matrices
    if (length(made$columns) == 0L) made$columns <- list(row = double(made$rows))
    t <- ask_fit(object, "hyper_values_of_data", level = level, data = made, where = where)$hyper_values
    read <- unique(unlist(lapply(columns, function(column) c(object@data$learned$recipes[[column]]$variables, column))))
    read <- intersect(read, names(newdata))
    at <- as.data.frame(newdata[read], optional = TRUE)[t$row, , drop = FALSE]
  }
  name <- names_of_values(t, object@names)
  use <- !is.na(name)
  out <- data.frame(
    name = name, at, estimate = t$estimate, se = t$standard_error, lower = t$lower, upper = t$upper,
    state = sub("given_boundary", "boundary", t$state, fixed = TRUE), check.names = FALSE
  )[use, ]
  rownames(out) <- NULL
  out
}

# The names in R of the rows of `hyper_values`. The correlations of a matrix are numbered as the pairs of R; NA for the number of
# the library that stands for them, which the table has too.
names_of_values <- function(t, book) {
  out <- rep(NA_character_, nrow(t))
  own <- t$quantity == "hyperparameter"
  of_matrix <- grepl("^(correlation|covariance)\\[[0-9]+\\]$", t$name)
  plain <- which(own & !of_matrix)
  rows <- data.frame(equation = t$equation, term = t$term, part = t$part, name = t$name, state = "")
  out[plain] <- hyperparameter_paths(rows[plain, ], book)$path
  key <- term_key(t$equation, t$term)
  for (owner in unique(key[!own])) {
    all <- book$hyper_names[[t$term[match(owner, key)]]]$path
    for (kind in unique(t$quantity[key == owner & !own])) {
      at <- which(key == owner & t$quantity == kind)
      of <- if (kind == "correlation") grep(":(cor|covariance)\\[[^]]*, ", all, value = TRUE) else grep(":covariance\\[[^],]*\\]$", all, value = TRUE)
      if (any(grepl(":cor[", all, fixed = TRUE)) && kind == "correlation") of <- grep(":cor[", all, fixed = TRUE, value = TRUE)
      of <- sub(":covariance[", if (kind == "correlation") ":cor[" else ":sd[", of, fixed = TRUE)
      if (kind == "correlation" && !any(grepl(":cor[lag ", of, fixed = TRUE))) {
        # a graph has no name for the pairs without an edge
        pairs <- effect_pairs(t$term[match(owner, key)], book)
        path <- pairs$path[match(t$name[at], pairs$library)]
        out[at] <- ifelse(path %in% of, path, NA_character_)
      } else {
        out[at] <- of[match(t$name[at], unique(t$name[at]))]
      }
    }
  }
  out
}
