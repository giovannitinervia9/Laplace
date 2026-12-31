#' Values of the hyperparameters of random effects
#'
#' Gives the values of the hyperparameters of random effects, such as standard deviations and correlations, on their natural
#' scale. A hyperparameter that has an equation, such as a standard deviation that is not the same in two groups of patients,
#' has a value for each level of the grouping variable or for each row of new data.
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
#' @param object A model fitted by \code{\link{laplace}}. Models without a `random()` term are refused.
#' @param newdata Data frame with the explanatory variables of these equations, or `NULL`. The default is `NULL`, which gives
#'   a row for each level of the grouping variable in the fit. Missing values are refused, and so is `newdata` when no
#'   hyperparameter has an equation.
#' @param level Probability level of the confidence intervals, strictly between `0` and `1`.
#'
#' @return A data frame with the column `name`, such as `"mu:random(1 | patient):sigma"`; the column `level` with the
#'   level of the grouping variable, or with `newdata` one column for each explanatory variable; and the columns `estimate`,
#'   `se`, `lower`, `upper` and `state`. A hyperparameter without an equation has one row, with `NA` in the column `level` or
#'   in those of the explanatory variables. The state is `"estimated"`, `"held"`, or `"boundary"`. A `"boundary"` value lies
#'   at the end of its domain, such as a standard deviation that goes to 0, and has no standard error and no interval.
#'   Printed output has the hyperparameters without an equation in one table, and a table for each of the others with its
#'   first 10 rows and the number of those left out.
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
  constant <- constant_hyperparameters(object, level)
  if (length(equations) == 0L && nrow(constant) == 0L) {
    stop_laplace("not_applicable", "the model has no `random()` term.", where = where)
  }
  title <- paste0("Hyperparameters of the random effects, ", format(100 * level), "% Wald intervals")
  if (length(equations) == 0L && is.null(newdata)) {
    rownames(constant) <- NULL
    return(printed_table(data.frame(constant["name"], level = NA_character_, constant[-1L]), title))
  }
  if (length(equations) == 0L) {
    stop_laplace(
      "not_applicable", "no hyperparameter of the fit has an equation.", "Leave `newdata` out.", where, "newdata"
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
  # a matrix with an equation has all its correlations in `out`
  matrices <- unique(sub(":cor(\\[.*)?$", ":cor", grep(":cor(\\[.*)?$", out$name, value = TRUE)))
  constant <- constant[!(constant$name %in% out$name | sub(":cor(\\[.*)?$", ":cor", constant$name) %in% matrices), ]
  constant[names(at)] <- lapply(at, function(column) rep(column[NA_integer_], nrow(constant)))
  out <- rbind(out, constant[names(out)])
  # the numbers of the terms, then those of the blocks
  out <- out[order(!grepl(":random(", out$name, fixed = TRUE), match(out$name, known$path)), ]
  rownames(out) <- NULL
  printed_table(out, title)
}

# The hyperparameters of the random effects that are the same at every level.
constant_hyperparameters <- function(f, level) {
  joint <- vapply(Filter(function(b) b$kind == "random", f@data$model@blocks), function(b) b$block, "")
  h <- hyper_with_ends(fit_values(f)$hyper, f, level, convergence(f)@state)
  h <- with_sd_and_cor(h, f, level)
  of_effects <- grepl(":random(", h$name, fixed = TRUE) | sub(":.*$", "", h$name) %in% joint
  h <- h[of_effects & !grepl(":covariance[", h$name, fixed = TRUE), ]
  h[c("name", "estimate", "se", "lower", "upper", "state")]
}

# The names in R of the rows of `hyper_values`. The correlations of a matrix are numbered as the pairs of R; NA for the number of
# the library that stands for them, which the table has too.
names_of_values <- function(t, book) {
  out <- rep(NA_character_, nrow(t))
  own <- t$quantity == "hyperparameter"
  of_matrix <- grepl("^((precision_)?correlation|covariance)\\[[0-9]+\\]$", t$name)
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
        out[at] <- ifelse(path %in% of | any(grepl(":precision_correlation", all, fixed = TRUE)), path, NA_character_)
      } else {
        out[at] <- of[match(t$name[at], unique(t$name[at]))]
      }
    }
  }
  out
}
