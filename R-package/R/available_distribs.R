#' Distribs that a model can use
#'
#' Lists the response distribs of the package and, when the compiled library is available, the forms in which each
#' distrib can be fitted.
#' A model whose form is not compiled can be built with \code{\link{laplace_model}}, but \code{\link{check_model}}
#' reports that the form is not compiled and \code{\link{laplace}} cannot fit it.
#'
#' | Form | Model |
#' | --- | --- |
#' | `plain` | the distrib as it is |
#' | `smooth of another parameter` | with `s(predictor_of(...))` |
#' | `transformed response` | with [box_cox_response()] or [yeo_johnson_response()] |
#' | `gas` | with `gas()` |
#' | `censored` | [right_censored_response()] (`left_`, `interval_`), or [exact_response()] with `entry` or `exit` |
#' | `truncated`, `inflated`, `adjusted` | with [truncated_distrib()], [inflated_distrib()], or [adjusted_distrib()] |
#' | `inflated at k points`, `adjusted at k points` | the same with `k` points in `at` |
#' | `mixture of k` | with [mixture_distrib()], a component for each row (`k` components) |
#' | `mixture of k by group` | with [mixture_distrib()], a component for each group (`k` components) |
#' | `hidden Markov chain of k` | with [hidden_markov_distrib()] (`k` states) |
#' | `break-points by group` | with `seg()`, `jump()` or `jseg()` and a random effect in the equation of a break-point |
#' | `correlation`, `covariance` | a distrib of several responses with an unstructured correlation or covariance matrix |
#' | `ar1 correlation`, `factor covariance`, and so on | the same with [ar1_matrix()], [factor_matrix()], and so on |
#'
#' @return A data frame sorted by `distrib`, with one row for each distrib. The column `distrib` holds the base name
#'   before `_distrib()`. The column `response` is `"continuous"` or `"discrete"`. The column `parameters` lists the
#'   parameter names separated by commas. The column `compiled` lists the compiled CPU forms separated by commas, or
#'   `""` when no form is compiled. When the compiled library cannot be found, the `compiled` column is omitted and a
#'   message is shown.
#' @seealso \code{\link{compile_distrib}}, \code{\link{load_distribs}}, \code{\link{laplace_model}},
#'   \code{\link{laplace}}, \code{\link{gaussian1_distrib}}
#' @examples
#' available_distribs()
#' @export
available_distribs <- function() {
  parameters <- lapply(univariate_laws, function(l) names(l$parameters))
  discrete <- vapply(univariate_laws, function(l) l$discrete, TRUE)
  out <- rbind(
    data.frame(
      distrib = names(univariate_laws),
      response = ifelse(discrete, "discrete", "continuous"),
      parameters = vapply(parameters, paste, "", collapse = ", ")
    ),
    data.frame(
      distrib = c("dirichlet", "multinomial", "mvgaussian1", "mvgaussian2", "mvpowerexp1", "mvpowerexp2",
                  "mvstudent_t1", "mvstudent_t2", "ordinal"),
      response = c("continuous", "discrete", rep("continuous", 6L), "discrete"),
      parameters = c("mu, phi", "mu", "mu, sd, correlation", "mu, precision", "mu, scale, correlation, beta",
                     "mu, precision, beta", "mu, scale, correlation, nu", "mu, precision, nu", "mu")
    )
  )
  out <- out[order(out$distrib, method = "radix"), ]
  rownames(out) <- NULL
  # the start of the library loads the distribs in files of their own
  forms <- tryCatch({
    need_library()
    if (!isTRUE(library_state$started)) start_library(1L)
    library_catalogue()$forms
  }, laplace_error_library_not_found = function(e) {
    message("The column `compiled` is left out: ", e$sentence)
    NULL
  })
  if (!is.null(forms)) {
    forms <- forms[forms$cpu == 1, ]
    # the library writes with the inverse a law whose zeros are there; here it is a matrix of the law with a correlation
    inverse <- endsWith(forms$unit, "-scaledinversegraph")
    of_library <- forms$law
    forms$law[inverse] <- sub("2$", "", forms$law[inverse])
    laws <- ifelse(forms$law %in% names(library_law_names), library_law_names[forms$law], forms$law)
    forms <- vapply(seq_len(nrow(forms)), function(i) name_of_form(of_library[i], forms$form[i], forms$unit[i]), "")
    forms <- split(forms, factor(laws, levels = out$distrib))
    out$compiled <- vapply(forms, function(f) paste(union(intersect("plain", f), f), collapse = ", "), "", USE.NAMES = FALSE)
  }
  out
}

# The names that are not the same in the library.
library_law_names <- c(
  mvgaussian = "mvgaussian1", mvstudent = "mvstudent_t1", mvstudent2 = "mvstudent_t2", mvpowerexp = "mvpowerexp1"
)

# A form in the words of the package. `unit` is `<law>-<kind>`, empty for a form that has no unit of its own.
name_of_form <- function(law, form, unit) {
  if (!nzchar(unit)) {
    return(form)
  }
  kind <- substring(unit, nchar(law) + 2L)
  count <- sub("^[a-z]*", "", kind)
  switch(
    if (kind == "scaledar1") kind else sub("[0-9]+$", "", kind),
    smooth = "smooth of another parameter",
    response = "transformed response",
    recursion = "gas",
    windowed = "censored",
    breakpoint = "break-points by group",
    inflated = ,
    adjusted = if (nzchar(count)) paste(sub("[0-9]+$", "", kind), "at", count, "points") else kind,
    mixture = paste("mixture of", count),
    latent = paste("mixture of", count, "by group"),
    regime = paste("hidden Markov chain of", count),
    scaled = "correlation",
    unstructured = "covariance",
    scaledar1 = "ar1 correlation",
    scaledcompound = "compound symmetry correlation",
    scaledgraph = "graph correlation",
    scaledinversegraph = "graph correlation with zeros in the inverse",
    scaledtoeplitz = "toeplitz correlation",
    diagonal = "diagonal covariance",
    factor = "factor covariance",
    scaledidentity = "scaled identity covariance",
    kind
  )
}
