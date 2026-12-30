#' Gaussian copula
#'
#' Builds a Gaussian copula, which joins marginal distribs of one variable each into a joint law.
#' In \code{\link{laplace_model}}, it joins the distribs of several responses `c(y1, y2)`, and in
#' \code{\link{joint_random}}, it joins the laws of random effects in a block.
#'
#' For \eqn{d} continuous margins with cumulative distribution functions \eqn{F_k(\cdot; \theta_k)}, densities
#' \eqn{f_k(\cdot; \theta_k)}, normal scores \eqn{z_k = \Phi^{-1}\bigl(F_k(y_k; \theta_k)\bigr)} (where \eqn{\Phi} is
#' the standard normal cumulative distribution function), and correlation matrix \eqn{R}, the Gaussian copula joins
#' the margins into a joint law (Sklar, 1959; Song, 2000) with log-density
#' \deqn{\ell(y; \theta_1, \dots, \theta_d, R) = \log \mathcal{N}_d(z; 0, R) +
#'   \sum_{k = 1}^d \biggl[\log f_k(y_k; \theta_k) + \frac{z_k^2}{2} + \frac{\log(2\pi)}{2}\biggr],}
#' where \eqn{\mathcal{N}_d(z; 0, R)} is the zero-mean multivariate normal density with covariance \eqn{R}.
#' For a discrete or censored component \eqn{k \in e} with event \eqn{a_k < Y_k \le b_k} (for a count \eqn{y_k},
#' \eqn{a_k = y_k - 1} and \eqn{b_k = y_k}; for a Bernoulli margin with mean \eqn{p_k}, threshold
#' \eqn{z_k = \Phi^{-1}(1 - p_k)} gives \eqn{X_k \le z_k} for \eqn{y_k = 0} and \eqn{X_k > z_k} for \eqn{y_k = 1}),
#' the likelihood multiplies the density of the observed continuous components \eqn{o} by the multivariate normal
#' rectangle probability \eqn{P\bigl(z_{a,k} < X_k \le z_{b,k} \text{ for } k \in e \mid X_o = z_o\bigr)} for
#' \eqn{X \sim \mathcal{N}_d(0, R)}, where \eqn{z_{a,k} = \Phi^{-1}\bigl(F_k(a_k; \theta_k)\bigr)} and
#' \eqn{z_{b,k} = \Phi^{-1}\bigl(F_k(b_k; \theta_k)\bigr)} (Song, Li and Yuan, 2009; Genz, 1992).
#' At most three responses may be discrete or censored.
#' The correlation parameters are named `cor[a, b]` for two responses `a` and `b`, `cor`, `cor[lag k]`, or `precision_correlation[a, b]`, as determined
#' by `correlation`.
#'
#' When the copula models several responses in \code{\link{laplace_model}}, the response `c(y1, y2)` is a matrix with
#' one row per observation and one column per response variable.
#' Every parameter of a margin has the name of its response in brackets, such as `mu[y1]` or `phi[y2]`, and its
#' equation is in `formula` of \code{\link{laplace_model}}.
#' In `formula`, `mu ~ 1 + x` sets the equation of every margin that has a `mu`, each with its own coefficients.
#' The correlation parameters of the copula cannot appear in `formula` and receive their equations in `subformulas`.
#' In \code{\link{joint_random}}, `margins` is omitted because the laws of the `random()` terms are the margins.
#'
#' @param margins List of univariate distribs, in the order of the responses, or `NULL`. Use `NULL` inside
#'   \code{\link{joint_random}}, where the margins are the laws of the terms; in \code{\link{laplace_model}}, there must
#'   be one margin for each response, in the same order. A margin cannot be a copula, a distrib for several responses or
#'   categories, or one built by \code{\link{inflated_distrib}}, \code{\link{adjusted_distrib}},
#'   \code{\link{mixture_distrib}}, or \code{\link{hidden_markov_distrib}}, and distribs with `size` such as
#'   \code{\link{binomial_distrib}} are refused when fitting.
#' @param correlation Correlation structure built by \code{\link{unstructured_matrix}}, \code{\link{ar1_matrix}},
#'   \code{\link{compound_symmetry_matrix}}, \code{\link{toeplitz_matrix}}, or \code{\link{graph_matrix}}.
#'   \code{\link{graph_matrix}} is refused inside \code{\link{joint_random}}.
#' @param subformulas List of two-sided formulas for the correlation parameters of the copula, such as
#'   `list(cor ~ 1 + x)`, or `NULL`. With `NULL`, each correlation parameter has an intercept only. A formula
#'   outside a list, or a left side that is not a correlation parameter of the copula, is refused by
#'   \code{\link{laplace_model}}.
#'
#' @return A Gaussian copula for \code{\link{laplace_model}} or \code{\link{joint_random}}.
#' @references
#' Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges. *Publications de l'Institut de Statistique
#' de l'Université de Paris*, 8, 229--231.
#'
#' Song, P. X.-K. (2000). Multivariate dispersion models generated from Gaussian copula. *Scandinavian Journal of
#' Statistics*, 27(2), 305--320. \doi{10.1111/1467-9469.00191}
#'
#' Song, P. X.-K., Li, M. and Yuan, Y. (2009). Joint regression analysis of correlated data using Gaussian copulas.
#' *Biometrics*, 65(1), 60--68. \doi{10.1111/j.1541-0420.2008.01058.x}
#'
#' Genz, A. (1992). Numerical computation of multivariate normal probabilities. *Journal of Computational and
#' Graphical Statistics*, 1(2), 141--149. \doi{10.1080/10618600.1992.10477010}
#' @seealso \code{\link{student_t_copula}}, \code{\link{mvgaussian1_distrib}}, \code{\link{joint_random}},
#'   \code{\link{laplace_model}}, \code{\link{unstructured_matrix}}
#' @examples
#' gaussian_copula()
#' gaussian_copula(
#'   margins = list(gaussian1_distrib(), gamma1_distrib()),
#'   subformulas = list(cor ~ 1 + x)
#' )
#' @export
gaussian_copula <- function(margins = NULL, correlation = unstructured_matrix(), subformulas = NULL) {
  exact_arguments("gaussian_copula")
  make_copula("gaussian_copula", margins, correlation, NULL, subformulas)
}

#' Student t copula
#'
#' Builds a Student t copula, which joins continuous marginal distribs of one variable each into a joint law with
#' degrees of freedom `nu`.
#' In \code{\link{laplace_model}}, it joins the distribs of several responses `c(y1, y2)`, and in
#' \code{\link{joint_random}}, it joins the laws of random effects in a block.
#'
#' With Student scores \eqn{z_k = T_\nu^{-1}\bigl(F_k(y_k; \theta_k)\bigr)}, where \eqn{T_\nu} and \eqn{t_\nu} are
#' the cumulative distribution function and density of the standard Student t distribution with \eqn{\nu > 0} degrees
#' of freedom, and \eqn{t_d(\cdot; R, \nu)} is the \eqn{d}-variate Student t density with location \eqn{0} and scale
#' matrix \eqn{R}, the Student t copula joins continuous margins into a joint law (Sklar, 1959; Demarta and McNeil,
#' 2005) with log-density
#' \deqn{\ell(y; \theta_1, \dots, \theta_d, R, \nu) = \log t_d(z; R, \nu) +
#'   \sum_{k = 1}^d \bigl[\log f_k(y_k; \theta_k) - \log t_\nu(z_k)\bigr].}
#' Smaller \eqn{\nu} gives stronger symmetric dependence in both tails; as \eqn{\nu \to \infty} the copula converges
#' to \code{\link{gaussian_copula}}, so \eqn{\log \nu} can drift upward without bound when the data do not show heavy
#' tails (hold `nu` or use `gaussian_copula()`).
#' The correlation parameters are named `cor[a, b]` for two responses `a` and `b`, `cor`, `cor[lag k]`, or `precision_correlation[a, b]`, as determined
#' by `correlation`.
#'
#' When the copula models several responses in \code{\link{laplace_model}}, the response `c(y1, y2)` is a matrix with
#' one row per observation and one column per response variable.
#' Every parameter of a margin has the name of its response in brackets, such as `mu[y1]` or `phi[y2]`, and its
#' equation is in `formula` of \code{\link{laplace_model}}.
#' In `formula`, `mu ~ 1 + x` sets the equation of every margin that has a `mu`, each with its own coefficients.
#' The correlation parameters and the degrees of freedom `nu` in \eqn{(0, \infty)} cannot appear in `formula` and
#' receive their equations in `subformulas`.
#' The default link for `nu` is \code{\link{log_link}}, and `nu` can be held at a fixed value with
#' \code{\link{fixed_distrib}} for a response or with `hyper` in \code{\link{joint_random}}.
#' In \code{\link{joint_random}}, `margins` is omitted because the laws of the `random()` terms are the margins.
#'
#' @param margins List of continuous univariate distribs, in the order of the responses, or `NULL`. Use `NULL` inside
#'   \code{\link{joint_random}}, where the margins are the laws of the terms; in \code{\link{laplace_model}}, there must
#'   be one margin for each response, in the same order. A margin cannot be a copula, a distrib for several responses or
#'   categories, or one built by \code{\link{inflated_distrib}}, \code{\link{adjusted_distrib}},
#'   \code{\link{mixture_distrib}}, or \code{\link{hidden_markov_distrib}}, and discrete margins or distribs with `size`
#'   are not supported when fitting.
#' @param correlation Correlation structure built by \code{\link{unstructured_matrix}}, \code{\link{ar1_matrix}},
#'   \code{\link{compound_symmetry_matrix}}, \code{\link{toeplitz_matrix}}, or \code{\link{graph_matrix}}.
#'   \code{\link{graph_matrix}} is refused inside \code{\link{joint_random}}.
#' @param link_nu Link for the degrees of freedom `nu` in \eqn{(0, \infty)}. Inside \code{\link{joint_random}}, any link
#'   other than \code{\link{log_link}} is refused when fitting.
#' @param subformulas List of two-sided formulas for the correlation parameters and `nu`, such as
#'   `list(cor ~ 1 + x)`, or `NULL`. With `NULL`, each parameter of the copula has an intercept only. A formula
#'   outside a list, or a left side that is not a parameter of the copula, is refused by \code{\link{laplace_model}}.
#'
#' @return A Student t copula for \code{\link{laplace_model}} or \code{\link{joint_random}}.
#' @references
#' Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges. *Publications de l'Institut de Statistique
#' de l'Université de Paris*, 8, 229--231.
#'
#' Demarta, S. and McNeil, A. J. (2005). The t copula and related copulas. *International Statistical Review*, 73(1),
#' 111--129. \doi{10.1111/j.1751-5823.2005.tb00254.x}
#' @seealso \code{\link{gaussian_copula}}, \code{\link{mvstudent_t1_distrib}}, \code{\link{joint_random}},
#'   \code{\link{fixed_distrib}}, \code{\link{laplace_model}}
#' @examples
#' student_t_copula()
#' student_t_copula(correlation = ar1_matrix(), link_nu = bounded_link(lower = 2))
#' @export
student_t_copula <- function(
    margins = NULL,
    correlation = unstructured_matrix(),
    link_nu = log_link(),
    subformulas = NULL) {
  exact_arguments("student_t_copula")
  make_copula("student_t_copula", margins, correlation, link_nu, subformulas)
}

make_copula <- function(name, margins, correlation, link_nu, subformulas) {
  where <- paste0("`", name, "()`")
  check_margins(margins, where)
  correlation <- check_structure(correlation, "correlation", where)
  vals <- c(if (!is.null(margins)) list(margins = margins), list(correlation = correlation))
  if (!is.null(link_nu)) {
    check_object(link_nu, link_class, "link_nu", where, "log_link()")
    vals$link_nu <- link_nu
  }
  sf <- check_subformula_list(subformulas, "list(cor ~ 1 + x)", where)
  copula_class(name = name, values = vals, subformulas = sf, held = numeric(0))
}

copula_text <- function(copula) {
  margins <- copula@values$margins
  parts <- c(
    if (!is.null(margins)) {
      paste0("margins = list(", paste(vapply(margins, function(d) base_law(d)@name, character(1)), collapse = ", "), ")")
    },
    paste0("correlation = ", call_text(copula@values$correlation))
  )
  held <- if (length(copula@held) > 0L) paste0(", ", named_numbers(copula@held)) else ""
  paste0(copula@name, "(", paste(parts, collapse = ", "), ")", held)
}

check_margins <- function(margins, where) {
  if (is.null(margins)) {
    return(invisible(NULL))
  }
  refuse <- function(code, sentence) stop_laplace(code, sentence, where = where, argument = "margins")
  if (!is.list(margins)) {
    refuse("invalid_value", "`margins` must be a list of distribs, `list(gaussian1_distrib(), gamma1_distrib())`.")
  }
  if (length(margins) < 2L) {
    refuse("invalid_value", "`margins` needs at least two distribs.")
  }
  for (d in margins) {
    if (S7::S7_inherits(d, copula_class)) {
      refuse("invalid_value", paste0("each of `margins` must have one response, and `", d@name, "()` joins several."))
    }
    check_object(d, distrib_class, "margins", where, "gaussian1_distrib()")
    if (has_several_responses(d) || d@name == "ordinal") {
      refuse("invalid_value", paste0("each distrib in `margins` must be for one numeric response: `", d@name, "` cannot be there."))
    }
    if (d@name %in% c("inflated", "adjusted", "mixture", "hidden_markov")) {
      refuse("not_available", paste0("`margins` cannot contain `", d@name, "_distrib()` in this version of the package."))
    }
  }
}

check_margins_for <- function(copula, columns, where) {
  margins <- copula@values$margins
  refuse <- function(code, sentence) stop_laplace(code, sentence, where = where, argument = "margins")
  if (is.null(margins)) {
    refuse("missing_argument", "`margins` is needed for a response: the distrib of each column.")
  }
  if (length(margins) != length(columns)) {
    refuse("invalid_value", paste0("there are ", length(margins), " `margins` for ", length(columns), " responses."))
  }
  if (!is.null(names(margins)) && !identical(names(margins), columns)) {
    refuse("conflict", paste0("`margins` are named ", quoted(names(margins)), " and the responses are ", quoted(columns), "."))
  }
}
