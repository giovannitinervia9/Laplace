#' Multivariate Gaussian distrib (covariance form)
#'
#' Builds a distrib for several continuous responses that follow a multivariate Gaussian law, parameterized by its mean
#' and either a correlation matrix with standard deviations or a covariance matrix.
#' The mean and standard deviation accept link functions; matrix parameters use fixed unconstrained parameterizations.
#'
#' In \code{\link{laplace_model}}, the response is `c(y1, y2)`, which gives a matrix with one row per observation and
#' one column per response variable.
#' For a \eqn{d}-dimensional response \eqn{y}, the probability density is
#' \deqn{f(y; \mu, \Sigma) =
#'   (2 \pi)^{-d / 2} (\det \Sigma)^{-1 / 2} \exp\biggl(-\frac{1}{2} (y - \mu)^\top \Sigma^{-1} (y - \mu)\biggr),
#'   \quad y \in (-\infty, \infty)^d,}
#' where \eqn{\mu \in (-\infty, \infty)^d} is the mean vector and \eqn{\Sigma} is the positive definite covariance
#' matrix.
#' The mean is \eqn{\mu}, and the covariance matrix is \eqn{\Sigma}.
#'
#' You choose the dependence structure with a `_matrix()` function passed to `correlation` or `covariance` (Jennrich
#' and Schluchter, 1986).
#' When `correlation` is given, each response has a standard deviation `sd[<response>]`, and the correlation matrix
#' comes from \code{\link{unstructured_matrix}}, \code{\link{ar1_matrix}}, \code{\link{compound_symmetry_matrix}},
#' \code{\link{toeplitz_matrix}}, or \code{\link{graph_matrix}}.
#' When `covariance` is given, the covariance matrix comes from \code{\link{unstructured_matrix}},
#' \code{\link{diagonal_matrix}}, \code{\link{common_scale_matrix}}, \code{\link{scaled_identity_matrix}}, or
#' \code{\link{factor_matrix}}.
#' With `covariance = diagonal_matrix()`, each response has its own `sd[<response>]`.
#' With `common_scale_matrix()` or `scaled_identity_matrix()`, all responses share one `sd`.
#' With `covariance = unstructured_matrix()` or `factor_matrix()`, there is no `sd`.
#'
#' The matrix parameter names depend on the structure:
#' - For `ar1_matrix()` and `compound_symmetry_matrix()`, the parameter is `cor`, the one correlation of the matrix; with
#'   two responses `a` and `b` every structure has `cor[a, b]`.
#' - For `unstructured_matrix()` as `correlation`, there is one `cor[a, b]` for each pair of responses.
#' - For `toeplitz_matrix()`, there is one `cor[lag k]` for each distance \eqn{k = 1, \dots, d - 1} between the columns of
#'   the response. In a formula it is written `cor[lag1]` or `cor[1]`.
#' - For `graph_matrix()`, there is one parameter for each pair in `edges`, `cor[a, b]` when `zeros_in_inverse = FALSE`
#'   and `precision_correlation[a, b]` when `zeros_in_inverse = TRUE`.
#' - For `common_scale_matrix()`, the parameters are `sd` and the correlation parameters of its `correlation` structure.
#' - For `unstructured_matrix()` as `covariance`, there is one `covariance[a]` for each response and one `covariance[a, b]`
#'   for each pair.
#' - For `factor_matrix()`, the parameters are `loading[<response>]`, or `loading[<response>, factor <m>]`
#'   with several factors, and `residual_sd[<response>]`.
#'
#' `fitted()` and `predict()` give the standard deviations, correlations and covariances themselves under these names.
#' The coefficients of an equation are on the scale that `summary()` writes beside the name, which keeps the matrix
#' positive definite: see the page of each structure.
#'
#' `correlation = unstructured_matrix()` and `covariance = unstructured_matrix()` both allow every covariance matrix, and
#' when no parameter of the matrix has explanatory variables they give the same fit. They differ in the parameters that
#' can have an equation:
#' - With `correlation`, these are the standard deviations and the correlations. A coefficient of `sd[a]` is a change of
#'   the logarithm of a standard deviation, and one of `cor[a, b]` a change of a correlation on the scale of
#'   \code{\link{rhobit_link}}.
#' - With `covariance`, these are the numbers of the Cholesky factor of \eqn{\Sigma}, each of which can depend on standard
#'   deviations and correlations together, so its coefficients are harder to interpret.
#'
#' With the same factor as the only explanatory variable in every equation of the matrix, the two fits are again the same.
#' With a numeric explanatory variable they are different models, linear on different scales.
#' Use `correlation` to say how standard deviations and correlations change with explanatory variables, and `covariance`
#' for the structures that it alone has: `diagonal_matrix()`, `scaled_identity_matrix()`, `common_scale_matrix()` and
#' `factor_matrix()`.
#'
#' The location of each response is `mu[<response>]` with domain \eqn{(-\infty, \infty)} and default link
#' \code{\link{identity_link}}, and `sd` has domain \eqn{(0, \infty)} and default link \code{\link{log_link}}.
#' In `formula` of \code{\link{laplace_model}}, `mu ~ 1 + x` sets the equation of every `mu[<response>]`, each with its
#' own coefficients, and `mu[y1] ~ 1` replaces it for that response.
#' This distrib can also be the law of random effects in `random()` or \code{\link{joint_random}}, or of coefficients
#' in `penalized()` or \code{\link{joint_penalized}}, with `mu` fixed at `0`.
#'
#' @param correlation Correlation structure built by \code{\link{unstructured_matrix}}, \code{\link{ar1_matrix}},
#'   \code{\link{compound_symmetry_matrix}}, \code{\link{toeplitz_matrix}}, or \code{\link{graph_matrix}}, or `NULL`.
#'   If both `correlation` and `covariance` are `NULL`, this defaults to `unstructured_matrix()`. Passing both
#'   `correlation` and `covariance`, or passing \code{\link{graph_matrix}} in random effects or penalties, is refused.
#' @param covariance Covariance structure built by \code{\link{unstructured_matrix}}, \code{\link{diagonal_matrix}},
#'   \code{\link{common_scale_matrix}}, \code{\link{scaled_identity_matrix}}, or \code{\link{factor_matrix}}, or `NULL`.
#'   Passing both `correlation` and `covariance`, or passing \code{\link{factor_matrix}} in random effects or penalties, is
#'   refused.
#' @param link_mu Link for the mean `mu` in \eqn{(-\infty, \infty)}, or a named list of links keyed by response name. In
#'   a named list, any response that is not named uses \code{\link{identity_link}}. A list is refused in random effects
#'   and penalties.
#' @param link_sd Link for the standard deviation `sd` in \eqn{(0, \infty)}, or a named list of links keyed by response
#'   name. In a named list, any response that is not named uses \code{\link{log_link}}. Passing `link_sd` with
#'   `covariance = unstructured_matrix()` or `factor_matrix()`, or passing a list in random effects or penalties, is
#'   refused.
#'
#' @return A multivariate Gaussian distrib for \code{\link{laplace_model}}, \code{\link{random}},
#'   \code{\link{joint_random}}, \code{\link{penalized}}, or \code{\link{joint_penalized}}.
#' @references
#' Jennrich, R. I. and Schluchter, M. D. (1986). Unbalanced repeated-measures models with structured covariance
#' matrices. *Biometrics*, 42(4), 805--820. \doi{10.2307/2530695}
#' @seealso \code{\link{mvgaussian2_distrib}}, \code{\link{mvstudent_t1_distrib}}, \code{\link{mvpowerexp1_distrib}},
#'   \code{\link{gaussian1_distrib}}, \code{\link{laplace_model}}
#' @examples
#' mvgaussian1_distrib()
#' mvgaussian1_distrib(correlation = ar1_matrix(), link_mu = list(y1 = log_link()))
#' @export
mvgaussian1_distrib <- function(
    correlation = NULL,
    covariance = NULL,
    link_mu = identity_link(),
    link_sd = log_link()) {
  exact_arguments("mvgaussian1_distrib")
  vector_distrib("mvgaussian1", correlation, covariance, list(mu = link_mu, sd = link_sd), !missing(link_sd))
}

#' Multivariate Gaussian distrib (precision form)
#'
#' Builds a distrib for several continuous responses that follow a multivariate Gaussian law, parameterized by its mean
#' and its precision matrix.
#' Only the mean `mu` accepts a link function.
#'
#' In \code{\link{laplace_model}}, the response is `c(y1, y2)`, which gives a matrix with one row per observation and
#' one column per response variable.
#' For a \eqn{d}-dimensional response \eqn{y}, the probability density is
#' \deqn{f(y; \mu, Q) =
#'   (2 \pi)^{-d / 2} (\det Q)^{1 / 2} \exp\biggl(-\frac{1}{2} (y - \mu)^\top Q (y - \mu)\biggr),
#'   \quad y \in (-\infty, \infty)^d,}
#' where \eqn{\mu \in (-\infty, \infty)^d} is the mean vector and \eqn{Q} is the positive definite precision matrix,
#' which is the inverse of the covariance matrix.
#' The mean is \eqn{\mu}, and the covariance matrix is \eqn{Q^{-1}}.
#'
#' You choose the precision structure with a `_matrix()` function passed to `precision`: \code{\link{unstructured_matrix}}
#' or \code{\link{diagonal_matrix}} for a response (Dempster, 1972), and \code{\link{random_walk_matrix}} or
#' \code{\link{known_matrix}} for coefficients (Besag and Kooperberg, 1995; Fahrmeir and Lang, 2001).
#' For `unstructured_matrix()`, the parameters are one `precision[a]` for each response and one `precision[a, b]` for each
#' pair. `fitted()` and `predict()` give the entries of the matrix under these names; the coefficients of their equations
#' are those of its Cholesky factor (see \code{\link{unstructured_matrix}}).
#' When no precision has explanatory variables, `summary()` shows what the matrix says of each response given all the
#' others: `sd[a | others]`, which is \eqn{Q_{aa}^{-1/2}}, and `cor[a, b | others]`, the partial correlation
#' \eqn{-Q_{ab} (Q_{aa} Q_{bb})^{-1/2}}. For `diagonal_matrix()` it shows `sd[a]`, which is \eqn{Q_{aa}^{-1/2}}.
#' This is the model of `covariance = diagonal_matrix()` in \code{\link{mvgaussian1_distrib}}, where `sd` can also have
#' explanatory variables and another link.
#' For `diagonal_matrix()`, the parameters are `precision[<response>]` in \eqn{(0, \infty)} with a fixed
#' \code{\link{log_link}}, and they cannot have explanatory variables in `laplace_model()`.
#' For `random_walk_matrix()` and `known_matrix()`, the parameter is `precision` in \eqn{(0, \infty)} with a fixed
#' \code{\link{log_link}}.
#'
#' The location of each response is `mu[<response>]` with domain \eqn{(-\infty, \infty)} and default link
#' \code{\link{identity_link}}.
#' In `formula` of \code{\link{laplace_model}}, `mu ~ 1 + x` sets the equation of every `mu[<response>]`, each with its
#' own coefficients, and `mu[y1] ~ 1` replaces it for that response.
#' This distrib can also be the law of coefficients in `penalized()` or \code{\link{joint_penalized}}, with `mu` fixed at
#' `0`, not of random effects.
#'
#' @param precision Precision structure built by \code{\link{unstructured_matrix}} or \code{\link{diagonal_matrix}} for a
#'   response, or \code{\link{random_walk_matrix}} or \code{\link{known_matrix}} for coefficients. It has no default.
#'   Correlation and covariance structures are refused here; \code{\link{random_walk_matrix}} and
#'   \code{\link{known_matrix}} are refused for responses in \code{\link{laplace_model}}, and
#'   \code{\link{unstructured_matrix}} and \code{\link{diagonal_matrix}} are refused for coefficients in `penalized()` and
#'   \code{\link{joint_penalized}}.
#' @param link_mu Link for the mean `mu` in \eqn{(-\infty, \infty)}, or a named list of links keyed by response name. In
#'   a named list, any response that is not named uses \code{\link{identity_link}}. A list is refused in penalties.
#'
#' @return A multivariate Gaussian distrib in precision form for \code{\link{laplace_model}},
#'   \code{\link{penalized}}, or \code{\link{joint_penalized}}.
#' @references
#' Dempster, A. P. (1972). Covariance selection. *Biometrics*, 28(1), 157--175. \doi{10.2307/2528966}
#'
#' Besag, J. and Kooperberg, C. (1995). On conditional and intrinsic autoregressions. *Biometrika*, 82(4), 733--746.
#' \doi{10.1093/biomet/82.4.733}
#'
#' Fahrmeir, L. and Lang, S. (2001). Bayesian inference for generalized additive mixed models based on Markov random
#' field priors. *Journal of the Royal Statistical Society Series C: Applied Statistics*, 50(2), 201--220.
#' \doi{10.1111/1467-9876.00229}
#' @seealso \code{\link{mvgaussian1_distrib}}, \code{\link{mvstudent_t2_distrib}}, \code{\link{mvpowerexp2_distrib}},
#'   \code{\link{gaussian3_distrib}}, \code{\link{laplace_model}}
#' @examples
#' mvgaussian2_distrib(precision = unstructured_matrix())
#' mvgaussian2_distrib(precision = random_walk_matrix(order = 1))
#' @export
mvgaussian2_distrib <- function(precision, link_mu = identity_link()) {
  exact_arguments("mvgaussian2_distrib")
  check_required(missing(precision), "precision", "`mvgaussian2_distrib()`")
  precision_distrib("mvgaussian2", precision, list(mu = link_mu))
}

#' Multivariate Student t distrib (scale matrix form)
#'
#' Builds a distrib for several continuous responses that follow a multivariate Student t law, parameterized by its
#' location, scale matrix, and degrees of freedom.
#' The location, scale, and degrees of freedom accept link functions; matrix parameters use fixed unconstrained
#' parameterizations.
#'
#' In \code{\link{laplace_model}}, the response is `c(y1, y2)`, which gives a matrix with one row per observation and
#' one column per response variable.
#' With \eqn{\delta = (y - \mu)^\top \Sigma^{-1} (y - \mu)}, the probability density at a \eqn{d}-dimensional response
#' \eqn{y} is
#' \deqn{f(y; \mu, \Sigma, \nu) =
#'   \frac{\Gamma((\nu + d) / 2)}{\Gamma(\nu / 2) (\nu \pi)^{d / 2} (\det \Sigma)^{1 / 2}}
#'   \biggl(1 + \frac{\delta}{\nu}\biggr)^{-(\nu + d) / 2}, \quad y \in (-\infty, \infty)^d,}
#' where \eqn{\Gamma} is the gamma function, \eqn{\mu \in (-\infty, \infty)^d} is the location, \eqn{\Sigma} is the
#' positive definite scale matrix (not the covariance matrix), and \eqn{\nu > 0} is the degrees of freedom (Lange, Little
#' and Taylor, 1989).
#' The mean is \eqn{\mu} for \eqn{\nu > 1} and does not exist for \eqn{\nu \le 1}.
#' The covariance matrix is \eqn{\frac{\nu}{\nu - 2} \Sigma} for \eqn{\nu > 2}; for \eqn{1 < \nu \le 2} the variances
#' are infinite, and for \eqn{\nu \le 1} the covariance does not exist.
#'
#' You choose the dependence structure with a `_matrix()` function passed to `correlation` or `covariance`.
#' When `correlation` is given, `scale[<response>]` is the scale of each response (not the standard deviation), and the
#' correlation matrix comes from \code{\link{unstructured_matrix}}, \code{\link{ar1_matrix}},
#' \code{\link{compound_symmetry_matrix}}, \code{\link{toeplitz_matrix}}, or \code{\link{graph_matrix}}.
#' When `covariance` is given, the scale matrix comes from \code{\link{unstructured_matrix}},
#' \code{\link{diagonal_matrix}}, \code{\link{common_scale_matrix}}, \code{\link{scaled_identity_matrix}}, or
#' \code{\link{factor_matrix}}.
#' With `covariance = diagonal_matrix()`, each response has its own `scale[<response>]`.
#' With `common_scale_matrix()` or `scaled_identity_matrix()`, all responses share one `scale`.
#' With `covariance = unstructured_matrix()` or `factor_matrix()`, there is no `scale`.
#' The remaining matrix parameters are named and defined as in \code{\link{mvgaussian1_distrib}}, whose page also says how
#' `correlation = unstructured_matrix()` and `covariance = unstructured_matrix()` differ: `cor`, `cor[a, b]`, `cor[lag k]`,
#' `precision_correlation[a, b]`, `covariance[a]` and `covariance[a, b]`, or `loading[<response>]`
#' and `residual_scale[<response>]` for `factor_matrix()`.
#'
#' The location of each response is `mu[<response>]` with domain \eqn{(-\infty, \infty)} and default link
#' \code{\link{identity_link}}, `scale` has domain \eqn{(0, \infty)} and default link \code{\link{log_link}}, and `nu` has
#' domain \eqn{(0, \infty)} and default link \code{\link{log_link}}.
#' In `formula` of \code{\link{laplace_model}}, `mu ~ 1 + x` sets the equation of every `mu[<response>]`, each with its
#' own coefficients, and `mu[y1] ~ 1` replaces it for that response.
#' This distrib can also be the law of random effects in `random()` or \code{\link{joint_random}}, or of coefficients
#' in `penalized()` or \code{\link{joint_penalized}}, with `mu` fixed at `0`.
#'
#' @param correlation Correlation structure built by \code{\link{unstructured_matrix}}, \code{\link{ar1_matrix}},
#'   \code{\link{compound_symmetry_matrix}}, \code{\link{toeplitz_matrix}}, or \code{\link{graph_matrix}}, or `NULL`.
#'   If both `correlation` and `covariance` are `NULL`, this defaults to `unstructured_matrix()`. Passing both
#'   `correlation` and `covariance`, or passing \code{\link{graph_matrix}} in random effects or penalties, is refused.
#' @param covariance Covariance structure built by \code{\link{unstructured_matrix}}, \code{\link{diagonal_matrix}},
#'   \code{\link{common_scale_matrix}}, \code{\link{scaled_identity_matrix}}, or \code{\link{factor_matrix}}, or `NULL`.
#'   Passing both `correlation` and `covariance`, or passing \code{\link{factor_matrix}} in random effects or penalties, is
#'   refused.
#' @param link_mu Link for the location `mu` in \eqn{(-\infty, \infty)}, or a named list of links keyed by response name.
#'   In a named list, any response that is not named uses \code{\link{identity_link}}. A list is refused in random effects
#'   and penalties.
#' @param link_scale Link for the scale `scale` in \eqn{(0, \infty)} (not the standard deviation), or a named list of links
#'   keyed by response name. In a named list, any response that is not named uses \code{\link{log_link}}. Passing
#'   `link_scale` with `covariance = unstructured_matrix()` or `factor_matrix()`, or passing a list in random effects or
#'   penalties, is refused.
#' @param link_nu Link for the degrees of freedom `nu` in \eqn{(0, \infty)}.
#'
#' @return A multivariate Student t distrib for \code{\link{laplace_model}}, \code{\link{random}},
#'   \code{\link{joint_random}}, \code{\link{penalized}}, or \code{\link{joint_penalized}}.
#' @references
#' Lange, K. L., Little, R. J. A. and Taylor, J. M. G. (1989). Robust statistical modeling using the t distribution.
#' *Journal of the American Statistical Association*, 84(408), 881--896. \doi{10.1080/01621459.1989.10478852}
#' @seealso \code{\link{mvstudent_t2_distrib}}, \code{\link{mvgaussian1_distrib}}, \code{\link{student_t1_distrib}},
#'   \code{\link{student_t_copula}}, \code{\link{laplace_model}}
#' @examples
#' mvstudent_t1_distrib()
#' mvstudent_t1_distrib(covariance = diagonal_matrix())
#' @export
mvstudent_t1_distrib <- function(
    correlation = NULL,
    covariance = NULL,
    link_mu = identity_link(),
    link_scale = log_link(),
    link_nu = log_link()) {
  exact_arguments("mvstudent_t1_distrib")
  links <- list(mu = link_mu, scale = link_scale, nu = link_nu)
  vector_distrib("mvstudent_t1", correlation, covariance, links, !missing(link_scale))
}

#' Multivariate Student t distrib (inverse scale matrix form)
#'
#' Builds a distrib for several continuous responses that follow a multivariate Student t law, parameterized by its
#' location, inverse scale matrix, and degrees of freedom.
#' The location `mu` and degrees of freedom `nu` accept link functions; matrix parameters use fixed parameterizations.
#'
#' In \code{\link{laplace_model}}, the response is `c(y1, y2)`, which gives a matrix with one row per observation and
#' one column per response variable.
#' With \eqn{\delta = (y - \mu)^\top Q (y - \mu)}, the probability density at a \eqn{d}-dimensional response \eqn{y} is
#' \deqn{f(y; \mu, Q, \nu) =
#'   \frac{\Gamma((\nu + d) / 2)}{\Gamma(\nu / 2) (\nu \pi)^{d / 2}} (\det Q)^{1 / 2}
#'   \biggl(1 + \frac{\delta}{\nu}\biggr)^{-(\nu + d) / 2}, \quad y \in (-\infty, \infty)^d,}
#' where \eqn{\Gamma} is the gamma function, \eqn{\mu \in (-\infty, \infty)^d} is the location, \eqn{Q} is the positive
#' definite inverse scale matrix (the inverse of the scale matrix, which equals the precision matrix only up to the
#' factor \eqn{(\nu - 2) / \nu} for \eqn{\nu > 2}), and \eqn{\nu > 0} is the degrees of freedom (Lange, Little and
#' Taylor, 1989).
#' The mean is \eqn{\mu} for \eqn{\nu > 1} and does not exist for \eqn{\nu \le 1}.
#' The covariance matrix is \eqn{\frac{\nu}{\nu - 2} Q^{-1}} for \eqn{\nu > 2}; for \eqn{1 < \nu \le 2} the variances
#' are infinite, and for \eqn{\nu \le 1} the covariance does not exist.
#'
#' You choose the inverse scale structure with a `_matrix()` function passed to `precision`:
#' \code{\link{unstructured_matrix}} or \code{\link{diagonal_matrix}}.
#' For `unstructured_matrix()`, the parameters are one `precision[a]` for each response and one `precision[a, b]` for each
#' pair. `fitted()` and `predict()` give the entries of the matrix under these names; the coefficients of their equations
#' are those of its Cholesky factor (see \code{\link{unstructured_matrix}}).
#' When no precision has explanatory variables, `summary()` shows what the matrix says of each response given all the
#' others: `scale[a | others]`, which is \eqn{Q_{aa}^{-1/2}}, and `cor[a, b | others]`, the partial correlation
#' \eqn{-Q_{ab} (Q_{aa} Q_{bb})^{-1/2}}. For `diagonal_matrix()` it shows `scale[a]`, which is \eqn{Q_{aa}^{-1/2}}.
#' This is the model of `covariance = diagonal_matrix()` in \code{\link{mvstudent_t1_distrib}}, where `scale` can also have
#' explanatory variables and another link.
#' For `diagonal_matrix()`, the parameters are `precision[<response>]` in \eqn{(0, \infty)} with a fixed
#' \code{\link{log_link}}, and they cannot have explanatory variables in \code{\link{laplace_model}}.
#'
#' The location of each response is `mu[<response>]` with domain \eqn{(-\infty, \infty)} and default link
#' \code{\link{identity_link}}, and `nu` has domain \eqn{(0, \infty)} and default link \code{\link{log_link}}.
#' In `formula` of \code{\link{laplace_model}}, `mu ~ 1 + x` sets the equation of every `mu[<response>]`, each with its
#' own coefficients, and `mu[y1] ~ 1` replaces it for that response.
#'
#' @param precision Precision structure built by \code{\link{unstructured_matrix}} or \code{\link{diagonal_matrix}}. It
#'   has no default. Correlation and covariance structures are refused here; \code{\link{random_walk_matrix}} and
#'   \code{\link{known_matrix}} are refused by \code{\link{laplace_model}}.
#' @param link_mu Link for the location `mu` in \eqn{(-\infty, \infty)}, or a named list of links keyed by response name.
#'   In a named list, any response that is not named uses \code{\link{identity_link}}.
#' @param link_nu Link for the degrees of freedom `nu` in \eqn{(0, \infty)}.
#'
#' @return A multivariate Student t distrib in inverse scale matrix form for \code{\link{laplace_model}}.
#' @references
#' Lange, K. L., Little, R. J. A. and Taylor, J. M. G. (1989). Robust statistical modeling using the t distribution.
#' *Journal of the American Statistical Association*, 84(408), 881--896. \doi{10.1080/01621459.1989.10478852}
#' @seealso \code{\link{mvstudent_t1_distrib}}, \code{\link{mvgaussian2_distrib}}, \code{\link{student_t1_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' mvstudent_t2_distrib(precision = unstructured_matrix())
#' mvstudent_t2_distrib(precision = diagonal_matrix(), link_nu = bounded_link(lower = 2))
#' @export
mvstudent_t2_distrib <- function(precision, link_mu = identity_link(), link_nu = log_link()) {
  exact_arguments("mvstudent_t2_distrib")
  check_required(missing(precision), "precision", "`mvstudent_t2_distrib()`")
  precision_distrib("mvstudent_t2", precision, list(mu = link_mu, nu = link_nu))
}

#' Multivariate power exponential distrib (scale matrix form)
#'
#' Builds a distrib for several continuous responses that follow a multivariate power exponential law, parameterized by
#' its location, scale matrix, and shape.
#' The location, scale, and shape accept link functions; matrix parameters use fixed unconstrained parameterizations.
#'
#' In \code{\link{laplace_model}}, the response is `c(y1, y2)`, which gives a matrix with one row per observation and
#' one column per response variable.
#' With \eqn{r = y - \mu} and \eqn{\delta = r^\top \Sigma^{-1} r}, the probability density at a \eqn{d}-dimensional
#' response \eqn{y} is
#' \deqn{f(y; \mu, \Sigma, \beta) =
#'   \frac{1}{Z(d, \beta) (\det \Sigma)^{1 / 2}} \exp\biggl(-\frac{1}{2} \delta^\beta\biggr),
#'   \quad y \in (-\infty, \infty)^d,}
#' where
#' \deqn{Z(d, \beta) = \frac{2^{1 + d / (2 \beta)} \pi^{d / 2} \Gamma(1 + d / (2 \beta))}{d \, \Gamma(d / 2)}}
#' and \eqn{\Gamma} is the gamma function (Gómez, Gómez-Villegas and Marín, 1998).
#' The parameter \eqn{\mu \in (-\infty, \infty)^d} is the location, \eqn{\Sigma} is the positive definite scale matrix
#' (not the covariance matrix), and \eqn{\beta > 0} is the shape.
#' Because \eqn{\delta = r^\top \Sigma^{-1} r} is the squared Mahalanobis distance, the density decays with radial
#' exponent \eqn{2\beta}: tails are heavier than the Gaussian for \eqn{\beta < 1} and lighter for \eqn{\beta > 1}.
#' When \eqn{\beta \le 1 / 2}, the log-density has no gradient at \eqn{y = \mu}.
#' At \eqn{\beta = 1}, this distrib is \code{\link{mvgaussian1_distrib}}; at \eqn{\beta = 1 / 2} with
#' \eqn{\Sigma = \sigma^2 I}, the log-density is \eqn{-\|r\| / (2\sigma)} plus a constant.
#' The mean is \eqn{\mu}, and the covariance matrix is
#' \deqn{\operatorname{Var}(Y) = \frac{2^{1 / \beta} \Gamma((d + 2) / (2 \beta))}{d \, \Gamma(d / (2 \beta))} \Sigma,}
#' where the scalar factor equals 1 at \eqn{\beta = 1}.
#'
#' You choose the dependence structure with a `_matrix()` function passed to `correlation` or `covariance`.
#' When `correlation` is given, `scale[<response>]` is the scale of each response (not the standard deviation), and the
#' correlation matrix comes from \code{\link{unstructured_matrix}}, \code{\link{ar1_matrix}},
#' \code{\link{compound_symmetry_matrix}}, \code{\link{toeplitz_matrix}}, or \code{\link{graph_matrix}}.
#' When `covariance` is given, the scale matrix comes from \code{\link{unstructured_matrix}},
#' \code{\link{diagonal_matrix}}, \code{\link{common_scale_matrix}}, \code{\link{scaled_identity_matrix}}, or
#' \code{\link{factor_matrix}}.
#' With `covariance = diagonal_matrix()`, each response has its own `scale[<response>]`.
#' With `common_scale_matrix()` or `scaled_identity_matrix()`, all responses share one `scale`.
#' With `covariance = unstructured_matrix()` or `factor_matrix()`, there is no `scale`.
#' The remaining matrix parameters are named and defined as in \code{\link{mvgaussian1_distrib}}, whose page also says how
#' `correlation = unstructured_matrix()` and `covariance = unstructured_matrix()` differ: `cor`, `cor[a, b]`, `cor[lag k]`,
#' `precision_correlation[a, b]`, `covariance[a]` and `covariance[a, b]`, or `loading[<response>]`
#' and `residual_scale[<response>]` for `factor_matrix()`.
#'
#' The location of each response is `mu[<response>]` with domain \eqn{(-\infty, \infty)} and default link
#' \code{\link{identity_link}}, `scale` has domain \eqn{(0, \infty)} and default link \code{\link{log_link}}, and `beta`
#' has domain \eqn{(0, \infty)} and default link \code{\link{log_link}}.
#' In `formula` of \code{\link{laplace_model}}, `mu ~ 1 + x` sets the equation of every `mu[<response>]`, each with its
#' own coefficients, and `mu[y1] ~ 1` replaces it for that response.
#'
#' @param correlation Correlation structure built by \code{\link{unstructured_matrix}}, \code{\link{ar1_matrix}},
#'   \code{\link{compound_symmetry_matrix}}, \code{\link{toeplitz_matrix}}, or \code{\link{graph_matrix}}, or `NULL`.
#'   If both `correlation` and `covariance` are `NULL`, this defaults to `unstructured_matrix()`. Passing both
#'   `correlation` and `covariance` is refused.
#' @param covariance Covariance structure built by \code{\link{unstructured_matrix}}, \code{\link{diagonal_matrix}},
#'   \code{\link{common_scale_matrix}}, \code{\link{scaled_identity_matrix}}, or \code{\link{factor_matrix}}, or `NULL`.
#'   Passing both `correlation` and `covariance` is refused.
#' @param link_mu Link for the location `mu` in \eqn{(-\infty, \infty)}, or a named list of links keyed by response name.
#'   In a named list, any response that is not named uses \code{\link{identity_link}}.
#' @param link_scale Link for the scale `scale` in \eqn{(0, \infty)} (not the standard deviation), or a named list of links
#'   keyed by response name. In a named list, any response that is not named uses \code{\link{log_link}}. Passing
#'   `link_scale` with `covariance = unstructured_matrix()` or `factor_matrix()` is refused.
#' @param link_beta Link for the shape `beta` in \eqn{(0, \infty)}.
#'
#' @return A multivariate power exponential distrib for \code{\link{laplace_model}}.
#' @references
#' Gómez, E., Gómez-Villegas, M. A. and Marín, J. M. (1998). A multivariate generalization of the power exponential
#' family of distributions. *Communications in Statistics - Theory and Methods*, 27(3), 589--600.
#' \doi{10.1080/03610929808832115}
#' @seealso \code{\link{mvpowerexp2_distrib}}, \code{\link{mvgaussian1_distrib}}, \code{\link{powerexp_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' mvpowerexp1_distrib()
#' mvpowerexp1_distrib(correlation = ar1_matrix(), link_beta = bounded_link(lower = 0.5))
#' @export
mvpowerexp1_distrib <- function(
    correlation = NULL,
    covariance = NULL,
    link_mu = identity_link(),
    link_scale = log_link(),
    link_beta = log_link()) {
  exact_arguments("mvpowerexp1_distrib")
  links <- list(mu = link_mu, scale = link_scale, beta = link_beta)
  vector_distrib("mvpowerexp1", correlation, covariance, links, !missing(link_scale))
}

#' Multivariate power exponential distrib (inverse scale matrix form)
#'
#' Builds a distrib for several continuous responses that follow a multivariate power exponential law, parameterized by
#' its location, inverse scale matrix, and shape.
#' The location `mu` and shape `beta` accept link functions; matrix parameters use fixed parameterizations.
#'
#' In \code{\link{laplace_model}}, the response is `c(y1, y2)`, which gives a matrix with one row per observation and
#' one column per response variable.
#' With \eqn{r = y - \mu} and \eqn{\delta = r^\top Q r}, the probability density at a \eqn{d}-dimensional response
#' \eqn{y} is
#' \deqn{f(y; \mu, Q, \beta) =
#'   \frac{(\det Q)^{1 / 2}}{Z(d, \beta)} \exp\biggl(-\frac{1}{2} \delta^\beta\biggr), \quad y \in (-\infty, \infty)^d,}
#' where
#' \deqn{Z(d, \beta) = \frac{2^{1 + d / (2 \beta)} \pi^{d / 2} \Gamma(1 + d / (2 \beta))}{d \, \Gamma(d / 2)}}
#' and \eqn{\Gamma} is the gamma function (Gómez, Gómez-Villegas and Marín, 1998).
#' The parameter \eqn{\mu \in (-\infty, \infty)^d} is the location, \eqn{Q} is the positive definite inverse scale
#' matrix (the inverse of the scale matrix), and \eqn{\beta > 0} is the shape.
#' Because \eqn{\delta = r^\top Q r} is the squared Mahalanobis distance, the density decays with radial exponent
#' \eqn{2\beta}: tails are heavier than the Gaussian for \eqn{\beta < 1} and lighter for \eqn{\beta > 1}.
#' When \eqn{\beta \le 1 / 2}, the log-density has no gradient at \eqn{y = \mu}.
#' At \eqn{\beta = 1}, this distrib is \code{\link{mvgaussian2_distrib}}; at \eqn{\beta = 1 / 2} with
#' \eqn{Q = \sigma^{-2} I}, the log-density is \eqn{-\|r\| / (2\sigma)} plus a constant.
#' The mean is \eqn{\mu}, and the covariance matrix is
#' \deqn{\operatorname{Var}(Y) = \frac{2^{1 / \beta} \Gamma((d + 2) / (2 \beta))}{d \, \Gamma(d / (2 \beta))} Q^{-1},}
#' where the scalar factor equals 1 at \eqn{\beta = 1}.
#'
#' You choose the inverse scale structure with a `_matrix()` function passed to `precision`:
#' \code{\link{unstructured_matrix}} or \code{\link{diagonal_matrix}}.
#' For `unstructured_matrix()`, the parameters are one `precision[a]` for each response and one `precision[a, b]` for each
#' pair. `fitted()` and `predict()` give the entries of the matrix under these names; the coefficients of their equations
#' are those of its Cholesky factor (see \code{\link{unstructured_matrix}}).
#' When no precision has explanatory variables, `summary()` shows what the matrix says of each response given all the
#' others: `scale[a | others]`, which is \eqn{Q_{aa}^{-1/2}}, and `cor[a, b | others]`, the partial correlation
#' \eqn{-Q_{ab} (Q_{aa} Q_{bb})^{-1/2}}. For `diagonal_matrix()` it shows `scale[a]`, which is \eqn{Q_{aa}^{-1/2}}.
#' This is the model of `covariance = diagonal_matrix()` in \code{\link{mvpowerexp1_distrib}}, where `scale` can also have
#' explanatory variables and another link.
#' For `diagonal_matrix()`, the parameters are `precision[<response>]` in \eqn{(0, \infty)} with a fixed
#' \code{\link{log_link}}, and they cannot have explanatory variables in \code{\link{laplace_model}}.
#'
#' The location of each response is `mu[<response>]` with domain \eqn{(-\infty, \infty)} and default link
#' \code{\link{identity_link}}, and `beta` has domain \eqn{(0, \infty)} and default link \code{\link{log_link}}.
#' In `formula` of \code{\link{laplace_model}}, `mu ~ 1 + x` sets the equation of every `mu[<response>]`, each with its
#' own coefficients, and `mu[y1] ~ 1` replaces it for that response.
#'
#' @param precision Precision structure built by \code{\link{unstructured_matrix}} or \code{\link{diagonal_matrix}}. It
#'   has no default. Correlation and covariance structures are refused here; \code{\link{random_walk_matrix}} and
#'   \code{\link{known_matrix}} are refused by \code{\link{laplace_model}}.
#' @param link_mu Link for the location `mu` in \eqn{(-\infty, \infty)}, or a named list of links keyed by response name.
#'   In a named list, any response that is not named uses \code{\link{identity_link}}.
#' @param link_beta Link for the shape `beta` in \eqn{(0, \infty)}.
#'
#' @return A multivariate power exponential distrib in inverse scale matrix form for \code{\link{laplace_model}}.
#' @references
#' Gómez, E., Gómez-Villegas, M. A. and Marín, J. M. (1998). A multivariate generalization of the power exponential
#' family of distributions. *Communications in Statistics - Theory and Methods*, 27(3), 589--600.
#' \doi{10.1080/03610929808832115}
#' @seealso \code{\link{mvpowerexp1_distrib}}, \code{\link{mvgaussian2_distrib}}, \code{\link{powerexp_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' mvpowerexp2_distrib(precision = unstructured_matrix())
#' mvpowerexp2_distrib(precision = diagonal_matrix(), link_beta = bounded_link(lower = 0.5))
#' @export
mvpowerexp2_distrib <- function(precision, link_mu = identity_link(), link_beta = log_link()) {
  exact_arguments("mvpowerexp2_distrib")
  check_required(missing(precision), "precision", "`mvpowerexp2_distrib()`")
  precision_distrib("mvpowerexp2", precision, list(mu = link_mu, beta = link_beta))
}

#' Multinomial distrib
#'
#' Builds a distrib for counts across several categories that follow a multinomial law.
#' The category log-ratios have no link function because they are already on the real line.
#'
#' In \code{\link{laplace_model}}, the response is `c(a, b, c)`, which gives a matrix with one row per observation and
#' one column per category count, and the number of trials \eqn{N} of a row is the sum of its counts.
#' With \eqn{N = \sum_{j = 1}^d y_j} trials over \eqn{d} categories, the probability that the response vector \eqn{Y}
#' equals \eqn{y} is
#' \deqn{P(Y = y) = \frac{N!}{y_1! \cdots y_d!} \prod_{j = 1}^d p_j^{y_j},
#'   \quad y_j \in \{0, 1, \dots, N\}, \quad \sum_{j = 1}^d y_j = N,}
#' where \eqn{p_j \in (0, 1)} with \eqn{\sum_{j = 1}^d p_j = 1} is the probability of category \eqn{j}.
#' The mean is \eqn{N p}, and the covariance matrix is \eqn{N (\operatorname{diag}(p) - p p^\top)}, where
#' \eqn{p = (p_1, \dots, p_d)^\top}.
#' For every category \eqn{j} except the reference category, `mu[<category>]` is the additive log-ratio
#' \eqn{\eta_j = \log(p_j / p_{\text{ref}}) \in (-\infty, \infty)}, where \eqn{p_{\text{ref}}} is the probability of the
#' reference category (Theil, 1969).
#' Setting \eqn{\eta_{\text{ref}} = 0}, the category probabilities are
#' \eqn{p_j = e^{\eta_j} / \sum_{k = 1}^d e^{\eta_k}}.
#' The reference category has no equation.
#'
#' @param reference Unquoted name of the response column that the other categories are compared with. When `NULL`, the
#'   last response column is the reference. Column names that are not in the response of \code{\link{laplace_model}} are
#'   refused.
#'
#' @return A multinomial distrib for \code{\link{laplace_model}}.
#' @references
#' Theil, H. (1969). A multinomial extension of the linear logit model. *International Economic Review*, 10(3), 251--259.
#' \doi{10.2307/2525642}
#' @seealso \code{\link{dirichlet_distrib}}, \code{\link{ordinal_distrib}}, \code{\link{binomial_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' multinomial_distrib()
#' multinomial_distrib(reference = train)
#' @export
multinomial_distrib <- function(reference = NULL) {
  exact_arguments("multinomial_distrib")
  category_distrib("multinomial", substitute(reference), parent.frame(), list())
}

#' Dirichlet distrib
#'
#' Builds a distrib for positive shares across several categories that sum to one and follow a Dirichlet law.
#' The category log-ratios have no link function, and the precision `phi` accepts a link function.
#'
#' In \code{\link{laplace_model}}, the response is `c(a, b, c)`, which gives a matrix with one row per observation and
#' one column per category share, with positive values that sum to 1 in each row.
#' With concentration parameters \eqn{\alpha_j = \phi m_j}, the probability density at a response vector \eqn{y} over
#' \eqn{d} categories is
#' \deqn{f(y; m, \phi) = \frac{\Gamma(\phi)}{\prod_{j = 1}^d \Gamma(\alpha_j)} \prod_{j = 1}^d y_j^{\alpha_j - 1},
#'   \quad y_j > 0, \quad \sum_{j = 1}^d y_j = 1,}
#' where \eqn{\Gamma} is the gamma function, \eqn{m_j \in (0, 1)} with \eqn{\sum_{j = 1}^d m_j = 1} is the mean share
#' of category \eqn{j}, and \eqn{\phi > 0} is the precision, which is the sum of the concentrations and shrinks the
#' variances as it grows (Maier, 2014).
#' The mean is \eqn{m = (m_1, \dots, m_d)^\top}, and the covariance matrix is
#' \eqn{(\operatorname{diag}(m) - m m^\top) / (\phi + 1)}.
#' For every category \eqn{j} except the reference category, `mu[<category>]` is the additive log-ratio
#' \eqn{\eta_j = \log(m_j / m_{\text{ref}}) \in (-\infty, \infty)}, where \eqn{m_{\text{ref}}} is the mean share of the
#' reference category, with no link (Aitchison, 1986).
#' Setting \eqn{\eta_{\text{ref}} = 0}, the mean shares are \eqn{m_j = e^{\eta_j} / \sum_{k = 1}^d e^{\eta_k}}.
#' The reference category has no equation.
#' The default link for `phi` in \eqn{(0, \infty)} is \code{\link{log_link}}.
#'
#' @param reference Unquoted name of the response column that the other categories are compared with. When `NULL`, the
#'   last response column is the reference. Column names that are not in the response of \code{\link{laplace_model}} are
#'   refused.
#' @param link_phi Link for the precision `phi` in \eqn{(0, \infty)} (the sum of the concentrations).
#'
#' @return A Dirichlet distrib for \code{\link{laplace_model}}.
#' @references
#' Aitchison, J. (1986). The Statistical Analysis of Compositional Data. Chapman and Hall.
#' \doi{10.1007/978-94-009-4109-0}
#'
#' Maier, M. (2014). DirichletReg: Dirichlet regression for compositional data in R. Research Report Series 125,
#' Institute for Statistics and Mathematics, WU Vienna. \doi{10.57938/ad3142d3-2fcd-4c37-aec6-8e0bd7d077e1}
#' @seealso \code{\link{multinomial_distrib}}, \code{\link{beta_distrib}}, \code{\link{fixed_distrib}},
#'   \code{\link{laplace_model}}, \code{\link{available_distribs}}
#' @examples
#' dirichlet_distrib()
#' dirichlet_distrib(reference = a, link_phi = softplus_link())
#' @export
dirichlet_distrib <- function(reference = NULL, link_phi = log_link()) {
  exact_arguments("dirichlet_distrib")
  check_object(link_phi, link_class, "link_phi", "`dirichlet_distrib()`", "log_link()")
  category_distrib("dirichlet", substitute(reference), parent.frame(), list(phi = link_phi))
}

category_distrib <- function(name, reference, env, links) {
  d <- built_distrib(name, list(reference = capture_column(reference, env, "reference", paste0("`", name, "_distrib()`"))))
  d@links <- links
  d
}

vector_distrib <- function(name, correlation, covariance, links, sd_given) {
  where <- paste0("`", name, "_distrib()`")
  check_vector_links(links, where)
  if (!is.null(correlation) && !is.null(covariance)) {
    stop_laplace(
      code = "conflict",
      sentence = "give either `correlation` or `covariance`, not both.",
      where = where
    )
  }
  if (is.null(covariance)) {
    mat <- list(correlation = if (is.null(correlation)) unstructured_matrix() else correlation)
  } else {
    mat <- list(covariance = covariance)
  }
  check_structure(mat[[1L]], names(mat), where)
  if (sd_given && !is.null(covariance) && covariance@name %in% c("unstructured_matrix", "factor_matrix")) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`link_", scale_name(links), "` is given, and `", covariance@name, "()` has no `", scale_name(links), "`."),
      where = where,
      argument = paste0("link_", scale_name(links))
    )
  }
  distrib_class(name = name, links = links, held = numeric(0), size = NULL, matrix = mat)
}

precision_distrib <- function(name, precision, links) {
  where <- paste0("`", name, "_distrib()`")
  check_vector_links(links, where)
  not_yet <- c("common_scale_matrix", "scaled_identity_matrix", "factor_matrix")
  if (S7::S7_inherits(precision, structure_class) && precision@name %in% not_yet) {
    stop_laplace(
      code = "not_available",
      sentence = paste0("`", precision@name, "()` is not available for `precision` in this version of the package."),
      where = where,
      argument = "precision"
    )
  }
  check_structure(precision, "precision", where)
  distrib_class(name = name, links = links, held = numeric(0), size = NULL, matrix = list(precision = precision))
}

# `link_mu` and `link_sd` may be a list of links by response.
check_vector_links <- function(links, where) {
  for (nm in names(links)) {
    argument <- paste0("link_", nm)
    if (nm %in% c("mu", "sd", "scale") && is.list(links[[nm]])) {
      nms <- names(links[[nm]])
      if (is.null(nms) || anyNA(nms) || any(!nzchar(nms)) || anyDuplicated(nms)) {
        stop_laplace(
          code = "invalid_value",
          sentence = paste0("`", argument, "` must be a link, or a list with one link for each name of a response."),
          where = where,
          argument = argument
        )
      }
      for (response in nms) {
        check_object(links[[nm]][[response]], link_class, response, paste0(where, ", `", argument, "`"), "log_link()")
      }
    } else {
      check_object(links[[nm]], link_class, argument, where, "log_link()")
    }
  }
}

# What the square roots of the diagonal of the matrix are called: `sd` for a Gaussian; for the other laws they are not the
# standard deviations of the responses, and they are `scale`.
scale_name <- function(links) if ("scale" %in% names(links)) "scale" else "sd"

link_of_response <- function(link, column, default) {
  if (!is.list(link)) {
    link
  } else if (is.null(link[[column]])) {
    default
  } else {
    link[[column]]
  }
}

is_vector_distrib <- function(distrib) {
  # a copula has its margins and no matrix of its own
  !S7::S7_inherits(distrib, copula_class) && length(distrib@matrix) > 0L
}

is_precision_distrib <- function(distrib) {
  is_vector_distrib(distrib) && identical(names(distrib@matrix)[1L], "precision")
}

has_several_responses <- function(distrib) {
  S7::S7_inherits(distrib, copula_class) || is_vector_distrib(distrib) || distrib@name %in% c("multinomial", "dirichlet")
}

reference_category <- function(distrib, columns) {
  ref <- distrib@values$reference
  if (is.null(ref)) columns[length(columns)] else as.character(ref$expression)
}

ratio_to_reference <- function(reference) {
  if (length(reference) == 0L) "log ratio to the last column" else paste0("log ratio to `", reference, "`")
}

# What a distrib of several responses says of them, against their names.
check_vector_columns <- function(distrib, columns) {
  where <- paste0("`", distrib@name, if (S7::S7_inherits(distrib, copula_class)) "()`" else "_distrib()`")
  if (S7::S7_inherits(distrib, copula_class)) {
    check_margins_for(distrib, columns, where)
    check_matrix_columns(distrib@values$correlation, columns)
  } else if (is_vector_distrib(distrib)) {
    struct <- distrib@matrix[[1L]]
    if (struct@name %in% c("random_walk_matrix", "known_matrix")) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", struct@name, "()` is for the coefficients of a penalized term, not for a response."),
        where = where,
        argument = "precision"
      )
    }
    check_matrix_columns(struct, columns)
    for (p in c("mu", "sd", "scale")) {
      if (is.list(distrib@links[[p]])) {
        for (nm in setdiff(names(distrib@links[[p]]), columns)) {
          unknown_name(nm, columns, paste0(where, ", argument `link_", p, "`"), argument = paste0("link_", p))
        }
      }
    }
  } else {
    reference <- reference_category(distrib, columns)
    if (!(reference %in% columns)) {
      unknown_name(reference, columns, paste0(where, ", argument `reference`"), argument = "reference")
    }
  }
}
