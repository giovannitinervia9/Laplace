#' Unstructured matrix structure
#'
#' Builds an unstructured matrix structure, which places no constraint on the entries beyond symmetry and positive
#' definiteness.
#' It can be passed to `correlation`, `covariance`, or `precision` of a vector distrib such as
#' \code{\link{mvgaussian1_distrib}} or \code{\link{mvgaussian2_distrib}}, or to `correlation` of a copula such as
#' \code{\link{gaussian_copula}}.
#'
#' In \eqn{d} dimensions, the entries of the matrix depend on the argument that receives the structure:
#' - As `correlation`: \eqn{R_{jj} = 1} and \eqn{R_{jk} = R_{kj} \in (-1, 1)} for \eqn{j \ne k}.
#' - As `covariance`: \eqn{\Sigma_{jk} = \Sigma_{kj}}, any symmetric positive definite matrix.
#' - As `precision`: \eqn{Q_{jk} = Q_{kj}}, any symmetric positive definite matrix.
#'
#' The parameters are `cor[a, b]` for each pair of columns `a` and `b`; `covariance[a]` for each column and
#' `covariance[a, b]` for each pair; or `precision[a]` and `precision[a, b]`. `fitted()` and `predict()` give the entries of
#' the matrix under these names. The coefficients of their equations are on scales without bounds, on which every value
#' gives a positive definite matrix, and `summary()` writes the scale beside the name:
#' - `cor[a, b], rhobit link`: the hyperbolic arctangent of the correlation. For columns after the first the title is
#'   `cor[b, c | a], rhobit link`, and the number is that of the partial correlation of `b` and `c` given the columns
#'   before `b` in the response (Joe, 2006). With \eqn{u_{jk}} the number of the columns \eqn{k < j}, the correlation matrix
#'   is \eqn{R = L L^\top}, where \eqn{L_{jk} = \tanh(u_{jk}) \prod_{l < k} \operatorname{sech}(u_{jl})} and
#'   \eqn{L_{jj} = \prod_{l < j} \operatorname{sech}(u_{jl})}.
#' - `covariance[a], Cholesky scale`: \eqn{\log L_{jj}} for a column and \eqn{L_{jk}} for the pair of columns
#'   \eqn{k < j}, where \eqn{L} is the lower triangular matrix with \eqn{\Sigma = L L^\top} (Pinheiro and Bates, 1996). The
#'   number of `covariance[b | a]` is the logarithm of the standard deviation of `b` given the columns before it, and that
#'   of `covariance[b, c | a]` is the covariance of `b` and `c` given the columns before `b`, divided by the standard
#'   deviation of `b` given the same columns.
#' - `precision[a], Cholesky scale`: the same numbers of the matrix \eqn{L} with \eqn{Q = L L^\top}. They have no
#'   conditional meaning, and the title has no bar.
#'
#' As `precision`, `unstructured_matrix()` is allowed for a response, never for random effects or coefficients.
#'
#' @return An unstructured matrix structure for `correlation`, `covariance`, or `precision` of a vector distrib
#'   or copula.
#' @references
#' Pinheiro, J. C. and Bates, D. M. (1996). Unconstrained parametrizations for variance-covariance matrices.
#' *Statistics and Computing*, 6(3), 289--296. \doi{10.1007/bf00140873}
#'
#' Joe, H. (2006). Generating random correlation matrices based on partial correlations. *Journal of Multivariate
#' Analysis*, 97(10), 2177--2189. \doi{10.1016/j.jmva.2005.05.010}
#' @seealso \code{\link{ar1_matrix}}, \code{\link{diagonal_matrix}}, \code{\link{common_scale_matrix}},
#'   \code{\link{mvgaussian1_distrib}}, \code{\link{mvgaussian2_distrib}}
#' @examples
#' unstructured_matrix()
#' mvgaussian1_distrib(correlation = unstructured_matrix())
#' @export
unstructured_matrix <- function() {
  exact_arguments("unstructured_matrix")
  structure_class(name = "unstructured_matrix", values = list())
}

#' First-order autoregressive correlation structure
#'
#' Builds a first-order autoregressive correlation structure, in which the correlation decreases as a power of the
#' distance between indices.
#' It is passed to `correlation` of a vector distrib, a copula, or \code{\link{common_scale_matrix}}.
#'
#' In \eqn{d} dimensions, the entries of the correlation matrix \eqn{R} for \eqn{j, k \in \{1, \dots, d\}} are
#' (Jennrich and Schluchter, 1986)
#' \deqn{R_{jk} = \rho^{|j - k|},}
#' where \eqn{\rho \in (-1, 1)} is the correlation parameter `cor`, mapped to the real line by
#' \code{\link{rhobit_link}} (\eqn{\theta = \operatorname{atanh}\rho}).
#'
#' @return A first-order autoregressive correlation structure for a vector distrib, a copula, or
#'   \code{\link{common_scale_matrix}}.
#' @references
#' Jennrich, R. I. and Schluchter, M. D. (1986). Unbalanced repeated-measures models with structured covariance
#' matrices. *Biometrics*, 42(4), 805--820. \doi{10.2307/2530695}
#' @seealso \code{\link{toeplitz_matrix}}, \code{\link{compound_symmetry_matrix}}, \code{\link{unstructured_matrix}},
#'   \code{\link{common_scale_matrix}}, \code{\link{mvgaussian1_distrib}}
#' @examples
#' ar1_matrix()
#' mvgaussian1_distrib(correlation = ar1_matrix())
#' @export
ar1_matrix <- function() {
  exact_arguments("ar1_matrix")
  structure_class(name = "ar1_matrix", values = list())
}

#' Compound-symmetry correlation structure
#'
#' Builds a compound-symmetry correlation structure, which assigns the same correlation to every pair of distinct
#' indices.
#' It is passed to `correlation` of a vector distrib, a copula, or \code{\link{common_scale_matrix}}.
#'
#' In \eqn{d} dimensions, the entries of the correlation matrix \eqn{R} for \eqn{j, k \in \{1, \dots, d\}} are
#' (Jennrich and Schluchter, 1986)
#' \deqn{R_{jj} = 1, \quad R_{jk} = \rho \quad (j \ne k),}
#' where, for \eqn{d \ge 2} and \eqn{a = -1 / (d - 1)}, \eqn{\rho \in (a, 1)} is the correlation parameter `cor`,
#' mapped to \eqn{\theta \in (-\infty, \infty)} by \eqn{\theta = \log\bigl((\rho - a) / (1 - \rho)\bigr)} (so
#' \eqn{\rho = a + (1 - a) / (1 + e^{-\theta})}).
#'
#' @return A compound-symmetry correlation structure for a vector distrib, a copula, or
#'   \code{\link{common_scale_matrix}}.
#' @references
#' Jennrich, R. I. and Schluchter, M. D. (1986). Unbalanced repeated-measures models with structured covariance
#' matrices. *Biometrics*, 42(4), 805--820. \doi{10.2307/2530695}
#' @seealso \code{\link{ar1_matrix}}, \code{\link{toeplitz_matrix}}, \code{\link{unstructured_matrix}},
#'   \code{\link{common_scale_matrix}}, \code{\link{mvgaussian1_distrib}}
#' @examples
#' compound_symmetry_matrix()
#' common_scale_matrix(correlation = compound_symmetry_matrix())
#' @export
compound_symmetry_matrix <- function() {
  exact_arguments("compound_symmetry_matrix")
  structure_class(name = "compound_symmetry_matrix", values = list())
}

#' Toeplitz correlation structure
#'
#' Builds a Toeplitz correlation structure, which assigns one correlation to each distance between indices.
#' It is passed to `correlation` of a vector distrib, a copula, or \code{\link{common_scale_matrix}}.
#'
#' In \eqn{d} dimensions, the entries of the correlation matrix \eqn{R} for \eqn{j, k \in \{1, \dots, d\}} are
#' \deqn{R_{jj} = 1, \quad R_{jk} = \rho_{|j - k|} \quad (j \ne k),}
#' where \eqn{\rho_m} is the correlation at distance \eqn{m \in \{1, \dots, d - 1\}}.
#' When \eqn{d = 2}, the parameter is `cor[a, b]`, for the columns `a` and `b`, with \code{\link{rhobit_link}}
#' (\eqn{\rho_1 = \tanh \theta}).
#' When \eqn{d > 2}, the parameters are `cor[lag 1]`, ..., `cor[lag d - 1]`, written `cor[lag1]` or `cor[1]` in a formula.
#' `fitted()` and `predict()` give \eqn{\rho_k} under the name `cor[lag k]`. The coefficients of its equation are those of
#' \eqn{\theta_k = \operatorname{atanh}(\varphi_k)}, where \eqn{\varphi_k \in (-1, 1)} is the lag-\eqn{k} partial
#' autocorrelation (the correlation between \eqn{Y_j} and \eqn{Y_{j + k}} conditional on
#' \eqn{Y_{j + 1}, \dots, Y_{j + k - 1}} in a stationary Gaussian sequence with correlation matrix \eqn{R}).
#' Setting \eqn{\rho_1 = \varphi_1} and \eqn{\phi_{1, 1} = \varphi_1}, the correlations follow the Durbin-Levinson
#' recursion for \eqn{k = 2, \dots, d - 1} (Durbin, 1960):
#' \deqn{\rho_k = \sum_{j = 1}^{k - 1} \phi_{k - 1, j} \rho_{k - j} + \varphi_k \prod_{j = 1}^{k - 1} (1 - \varphi_j^2),}
#' with \eqn{\phi_{k, k} = \varphi_k} and \eqn{\phi_{k, j} = \phi_{k - 1, j} - \varphi_k \phi_{k - 1, k - j}} for
#' \eqn{1 \le j < k}.
#'
#' @return A Toeplitz correlation structure for a vector distrib, a copula, or \code{\link{common_scale_matrix}}.
#' @references
#' Durbin, J. (1960). The fitting of time-series models. *Revue de l'Institut International de Statistique / Review of
#' the International Statistical Institute*, 28(3), 233--243. \doi{10.2307/1401322}
#' @seealso \code{\link{ar1_matrix}}, \code{\link{compound_symmetry_matrix}}, \code{\link{unstructured_matrix}},
#'   \code{\link{common_scale_matrix}}, \code{\link{mvgaussian1_distrib}}
#' @examples
#' toeplitz_matrix()
#' mvgaussian1_distrib(correlation = toeplitz_matrix())
#' @export
toeplitz_matrix <- function() {
  exact_arguments("toeplitz_matrix")
  structure_class(name = "toeplitz_matrix", values = list())
}

#' Diagonal matrix structure
#'
#' Builds a diagonal matrix structure, whose off-diagonal entries are all zero.
#' It is passed to `covariance` of a vector distrib such as \code{\link{mvgaussian1_distrib}}, or to `precision` of
#' a vector distrib such as \code{\link{mvgaussian2_distrib}} for a response.
#'
#' In \eqn{d} dimensions, the entries depend on the argument that receives the structure:
#' - As `covariance` with scales \eqn{\sigma_1, \dots, \sigma_d > 0} (`sd[<name>]`; `scale[<name>]` when the distrib is not Gaussian):
#'   \deqn{\Sigma_{jj} = \sigma_j^2, \quad \Sigma_{jk} = 0 \quad (j \ne k).}
#' - As `precision` with precisions \eqn{\tau_1, \dots, \tau_d > 0} (`precision[<name>]`, mapped by
#'   \code{\link{log_link}}):
#'   \deqn{Q_{jj} = \tau_j, \quad Q_{jk} = 0 \quad (j \ne k).}
#'
#' As `precision`, `diagonal_matrix()` is allowed for a response, never for random effects or coefficients, and
#' `precision[<name>]` cannot have explanatory variables in \code{\link{laplace_model}}.
#'
#' @return A diagonal matrix structure for `covariance` or `precision` of a vector distrib.
#' @seealso \code{\link{scaled_identity_matrix}}, \code{\link{common_scale_matrix}}, \code{\link{unstructured_matrix}},
#'   \code{\link{mvgaussian1_distrib}}, \code{\link{mvgaussian2_distrib}}
#' @examples
#' diagonal_matrix()
#' mvgaussian1_distrib(covariance = diagonal_matrix())
#' @export
diagonal_matrix <- function() {
  exact_arguments("diagonal_matrix")
  structure_class(name = "diagonal_matrix", values = list())
}

#' Scaled identity matrix structure
#'
#' Builds a scaled identity covariance structure, which gives every dimension the same scale and zero correlation.
#' It is passed to `covariance` of a vector distrib such as \code{\link{mvgaussian1_distrib}}.
#'
#' In \eqn{d} dimensions with common scale \eqn{\sigma > 0} (`sd`, or `scale` when the distrib is not Gaussian), the entries of the covariance (or scale) matrix
#' \eqn{\Sigma} for \eqn{j, k \in \{1, \dots, d\}} are
#' \deqn{\Sigma_{jj} = \sigma^2, \quad \Sigma_{jk} = 0 \quad (j \ne k).}
#'
#' @return A scaled identity covariance structure for a vector distrib.
#' @seealso \code{\link{diagonal_matrix}}, \code{\link{common_scale_matrix}}, \code{\link{unstructured_matrix}},
#'   \code{\link{mvgaussian1_distrib}}, \code{\link{mvstudent_t1_distrib}}
#' @examples
#' scaled_identity_matrix()
#' mvgaussian1_distrib(covariance = scaled_identity_matrix())
#' @export
scaled_identity_matrix <- function() {
  exact_arguments("scaled_identity_matrix")
  structure_class(name = "scaled_identity_matrix", values = list())
}

#' Common-scale covariance matrix structure
#'
#' Builds a covariance structure that combines one shared scale for all dimensions with a correlation matrix.
#' It is passed to `covariance` of a vector distrib such as \code{\link{mvgaussian1_distrib}}.
#'
#' In \eqn{d} dimensions with common scale \eqn{\sigma > 0} (`sd`, or `scale` when the distrib is not Gaussian) and correlation matrix \eqn{R} given by
#' `correlation`, the entries of the covariance (or scale) matrix \eqn{\Sigma} for \eqn{j, k \in \{1, \dots, d\}} are
#' \deqn{\Sigma_{jk} = \sigma^2 R_{jk}.}
#'
#' @param correlation Correlation structure built by \code{\link{unstructured_matrix}}, \code{\link{ar1_matrix}},
#'   \code{\link{compound_symmetry_matrix}}, \code{\link{toeplitz_matrix}}, or \code{\link{graph_matrix}}. Other matrix
#'   structures are refused, and \code{\link{graph_matrix}} is refused when the structure is used in penalties.
#'
#' @return A common-scale covariance structure for a vector distrib.
#' @seealso \code{\link{scaled_identity_matrix}}, \code{\link{diagonal_matrix}}, \code{\link{unstructured_matrix}},
#'   \code{\link{compound_symmetry_matrix}}, \code{\link{mvgaussian1_distrib}}
#' @examples
#' common_scale_matrix()
#' common_scale_matrix(correlation = compound_symmetry_matrix())
#' @export
common_scale_matrix <- function(correlation = unstructured_matrix()) {
  exact_arguments("common_scale_matrix")
  correlation <- check_structure(correlation, "correlation", "`common_scale_matrix()`")
  structure_class(name = "common_scale_matrix", values = list(correlation = correlation))
}

#' Random walk precision structure
#'
#' Builds a random walk precision structure for a law of coefficients in `penalized()` or
#' \code{\link{joint_penalized}}.
#' It is passed to `precision` of \code{\link{mvgaussian2_distrib}}, and is never allowed for a response or for random
#' effects.
#'
#' With scalar precision \eqn{\tau > 0} (`precision`, mapped by \code{\link{log_link}}), the entries of the precision
#' matrix \eqn{Q} are
#' \deqn{Q_{jk} = \tau K_{jk},}
#' where \eqn{K = D^\top D} and \eqn{D} is the \eqn{(d - r) \times d} matrix of forward differences of order
#' \eqn{r =} `order`: \eqn{(Db)_j = b_{j + 1} - b_j} for \eqn{r = 1}, \eqn{b_{j + 2} - 2 b_{j + 1} + b_j} for
#' \eqn{r = 2}, and \eqn{b_{j + 3} - 3 b_{j + 2} + 3 b_{j + 1} - b_j} for \eqn{r = 3} (Besag and Kooperberg, 1995;
#' Fahrmeir and Lang, 2001).
#' Because \eqn{K} has rank \eqn{d - r}, the penalty \eqn{\frac{\tau}{2} b^\top K b} defines an improper law that is
#' flat on polynomials of degree less than \eqn{r}.
#'
#' @param order Whole number from `1` to `3`: the order of the random walk.
#'
#' @return A random walk precision structure for \code{\link{mvgaussian2_distrib}} in \code{\link{penalized}}
#'   or \code{\link{joint_penalized}}.
#' @references
#' Besag, J. and Kooperberg, C. (1995). On conditional and intrinsic autoregressions. *Biometrika*, 82(4), 733--746.
#' \doi{10.1093/biomet/82.4.733}
#'
#' Fahrmeir, L. and Lang, S. (2001). Bayesian inference for generalized additive mixed models based on Markov random
#' field priors. *Journal of the Royal Statistical Society Series C: Applied Statistics*, 50(2), 201--220.
#' \doi{10.1111/1467-9876.00229}
#' @seealso \code{\link{known_matrix}}, \code{\link{mvgaussian2_distrib}}, \code{\link{joint_penalized}},
#'   \code{\link{laplace_model}}
#' @examples
#' random_walk_matrix(order = 1)
#' mvgaussian2_distrib(precision = random_walk_matrix(order = 2))
#' @export
random_walk_matrix <- function(order = 1) {
  exact_arguments("random_walk_matrix")
  order <- check_number(order, "order", "`random_walk_matrix()`", lower = 1, upper = 3, whole = TRUE)
  structure_class(name = "random_walk_matrix", values = list(order = order))
}

#' Known precision matrix structure
#'
#' Builds a precision structure with a fixed symmetric matrix scaled by an estimated scalar precision for a law of
#' coefficients in `penalized()` or \code{\link{joint_penalized}}.
#' It is passed to `precision` of \code{\link{mvgaussian2_distrib}}, and is never allowed for a response or for random
#' effects.
#'
#' With the symmetric \eqn{d \times d} matrix \eqn{K} given by `matrix` and scalar precision \eqn{\tau > 0} (`precision`,
#' mapped by \code{\link{log_link}}), the entries of the precision matrix \eqn{Q} for \eqn{j, k \in \{1, \dots, d\}} are
#' (Henderson, 1975; Besag, York and Mollié, 1991)
#' \deqn{Q_{jk} = \tau K_{jk}.}
#'
#' @param matrix Square symmetric matrix \eqn{K} of finite numbers with at least one row. It has no default.
#'   Non-symmetric matrices are refused.
#'
#' @return A known-matrix precision structure for \code{\link{mvgaussian2_distrib}} in \code{\link{penalized}}
#'   or \code{\link{joint_penalized}}.
#' @references
#' Henderson, C. R. (1975). Best linear unbiased estimation and prediction under a selection model. *Biometrics*, 31(2),
#' 423--447. \doi{10.2307/2529430}
#'
#' Besag, J., York, J. and Mollié, A. (1991). Bayesian image restoration, with two applications in spatial statistics.
#' *Annals of the Institute of Statistical Mathematics*, 43(1), 1--20. \doi{10.1007/bf00116466}
#' @seealso \code{\link{random_walk_matrix}}, \code{\link{mvgaussian2_distrib}}, \code{\link{joint_penalized}},
#'   \code{\link{laplace_model}}
#' @examples
#' known_matrix(matrix = diag(3))
#' @export
known_matrix <- function(matrix) {
  exact_arguments("known_matrix")
  where <- "`known_matrix()`"
  if (missing(matrix)) {
    stop_laplace("missing_argument", "`matrix` is required.", where = where, argument = "matrix")
  }
  ok <- is.matrix(matrix) &&
    is.numeric(matrix) &&
    nrow(matrix) > 0L &&
    nrow(matrix) == ncol(matrix) &&
    all(is.finite(matrix)) &&
    isSymmetric(unname(matrix))
  if (!ok) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`matrix` must be a square symmetric matrix of finite numbers.",
      where = where,
      argument = "matrix"
    )
  }
  structure_class(name = "known_matrix", values = list(matrix = matrix))
}

#' Factor covariance structure
#'
#' Builds a factor covariance structure made of loadings on common factors plus a diagonal matrix of residual variances.
#' It is passed to `covariance` of a vector distrib such as \code{\link{mvgaussian1_distrib}} for a response, and is
#' refused in random effects and penalties.
#'
#' For \eqn{d} responses and \eqn{q \le d} common factors (`factors`), let \eqn{\Lambda} be the \eqn{d \times q}
#' loading matrix (`loading[<response>, factor <m>]`) with \eqn{\Lambda_{im} = 0} for \eqn{m > i} and
#' \eqn{\Lambda_{ii} > 0} (mapped by \code{\link{log_link}}, while entries with \eqn{m < i} use
#' \code{\link{identity_link}}), and let \eqn{\psi_1, \dots, \psi_d > 0} be the standard deviations of what the factors do
#' not explain (`residual_sd[<response>]`, or `residual_scale[<response>]` when the distrib is not Gaussian, mapped by \code{\link{log_link}}), also called unique standard deviations.
#' The loadings held at 0 make the factors unique, since a rotation of the factors gives the same \eqn{\Sigma}: the first
#' response reads the first factor only, the second response the first two. `summary()` writes `0 (fixed)` beside them.
#' With one factor the loadings are `loading[<response>]`. With more, a formula has `loading[<response>, factor1]` for
#' `loading[<response>, factor 1]`.
#' The entries of the covariance (or scale) matrix \eqn{\Sigma} for \eqn{i, j \in \{1, \dots, d\}} are (Jennrich and
#' Schluchter, 1986)
#' \deqn{\Sigma_{ij} = \sum_{m = 1}^{\min(i, j, q)} \Lambda_{im} \Lambda_{jm} + \delta_{ij} \psi_i^2,}
#' where \eqn{\delta_{ij} = 1} when \eqn{i = j} and \eqn{\delta_{ij} = 0} when \eqn{i \ne j}.
#' This is the covariance matrix of \eqn{y_i = \mu_i + \sum_m \Lambda_{im} f_m + \varepsilon_i}, where the factors
#' \eqn{f_m} are not observed, have variance 1 and are uncorrelated, and \eqn{\varepsilon_i} has standard deviation
#' \eqn{\psi_i}: a loading is the change of the response for a change of one standard deviation of the factor, and
#' \eqn{\sum_m \Lambda_{im}^2 / \Sigma_{ii}} is the share of the variance of the response that the factors explain.
#' Variance-covariance identifiability requires Ledermann's bound \eqn{(d - q)^2 \ge d + q} (Ledermann, 1937); at
#' \eqn{q = d}, \eqn{\psi_1, \dots, \psi_d} cannot be separated from \eqn{\Lambda}.
#'
#' @param factors Whole number of at least `1`: the number of common factors \eqn{q}. It has no default. Values greater
#'   than the number of responses are refused by \code{\link{laplace_model}}.
#'
#' @return A factor covariance structure for a vector distrib.
#' @references
#' Jennrich, R. I. and Schluchter, M. D. (1986). Unbalanced repeated-measures models with structured covariance
#' matrices. *Biometrics*, 42(4), 805--820. \doi{10.2307/2530695}
#'
#' Ledermann, W. (1937). On the rank of the reduced correlational matrix in multiple-factor analysis. *Psychometrika*,
#' 2(2), 85--93. \doi{10.1007/bf02288062}
#' @seealso \code{\link{diagonal_matrix}}, \code{\link{unstructured_matrix}}, \code{\link{mvgaussian1_distrib}},
#'   \code{\link{mvstudent_t1_distrib}}, \code{\link{laplace_model}}
#' @examples
#' factor_matrix(factors = 2)
#' mvgaussian1_distrib(covariance = factor_matrix(factors = 2))
#' @export
factor_matrix <- function(factors) {
  exact_arguments("factor_matrix")
  where <- "`factor_matrix()`"
  check_required(missing(factors), "factors", where)
  factors <- check_number(factors, "factors", where, lower = 1, whole = TRUE)
  structure_class(name = "factor_matrix", values = list(factors = factors))
}

#' Graph correlation structure
#'
#' Builds a correlation structure in which zeros are placed in the correlation matrix or in its inverse for every pair of
#' responses, or of random effects, that is not in `edges`.
#' It is passed to `correlation` of \code{\link{gaussian_copula}}, \code{\link{student_t_copula}}, or a vector distrib
#' such as \code{\link{mvgaussian1_distrib}}, for several responses or for random effects.
#'
#' In \eqn{d} dimensions, let \eqn{E} be the set of pairs in `edges`, and let \eqn{R} be the \eqn{d \times d} correlation
#' matrix with diagonal entries \eqn{R_{jj} = 1}.
#' Each pair in `edges` has an unconstrained parameter \eqn{\theta_{(ij)} \in (-\infty, \infty)} (\eqn{i > j}), ordered
#' row by row in the strict lower triangle regardless of the order in `edges`.
#' These parameters fill a unit lower-triangular matrix \eqn{T} (\eqn{T_{ii} = 1}) with \eqn{T_{ij} = \theta_{(ij)}} for
#' \eqn{(i, j) \in E} and \eqn{T_{ij} = -\sum_{l < j} T_{il} T_{jl}} for \eqn{(i, j) \notin E} (\eqn{i > j}).
#' Setting \eqn{L_{ij} = T_{ij} / \sqrt{\sum_{l \le i} T_{il}^2}} gives a correlation matrix \eqn{C = L L^\top} with
#' zeros off \eqn{E}.
#' When `zeros_in_inverse` is `FALSE`, \eqn{R = C} satisfies
#' \deqn{R_{jk} = 0 \quad \text{for } j \ne k \text{ and } (j, k) \notin E,}
#' so two responses outside `edges` are uncorrelated (Chaudhuri, Drton and Richardson, 2007).
#' The parameters are `cor[a, b]`, one for each pair in `edges`.
#' `fitted()` and `predict()` give the correlations under these names.
#' `summary()` writes `Cholesky scale` beside the name of an equation, whose coefficients are those of
#' \eqn{\theta_{(ij)}}.
#' \eqn{\theta_{(ij)}} has the sign of the partial correlation of the pair given the columns before both, and is zero
#' when that partial correlation is zero.
#' When `zeros_in_inverse` is `TRUE`, let
#' \eqn{D = \operatorname{diag}\bigl(\sqrt{(C^{-1})_{11}}, \dots, \sqrt{(C^{-1})_{dd}}\bigr)}.
#' Then \eqn{R = D^{-1} C^{-1} D^{-1}} has unit diagonal, and \eqn{R^{-1} = D C D} satisfies
#' \deqn{(R^{-1})_{jk} = 0 \quad \text{for } j \ne k \text{ and } (j, k) \notin E,}
#' so two responses outside `edges` have zero partial correlation given the other responses (Dempster, 1972).
#' With \code{\link{mvgaussian1_distrib}} and \code{\link{gaussian_copula}} they are then independent given the others.
#' With a Student t or a power exponential law, and with \code{\link{student_t_copula}}, only the partial correlation is
#' zero.
#' In a copula, \eqn{R} is the matrix of the correlations between the scores of the responses.
#' The parameters are `precision_correlation[a, b]`, one for each pair in `edges`, and their values are the
#' \eqn{\theta_{(ij)}}, which are not correlations.
#' `summary()` gives the correlations of all the pairs, and `predict()` gives them with \code{\link{correlation_values}}.
#'
#' For random effects, what is said here of the responses holds for the effects of a group.
#' `graph_matrix()` is refused in penalties.
#'
#' @param edges List of character vectors of length `2`, each naming a distinct pair of responses, such as `list(c("a",
#'   "b"), c("b", "c"))`. For the effects of one `random()` term the names are its columns, such as `"(Intercept)"` and
#'   `"x"`. In \code{\link{joint_random}} they are the equation and the column, such as `"mu:(Intercept)"` and `"mu:x"`.
#'   It has no default. Self-loops, duplicate pairs, and names that are not in the model are refused.
#' @param zeros_in_inverse If `TRUE`, zeros are placed in the inverse correlation matrix \eqn{R^{-1}}. If `FALSE`,
#'   zeros are placed in \eqn{R}. When fitting, `TRUE` is refused in \code{\link{student_t_copula}} of random effects,
#'   and in \code{\link{gaussian_copula}} of random effects unless all of them have \code{\link{gaussian1_distrib}}.
#'
#' @return A graph correlation structure for a copula or a vector distrib.
#' @references
#' Dempster, A. P. (1972). Covariance selection. *Biometrics*, 28(1), 157--175. \doi{10.2307/2528966}
#'
#' Chaudhuri, S., Drton, M. and Richardson, T. S. (2007). Estimation of a covariance matrix with zeros. *Biometrika*,
#' 94(1), 199--216. \doi{10.1093/biomet/asm007}
#' @seealso \code{\link{unstructured_matrix}}, \code{\link{common_scale_matrix}}, \code{\link{mvgaussian1_distrib}},
#'   \code{\link{laplace_model}}
#' @examples
#' graph_matrix(edges = list(c("a", "b"), c("b", "c")))
#' graph_matrix(edges = list(c("a", "b"), c("b", "c")), zeros_in_inverse = TRUE)
#'
#' # the random intercept of `mu` is correlated with the slope of `mu` and with the intercept of `sigma`, which are not
#' # correlated with each other
#' joint_random(
#'   block = "u",
#'   distrib = gaussian_copula(
#'     correlation = graph_matrix(
#'       edges = list(
#'         c("mu:(Intercept)", "mu:x"),
#'         c("mu:(Intercept)", "sigma:(Intercept)")
#'       )
#'     )
#'   )
#' )
#' @export
graph_matrix <- function(edges, zeros_in_inverse = FALSE) {
  exact_arguments("graph_matrix")
  where <- "`graph_matrix()`"
  check_required(missing(edges), "edges", where)
  refuse <- function(code, sentence) stop_laplace(code, sentence, where = where, argument = "edges")
  if (!is.list(edges)) {
    refuse("invalid_value", "`edges` must be a list of pairs of names, `list(c(\"a\", \"b\"))`.")
  }
  for (e in edges) {
    if (!is.character(e) || length(e) != 2L || anyNA(e)) {
      refuse("invalid_value", "each element of `edges` must be two names, `c(\"a\", \"b\")`.")
    }
    if (e[1L] == e[2L]) {
      refuse("invalid_value", paste0("`", e[1L], "` is joined to itself in `edges`."))
    }
  }
  twice <- anyDuplicated(lapply(edges, sort))
  if (twice > 0L) {
    refuse("conflict", paste0("the pair ", quoted(sort(edges[[twice]])), " is given twice in `edges`."))
  }
  zeros_in_inverse <- check_flag(zeros_in_inverse, "zeros_in_inverse", where)
  structure_class(name = "graph_matrix", values = list(edges = edges, zeros_in_inverse = zeros_in_inverse))
}

structure_table <- list(
  correlation = c("unstructured_matrix", "ar1_matrix", "compound_symmetry_matrix", "toeplitz_matrix", "graph_matrix"),
  covariance = c(
    "unstructured_matrix", "diagonal_matrix", "common_scale_matrix", "scaled_identity_matrix", "factor_matrix"
  ),
  precision = c("random_walk_matrix", "known_matrix", "unstructured_matrix", "diagonal_matrix")
)

check_structure <- function(x, argument, where) {
  allowed <- structure_table[[argument]]
  check_object(x, structure_class, argument, where, paste0(allowed[1L], "()"))
  if (!(x@name %in% allowed)) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", argument, "` cannot be `", x@name, "()`."),
      remedy = paste0("Use one of ", quoted(paste0(allowed, "()")), "."),
      where = where,
      argument = argument
    )
  }
  x
}

# The parameters of a correlation matrix: `cor[a, b]` when there are two columns, `cor` when one number is for all the
# pairs, one `cor[a, b]` for each pair of an unstructured matrix or for each pair joined by a graph, and `cor[lag 1]`,
# `cor[lag 2]`, ... for the distances of a Toeplitz matrix. The links say what a partial correlation is given.
correlation_parameters <- function(struct, columns) {
  nm <- struct@name
  d <- length(columns)
  one <- if (d == 2L) indexed_name("cor", columns) else "cor"
  if (nm == "graph_matrix") {
    base <- if (struct@values$zeros_in_inverse) "precision_correlation" else "cor"
    use <- joined_pairs(struct, columns)
    # the ratio of two numbers of the Cholesky factor, with the sign of the partial correlation
    texts <- sub("rhobit link", "Cholesky scale", pair_texts(columns)[use], fixed = TRUE)
    stats::setNames(texts, sub("^cor", base, pair_names(columns)[use]))
  } else if (nm == "unstructured_matrix") {
    if (d == 1L) c(cor = "rhobit link") else stats::setNames(pair_texts(columns), pair_names(columns))
  } else if (nm == "ar1_matrix") {
    stats::setNames("rhobit link", one)
  } else if (nm == "compound_symmetry_matrix") {
    stats::setNames(if (d > 1L) paste0("logit link on (", format(-1 / (d - 1), digits = 4L), ", 1)") else "logit link", one)
  } else {
    if (d <= 2L) {
      stats::setNames("rhobit link", one)
    } else {
      lags <- paste("lag", seq_len(d - 1L))
      given <- vapply(seq_along(lags), function(k) paste(lags[seq_len(k - 1L)], collapse = ", "), "")
      stats::setNames(paste0("rhobit link", ifelse(nzchar(given), paste0(" given ", given), "")), paste0("cor[", lags, "]"))
    }
  }
}

# The pairs of columns by the rows of the lower triangle, the order of the library.
column_pairs <- function(columns) {
  unlist(lapply(seq_along(columns)[-1L], function(j) lapply(seq_len(j - 1L), function(i) c(i, j))), recursive = FALSE)
}

# Which of the pairs of columns a graph joins.
joined_pairs <- function(struct, columns) {
  joined <- vapply(struct@values$edges, function(e) paste(sort(match(e, columns)), collapse = " "), "")
  which(vapply(column_pairs(columns), paste, "", collapse = " ") %in% joined)
}

pair_names <- function(columns) vapply(column_pairs(columns), function(p) indexed_name("cor", columns[p]), "")

# An unstructured correlation is estimated through the rhobit of the correlation of each pair given the columns before it.
pair_texts <- function(columns) {
  vapply(column_pairs(columns), function(p) {
    paste0("rhobit link", if (p[1L] > 1L) paste0(" given ", paste(columns[seq_len(p[1L] - 1L)], collapse = ", ")))
  }, "")
}

# The free numbers of the library, by the rows of the lower triangle, from the correlations in the same order; NULL when
# the matrix of these is not positive definite.
free_correlations <- function(r) {
  d <- (1 + sqrt(1 + 8 * length(r))) / 2
  m <- diag(d)
  m[upper.tri(m)] <- r
  u <- tryCatch(chol(m), error = function(e) NULL)
  if (is.null(u)) return(NULL)
  left <- sqrt(1 - apply(u^2, 2L, cumsum) + u^2)  # what the rows above leave
  atanh((u / left)[upper.tri(u)])
}

# The same for a Toeplitz matrix, from the correlation at each distance: the partial ones given the columns in between.
free_lag_correlations <- function(r) {
  m <- stats::toeplitz(c(1, r))
  if (is.null(tryCatch(chol(m), error = function(e) NULL))) return(NULL)
  vapply(seq_along(r), function(k) atanh(-stats::cov2cor(solve(m[seq_len(k + 1L), seq_len(k + 1L)]))[1L, k + 1L]), 0)
}

# The numbers of the Cholesky factor of a free covariance or precision matrix, by its rows, which is the order of the
# library: each has the name of the entry of the matrix in its place. In a covariance it is a conditional quantity given
# the columns before; in a precision it is not.
cholesky_parameters <- function(base, columns) {
  at <- unlist(lapply(seq_along(columns), function(j) lapply(seq_len(j), function(i) unique(c(i, j)))), recursive = FALSE)
  given <- vapply(at, function(p) paste(columns[seq_len(p[1L] - 1L)], collapse = ", "), "")
  text <- paste0("Cholesky scale", ifelse(base == "covariance" & nzchar(given), paste0(" given ", given), ""))
  stats::setNames(text, vapply(at, function(p) indexed_name(base, columns[p]), ""))
}

# The entries of L L' and their standard errors, from the numbers `theta` of L by rows, the diagonal as logarithms: each
# is a vector over the rows of the data. `covariance(p, q)` is that of two of the numbers; without it there are no errors.
cholesky_entries <- function(theta, covariance = NULL) {
  d <- (sqrt(1 + 8 * length(theta)) - 1) / 2
  at <- cbind(rep(seq_len(d), seq_len(d)), sequence(seq_len(d)))
  place <- matrix(0L, d, d)
  place[at] <- seq_along(theta)
  l <- lapply(seq_along(theta), function(k) if (at[k, 1L] == at[k, 2L]) exp(theta[[k]]) else theta[[k]])
  lapply(seq_along(theta), function(k) {
    i <- at[k, 1L]
    j <- at[k, 2L]
    value <- Reduce(`+`, lapply(seq_len(j), function(b) l[[place[i, b]]] * l[[place[j, b]]]))
    if (is.null(covariance)) return(list(value = value))
    slope <- list()
    for (b in seq_len(j)) {
      for (one in list(c(i, j), c(j, i))) {
        p <- place[one[1L], b]
        own <- l[[place[one[2L], b]]] * if (one[1L] == b) l[[p]] else 1
        slope[[as.character(p)]] <- own + (slope[[as.character(p)]] %||% 0)
      }
    }
    variance <- 0
    for (p in names(slope)) {
      for (q in names(slope)) variance <- variance + slope[[p]] * slope[[q]] * covariance(as.integer(p), as.integer(q))
    }
    list(value = value, se = sqrt(variance))
  })
}

# The numbers `theta` from the entries, NULL when the matrix is not positive definite.
cholesky_numbers <- function(entries) {
  d <- (sqrt(1 + 8 * length(entries)) - 1) / 2
  m <- matrix(0, d, d)
  m[upper.tri(m, diag = TRUE)] <- entries
  u <- tryCatch(chol(m), error = function(e) NULL)
  if (is.null(u)) return(NULL)
  diag(u) <- log(diag(u))
  u[upper.tri(u, diag = TRUE)]
}

has_numbered_coordinates <- function(distrib, base) {
  struct <- distrib@matrix[[1L]]
  if (struct@name == "common_scale_matrix") {
    struct <- struct@values$correlation
  }
  base == "covariance" || struct@name %in% c("unstructured_matrix", "toeplitz_matrix")
}

matrix_parameters <- function(distrib, columns) {
  d <- length(columns)
  mat_kind <- names(distrib@matrix)[1L]
  struct <- distrib@matrix[[1L]]
  if (mat_kind == "precision") {
    return(switch(
      struct@name,
      unstructured_matrix = cholesky_parameters("precision", columns),
      # the library estimates the logarithm of the square root of each precision
      diagonal_matrix = stats::setNames(rep("log link of the square root", d), paste0("precision[", columns, "]")),
      c(precision = "log link")
    ))
  }
  # one scale for all takes one link; the lists of links have been refused
  size <- scale_name(distrib@links)
  common <- stats::setNames(if (is.list(distrib@links[[size]])) "" else link_text(distrib@links[[size]]), size)
  sds <- vapply(columns, function(col) link_text(link_of_response(distrib@links[[size]], col, log_link())), character(1))
  names(sds) <- paste0(size, "[", columns, "]")
  if (mat_kind == "correlation") {
    c(sds, correlation_parameters(struct, columns))
  } else {
    nm <- struct@name
    if (nm == "unstructured_matrix") {
      cholesky_parameters("covariance", columns)
    } else if (nm == "diagonal_matrix") {
      sds
    } else if (nm == "factor_matrix") {
      factor_parameters(struct@values$factors, columns, size)
    } else if (nm == "common_scale_matrix") {
      c(common, correlation_parameters(struct@values$correlation, columns))
    } else {
      common
    }
  }
}

# The loadings above the diagonal are zero and those on it positive, which makes the factors unique.
factor_parameters <- function(factors, columns, size) {
  loadings <- unlist(lapply(seq_along(columns), function(i) {
    j <- seq_len(min(i, factors))
    stats::setNames(ifelse(j == i, "log link", "identity link"), paste0("loading[", columns[i], if (factors > 1L) paste0(", factor ", j), "]"))
  }))
  c(loadings, stats::setNames(rep("log link", length(columns)), paste0("residual_", size, "[", columns, "]")))
}

# What a matrix says of the responses by name or by number.
check_matrix_columns <- function(struct, columns) {
  if (struct@name == "common_scale_matrix") {
    struct <- struct@values$correlation
  }
  where <- paste0("`", struct@name, "()`")
  if (struct@name == "graph_matrix") {
    for (nm in setdiff(unlist(struct@values$edges), columns)) {
      unknown_name(nm, columns, where, argument = "edges")
    }
  }
  if (struct@name == "factor_matrix" && struct@values$factors > length(columns)) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("there are ", struct@values$factors, " `factors` for ", length(columns), " responses."),
      where = where,
      argument = "factors"
    )
  }
}
