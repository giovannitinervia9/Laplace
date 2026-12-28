#' B-spline smoother
#'
#' Builds a B-spline smoother of polynomial degree `degree` on equally spaced clamped knots over `[lower, upper]` with
#' derivative penalty of order `order`.
#' It is passed to `smoother` of `s()` or `smooths` of `te()` inside a formula of \code{\link{laplace_model}}.
#'
#' The B-spline basis is evaluated by the Cox--de Boor recursion (de Boor, 1972) on equally spaced knots with endpoints
#' `lower` and `upper` repeated `degree + 1` times. The penalty is
#' \deqn{\frac{\lambda}{2}\int_{\mathrm{lower}}^{\mathrm{upper}} \bigl(f^{(m)}(x)\bigr)^2\,\mathrm{d}x,}
#' where \eqn{m} is `order`, \eqn{f} is the smooth function, and \eqn{\lambda} is the smoothing parameter (O'Sullivan, 1986;
#' Wand and Ormerod, 2008). Outside `[lower, upper]`, \eqn{f} is extrapolated linearly. When `lower` or `upper` is `NULL`,
#' the smallest or largest value of the variable in the data is used. Inside `s()`, `bspline_smooth()` can also smooth
#' `predictor_of()` or `value_of()` of another parameter when both `lower` and `upper` are given.
#'
#' @param k Number of basis functions (an integer strictly greater than `degree`).
#' @param degree Polynomial degree of the spline basis (an integer of at least `1`).
#' @param order Order of the penalized derivative (an integer from `1` to `degree`).
#' @param lower The lower end of the range, or `NULL` to use the smallest value of the variable. It must be less than
#'   `upper`.
#' @param upper The upper end of the range, or `NULL` to use the largest value of the variable. It must be greater than
#'   `lower`.
#'
#' @return A `laplace_smoother` object.
#' @references
#' de Boor, C. (1972). On calculating with B-splines. *Journal of Approximation Theory*, 6(1), 50--62.
#' \doi{10.1016/0021-9045(72)90080-9}
#'
#' O'Sullivan, F. (1986). A statistical perspective on ill-posed inverse problems. *Statistical Science*, 1(4), 502--518.
#' \doi{10.1214/ss/1177013525}
#'
#' Wand, M. P. and Ormerod, J. T. (2008). On semiparametric regression with O'Sullivan penalized splines. *Australian &
#' New Zealand Journal of Statistics*, 50(2), 179--198. \doi{10.1111/j.1467-842x.2008.00507.x}
#' @seealso \code{\link{pspline_smooth}}, \code{\link{legendre_smooth}}, \code{\link{cyclic_smooth}},
#'   \code{\link{fourier_smooth}}, \code{\link{laplace_model}}
#' @examples
#' bspline_smooth(k = 20, degree = 3, order = 2)
#' bspline_smooth(k = 10, lower = 0, upper = 1)
#' @export
bspline_smooth <- function(k = 10, degree = 3, order = 2, lower = NULL, upper = NULL) {
  exact_arguments("bspline_smooth")
  where <- "`bspline_smooth()`"
  degree <- check_number(degree, "degree", where, lower = 1, whole = TRUE)
  k <- check_number(k, "k", where, whole = TRUE)
  if (k <= degree) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`k` must be greater than `degree` (", format(degree), "), not ", format(k), "."),
      where = where,
      argument = "k"
    )
  }
  order <- check_number(order, "order", where, whole = TRUE)
  if (order < 1 || order > degree) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`order` must be between 1 and `degree` (", format(degree), "), not ", format(order), "."),
      where = where,
      argument = "order"
    )
  }
  bounds <- check_range(lower, upper, where)
  smoother_class(
    name = "bspline_smooth",
    values = list(k = k, degree = degree, order = order, lower = bounds$lower, upper = bounds$upper)
  )
}

#' P-spline smoother
#'
#' Builds a P-spline smoother using a B-spline basis of polynomial degree `degree` with a difference penalty of order
#' `diff` on neighbouring coefficients.
#' It is passed to `smoother` of `s()` or `smooths` of `te()` inside a formula of \code{\link{laplace_model}}.
#'
#' Knots are spaced equally over `[lower, upper]` and extended `degree` steps past each end (Eilers and Marx, 1996;
#' Eilers, Marx and Durbán, 2015). The penalty is
#' \deqn{\frac{\lambda}{2} \beta^\top D_m^\top D_m \beta,}
#' where \eqn{\beta} holds the basis coefficients, \eqn{m} is `diff`, \eqn{D_m} is the \eqn{m}-th-order difference
#' matrix, and \eqn{\lambda} is the smoothing parameter. Outside `[lower, upper]`, the curve is extrapolated linearly.
#' When `lower` or `upper` is `NULL`, the smallest or largest value of the variable in the data is used.
#'
#' @param k Number of basis functions (an integer strictly greater than `degree`).
#' @param degree Polynomial degree of the spline basis (an integer of at least `1`).
#' @param diff Order of the penalized difference of neighbouring coefficients (an integer from `1` to `3` and strictly
#'   less than `k`).
#' @param lower The lower end of the range, or `NULL` to use the smallest value of the variable. It must be less than
#'   `upper`.
#' @param upper The upper end of the range, or `NULL` to use the largest value of the variable. It must be greater than
#'   `lower`.
#'
#' @return A `laplace_smoother` object.
#' @references
#' Eilers, P. H. C. and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. *Statistical Science*, 11(2),
#' 89--121. \doi{10.1214/ss/1038425655}
#'
#' Eilers, P. H. C., Marx, B. D. and Durbán, M. (2015). Twenty years of P-splines. *SORT: Statistics and Operations
#' Research Transactions*, 39(2), 149--186. \doi{10.2436/20.8080.02.25}
#' @seealso \code{\link{bspline_smooth}}, \code{\link{legendre_smooth}}, \code{\link{cyclic_smooth}},
#'   \code{\link{fourier_smooth}}, \code{\link{laplace_model}}
#' @examples
#' pspline_smooth(k = 15, diff = 2)
#' @export
pspline_smooth <- function(k = 20, degree = 3, diff = 2, lower = NULL, upper = NULL) {
  exact_arguments("pspline_smooth")
  where <- "`pspline_smooth()`"
  degree <- check_number(degree, "degree", where, lower = 1, whole = TRUE)
  k <- check_number(k, "k", where, whole = TRUE)
  if (k <= degree) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`k` must be greater than `degree` (", format(degree), "), not ", format(k), "."),
      where = where,
      argument = "k"
    )
  }
  diff <- check_number(diff, "diff", where, lower = 1, upper = 3, whole = TRUE)
  if (diff >= k) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`diff` must be less than `k` (", format(k), "), not ", format(diff), "."),
      where = where,
      argument = "diff"
    )
  }
  bounds <- check_range(lower, upper, where)
  smoother_class(
    name = "pspline_smooth",
    values = list(k = k, degree = degree, diff = diff, lower = bounds$lower, upper = bounds$upper)
  )
}

#' Legendre polynomial smoother
#'
#' Builds a smoother using orthonormal Legendre polynomials on `[lower, upper]` with a derivative penalty of order
#' `order`.
#' It is passed to `smoother` of `s()` or `smooths` of `te()` inside a formula of \code{\link{laplace_model}}.
#'
#' The \eqn{k} orthonormal Legendre basis functions on `[lower, upper]` are
#' \eqn{b_j(x) = \sqrt{(2j+1)/w}\, P_j\bigl(2(x - \mathrm{lower})/w - 1\bigr)} for \eqn{j = 0, \dots, k - 1}, where
#' \eqn{w = \mathrm{upper} - \mathrm{lower}} and \eqn{P_j} is the Legendre polynomial of degree \eqn{j} (Meyer, 1998).
#' The penalty is
#' \deqn{\frac{\lambda}{2}\int_{\mathrm{lower}}^{\mathrm{upper}} \bigl(f^{(m)}(x)\bigr)^2\,\mathrm{d}x,}
#' where \eqn{m} is `order`, \eqn{f} is the smooth function, and \eqn{\lambda} is the smoothing parameter. Outside
#' `[lower, upper]`, \eqn{f} is extrapolated linearly. When `lower` or `upper` is `NULL`, the smallest or largest value of
#' the variable in the data is used. Inside `s()`, `legendre_smooth()` can also smooth `predictor_of()` or `value_of()`
#' of another parameter when both `lower` and `upper` are given.
#'
#' @param k Number of basis functions (an integer of at least `2`).
#' @param order Order of the penalized derivative (an integer of at least `1` and strictly less than `k`).
#' @param lower The lower end of the range, or `NULL` to use the smallest value of the variable. It must be less than
#'   `upper`.
#' @param upper The upper end of the range, or `NULL` to use the largest value of the variable. It must be greater than
#'   `lower`.
#'
#' @return A `laplace_smoother` object.
#' @references
#' Meyer, K. (1998). Estimating covariance functions for longitudinal data using a random regression model. *Genetics
#' Selection Evolution*, 30(3), 221--240. \doi{10.1051/gse:19980302}
#' @seealso \code{\link{bspline_smooth}}, \code{\link{pspline_smooth}}, \code{\link{cyclic_smooth}},
#'   \code{\link{fourier_smooth}}, \code{\link{laplace_model}}
#' @examples
#' legendre_smooth(k = 8, order = 2)
#' @export
legendre_smooth <- function(k = 8, order = 2, lower = NULL, upper = NULL) {
  exact_arguments("legendre_smooth")
  where <- "`legendre_smooth()`"
  k <- check_number(k, "k", where, lower = 2, whole = TRUE)
  order <- check_number(order, "order", where, lower = 1, whole = TRUE)
  if (order >= k) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`order` must be less than `k` (", format(k), "), not ", format(order), "."),
      where = where,
      argument = "order"
    )
  }
  bounds <- check_range(lower, upper, where)
  smoother_class(
    name = "legendre_smooth",
    values = list(k = k, order = order, lower = bounds$lower, upper = bounds$upper)
  )
}

#' Cyclic spline smoother
#'
#' Builds a cyclic B-spline smoother of polynomial degree `degree` that repeats every `period`, with a derivative penalty
#' of order `order`.
#' It is passed to `smoother` of `s()` or `smooths` of `te()` inside a formula of \code{\link{laplace_model}}.
#'
#' The basis consists of periodic B-splines on equally spaced knots wrapped across `[origin, origin + period)`
#' (Schoenberg, 1946; de Boor, 1978), so values outside `[origin, origin + period)` wrap modulo `period`. The penalty is
#' \deqn{\frac{\lambda}{2}\int_{\mathrm{origin}}^{\mathrm{origin}+\mathrm{period}} \bigl(f^{(m)}(x)\bigr)^2\,\mathrm{d}x,}
#' where \eqn{m} is `order`, \eqn{f} is the smooth function, and \eqn{\lambda} is the smoothing parameter.
#'
#' @param k Number of basis functions (an integer strictly greater than `degree`).
#' @param degree Polynomial degree of the spline basis (an integer of at least `1`).
#' @param order Order of the penalized derivative (an integer from `1` to `degree`).
#' @param period Length of one period (a positive finite number).
#' @param origin Starting point of a period, or `NULL` to use the smallest value of the variable.
#'
#' @return A `laplace_smoother` object.
#' @references
#' Schoenberg, I. J. (1946). Contributions to the problem of approximation of equidistant data by analytic functions.
#' Part B. On the problem of osculatory interpolation. A second class of analytic approximation formulae. *Quarterly of
#' Applied Mathematics*, 4(2), 112--141. \doi{10.1090/qam/16705}
#'
#' de Boor, C. (1978). A Practical Guide to Splines. Springer. \doi{10.1007/978-1-4612-6333-3}
#' @seealso \code{\link{fourier_smooth}}, \code{\link{bspline_smooth}}, \code{\link{pspline_smooth}},
#'   \code{\link{legendre_smooth}}, \code{\link{laplace_model}}
#' @examples
#' cyclic_smooth(k = 12, period = 365)
#' @export
cyclic_smooth <- function(k = 10, degree = 3, order = 2, period, origin = NULL) {
  exact_arguments("cyclic_smooth")
  where <- "`cyclic_smooth()`"
  if (missing(period)) {
    stop_laplace("missing_argument", "`period` is required.", where = where, argument = "period")
  }
  degree <- check_number(degree, "degree", where, lower = 1, whole = TRUE)
  k <- check_number(k, "k", where, whole = TRUE)
  if (k <= degree) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`k` must be greater than `degree` (", format(degree), "), not ", format(k), "."),
      where = where,
      argument = "k"
    )
  }
  order <- check_number(order, "order", where, whole = TRUE)
  if (order < 1 || order > degree) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`order` must be between 1 and `degree` (", format(degree), "), not ", format(order), "."),
      where = where,
      argument = "order"
    )
  }
  period <- check_number(period, "period", where, lower = 0, closed = FALSE)
  if (!is.null(origin)) {
    origin <- check_number(origin, "origin", where)
  }
  smoother_class(
    name = "cyclic_smooth",
    values = list(k = k, degree = degree, order = order, period = period, origin = origin)
  )
}

#' Fourier smoother
#'
#' Builds a Fourier smoother of period `period` with a derivative penalty of order `order`.
#' It is passed to `smoother` of `s()` or `smooths` of `te()` inside a formula of \code{\link{laplace_model}}.
#'
#' The \eqn{k} basis functions are \eqn{1}, \eqn{\sin(j\nu x')}, and \eqn{\cos(j\nu x')} for
#' \eqn{j = 1, \dots, (k - 1)/2}, where \eqn{\nu = 2\pi / \mathrm{period}} and \eqn{x' = x - \mathrm{origin}}. Its
#' penalty is
#' \deqn{\frac{\lambda}{2}\int_{\mathrm{origin}}^{\mathrm{origin}+\mathrm{period}} \bigl(f^{(m)}(x)\bigr)^2\,\mathrm{d}x,}
#' where \eqn{m} is `order`, \eqn{f} is the smooth function, and \eqn{\lambda} is the smoothing parameter (Wahba and Wold,
#' 1975; Craven and Wahba, 1979).
#'
#' @param k Number of basis functions (an odd integer of at least `3`).
#' @param order Order of the penalized derivative (an integer of at least `1`).
#' @param period Length of one period (a positive finite number).
#' @param origin Starting point of a period, or `NULL` to use the smallest value of the variable.
#'
#' @return A `laplace_smoother` object.
#' @references
#' Wahba, G. and Wold, S. (1975). Periodic splines for spectral density estimation: the use of cross validation for
#' determining the degree of smoothing. *Communications in Statistics*, 4(2), 125--141.
#' \doi{10.1080/03610927508827233}
#'
#' Craven, P. and Wahba, G. (1979). Smoothing noisy data with spline functions: estimating the correct degree of smoothing
#' by the method of generalized cross-validation. *Numerische Mathematik*, 31(4), 377--403. \doi{10.1007/bf01404567}
#' @seealso \code{\link{cyclic_smooth}}, \code{\link{bspline_smooth}}, \code{\link{pspline_smooth}},
#'   \code{\link{legendre_smooth}}, \code{\link{laplace_model}}
#' @examples
#' fourier_smooth(k = 9, period = 24)
#' @export
fourier_smooth <- function(k = 9, order = 2, period, origin = NULL) {
  exact_arguments("fourier_smooth")
  where <- "`fourier_smooth()`"
  if (missing(period)) {
    stop_laplace("missing_argument", "`period` is required.", where = where, argument = "period")
  }
  k <- check_number(k, "k", where, whole = TRUE)
  if (k < 3 || k %% 2 != 1) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`k` must be an odd whole number of at least 3, not ", format(k), "."),
      where = where,
      argument = "k"
    )
  }
  order <- check_number(order, "order", where, lower = 1, whole = TRUE)
  period <- check_number(period, "period", where, lower = 0, closed = FALSE)
  if (!is.null(origin)) {
    origin <- check_number(origin, "origin", where)
  }
  smoother_class(
    name = "fourier_smooth",
    values = list(k = k, order = order, period = period, origin = origin)
  )
}

check_range <- function(lower, upper, where) {
  if (!is.null(lower)) {
    lower <- check_number(lower, "lower", where)
  }
  if (!is.null(upper)) {
    upper <- check_number(upper, "upper", where)
  }
  if (!is.null(lower) && !is.null(upper) && lower >= upper) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`lower` (", format(lower), ") must be less than `upper` (", format(upper), ")."),
      where = where
    )
  }
  list(lower = lower, upper = upper)
}

call_text <- function(object) {
  vals <- object@values
  keep <- vapply(vals, function(v) !is.null(v), logical(1))
  vals <- vals[keep]
  if (length(vals) == 0L) {
    return(paste0(object@name, "()"))
  }
  formatted <- vapply(
    vals,
    function(v) {
      if (S7::S7_inherits(v, structure_class) || S7::S7_inherits(v, smoother_class) || S7::S7_inherits(v, option_class)) {
        call_text(v)
      } else if (is.function(v)) {
        "function"
      } else if (S7::S7_inherits(v, link_class)) {
        sub("(", "_link(", call_text(v), fixed = TRUE)
      } else if (is.list(v) && all(vapply(v, is.character, logical(1)))) {
        paste(deparse(v, width.cutoff = 500L), collapse = " ")
      } else if (is.matrix(v)) {
        paste0(nrow(v), " x ", ncol(v))
      } else if (is.list(v) && !is.null(v$expression)) {
        paste0("`", as.character(v$expression), "`")
      } else if (inherits(v, "formula")) {
        expr_text(v)
      } else {
        shown <- if (is.numeric(v)) vapply(v, format, "", digits = 15) else if (is.character(v) && length(v) > 1L) dQuote(v, FALSE) else as.character(v)
        if (length(shown) > 1L) paste0("c(", paste(shown, collapse = ", "), ")") else shown
      }
    },
    character(1)
  )
  paste0(object@name, "(", paste0(names(vals), " = ", formatted, collapse = ", "), ")")
}
