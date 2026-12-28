#' @keywords internal
"_PACKAGE"

#' @import S7
#' @useDynLib laplace, .registration = TRUE, .fixes = "C_"
NULL

.onLoad <- function(libname, pkgname) {
  S7::methods_register()
}
