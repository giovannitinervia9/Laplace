#' Load compiled distribs
#'
#' Adds the distribs in a compiled library file to those that a model can be fitted with.
#'
#' The compiled library of the package holds the forms that \code{\link{available_distribs}} lists.
#' Other forms can be compiled into a separate file, which this function loads.
#' Files that \code{\link{compile_distrib}} writes in its own folder are loaded without calling `load_distribs()`.
#' Call `load_distribs()` in each R session before fitting a model that uses those distribs and before using a saved fit
#' that uses them.
#'
#' The compiled library starts at the first call to \code{\link{laplace}} or \code{\link{check_model}} in a session.
#' A file passed before that call is queued and loaded when the library starts, so an unusable file reports its error
#' then.
#' A file passed after the library starts is loaded immediately.
#' Once loaded, a file stays loaded until R ends.
#'
#' Loading a file runs the code that is inside it, so load only files that you trust.
#'
#' @param file Path to the compiled library file. Directories and paths that do not exist are refused.
#'
#' @return The normalized path of the file, invisibly.
#' @seealso \code{\link{compile_distrib}}, \code{\link{available_distribs}}, \code{\link{laplace}},
#'   \code{\link{check_model}}, \code{\link{laplace_model}}
#' @examples
#' \dontrun{
#' load_distribs(file = "laplace_laws.dll")
#' }
#' @export
load_distribs <- function(file) {
  exact_arguments("load_distribs")
  where <- "`load_distribs()`"
  if (missing(file) || !is.character(file) || length(file) != 1L || is.na(file)) {
    stop_laplace("invalid_value", "`file` must be the path of a file, one text.", where = where, argument = "file")
  }
  if (!file.exists(file) || dir.exists(file)) {
    stop_laplace("library_not_found", paste0("there is no file `", file, "`."), where = where, argument = "file")
  }
  path <- normalizePath(file)
  library_state$waiting <- unique(c(library_state$waiting, path))
  if (isTRUE(library_state$started)) load_waiting_laws()
  invisible(path)
}
