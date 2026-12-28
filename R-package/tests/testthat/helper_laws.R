catalogue_link <- function(link_str) {
  if (link_str == "identity") {
    identity_link()
  } else if (link_str == "log") {
    log_link()
  } else if (link_str == "logit") {
    logit_link()
  } else if (startsWith(link_str, "lower_bounded(")) {
    a <- as.numeric(sub("^lower_bounded\\((.*)\\)$", "\\1", link_str))
    bounded_link(lower = a)
  } else if (startsWith(link_str, "bounded(")) {
    inner <- sub("^bounded\\((.*)\\)$", "\\1", link_str)
    parts <- as.numeric(strsplit(inner, ",", fixed = TRUE)[[1L]])
    bounded_link(lower = parts[1L], upper = parts[2L])
  } else {
    stop("unknown link in catalogue: ", link_str)
  }
}
