records <- read.dcf(test_path("refusals.dcf"))

for (i in seq_len(nrow(records))) {
  local({
    call_txt <- records[i, "Call"]
    cls <- records[i, "Class"]
    words <- strsplit(records[i, "Words"], " @@ ", fixed = TRUE)[[1L]]
    test_that(call_txt, {
      err <- tryCatch(eval(parse(text = call_txt)), error = identity)
      expect_s3_class(err, paste0("laplace_error_", cls))
      expect_s3_class(err, "laplace_error")
      msg <- conditionMessage(err)
      for (w in words) {
        expect_true(grepl(w, msg, fixed = TRUE), info = paste0("missing '", w, "' in:\n", msg))
      }
    })
  })
}
