# Runs check_program on a compiled law library and checks its exit result and output.
execute_process(
  COMMAND ${PROGRAM} ${LIBRARY}
  TIMEOUT ${LIMIT}
  RESULT_VARIABLE result
  OUTPUT_VARIABLE output
  ERROR_VARIABLE output
)

if(RESULT STREQUAL "timeout")
  if(NOT result MATCHES "timeout")
    message(FATAL_ERROR "expected timeout, got result: ${result}\n${output}")
  endif()
else()
  if(NOT result STREQUAL "${RESULT}")
    message(FATAL_ERROR "expected result ${RESULT}, got: ${result}\n${output}")
  endif()
endif()

# EXPECT is matched on one line, " / " between the lines printed: a regular expression of CMake has no \n
string(REPLACE "\r" "" output "${output}")
string(REPLACE "\n" " / " output "${output}")
if(NOT output MATCHES "${EXPECT}")
  message(FATAL_ERROR "output did not match '${EXPECT}' (result: ${result}):\n${output}")
endif()
