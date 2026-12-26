# Runs a program many times: a lock left by a thread that Windows stopped would hang one run in a few.
foreach(i RANGE 1 40)
  execute_process(COMMAND ${PROGRAM} TIMEOUT 20 RESULT_VARIABLE code OUTPUT_VARIABLE out)
  if(NOT code STREQUAL "0")
    message(FATAL_ERROR "run ${i}: ${code}\n${out}")
  endif()
endforeach()
