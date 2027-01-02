# Writes the size of PROGRAM after its link. Windows does not start a program whose image reaches 2 GiB.
file(SIZE "${PROGRAM}" size)
math(EXPR megabytes "${size} / 1000000")
message(STATUS "${PROGRAM}: ${megabytes} MB")
if(megabytes GREATER 1900)
  message(WARNING "${PROGRAM} is near 2 GiB, where Windows refuses to start it: move some of its files to another program")
endif()
