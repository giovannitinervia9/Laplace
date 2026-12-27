// What every function of the C interface goes through: no exception leaves it, and its errors stay with the calling thread.
#pragma once

#include <laplace/c/laplace.h>

#include <stdexcept>
#include <string>

namespace laplace::c_interface {

// An error of the C interface itself (codes from 200).
struct call_error : std::runtime_error {
  call_error(int error_code, const std::string& text) : std::runtime_error(text), code(error_code) {}
  int code;
};

void clear_errors() noexcept;
int store_current_exception() noexcept;  // to be called in a catch block; returns the code

template <class F>
int guarded(F&& f) noexcept {
  clear_errors();
  try {
    f();
    return LAPLACE_OK;
  } catch (...) {
    return store_current_exception();
  }
}

[[noreturn]] inline void refuse_argument(const char* function, const std::string& what) {
  throw call_error(LAPLACE_INVALID_ARGUMENT, std::string(function) + ": " + what);
}

template <class T>
T& required(T* pointer, const char* function, const char* argument) {
  if (!pointer) refuse_argument(function, std::string("`") + argument + "` is null");
  return *pointer;
}

// Held by a function that computes, for as long as it does. It refuses a library that is not started, a process copied by
// fork, a parallel region of the caller and a call from a progress function; another thread waits. The caller's number of
// threads of OpenMP is that of the library meanwhile.
class computing {
 public:
  explicit computing(const char* function);
  ~computing();
  computing(const computing&) = delete;
  computing& operator=(const computing&) = delete;

 private:
  int host_threads_ = 0;
};

}  // namespace laplace::c_interface
