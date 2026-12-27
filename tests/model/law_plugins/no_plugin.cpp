// A shared library that has nothing to do with Laplace.
#if defined(_WIN32)
extern "C" __declspec(dllexport)
#else
extern "C"
#endif
int something_else() { return 1; }
