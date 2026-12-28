// A program that knows nothing of Kokkos, and ends without ending anything. Its argument is the library to load.
#if defined(_WIN32)
extern "C" __declspec(dllimport)
#else
extern "C"
#endif
int fit_with_loaded_law(const char* file, int threads);

int main(int argc, char** argv) { return fit_with_loaded_law(argc > 1 ? argv[1] : LAPLACE_TEST_PLUGIN, 4); }
