// A program that knows nothing of Kokkos, and ends without ending anything.
#if defined(_WIN32)
extern "C" __declspec(dllimport)
#else
extern "C"
#endif
int fit_with_loaded_law(const char* file, int threads);

int main() { return fit_with_loaded_law(LAPLACE_TEST_PLUGIN, 4); }
