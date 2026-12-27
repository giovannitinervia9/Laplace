/* Windows: a library that was not started is unloaded while a thread that has had an error in it still runs, and the thread
 * then ends. */
#include <stdio.h>
#include <windows.h>

static HANDLE used, unloaded;
static int (*catalogue)(void**);

static DWORD WINAPI run(LPVOID nothing) {
  (void)nothing;
  if (catalogue(NULL) == 0) return 1; /* refused: the thread has an error now */
  SetEvent(used);
  WaitForSingleObject(unloaded, INFINITE);
  return 0;
}

int main(int count, char** arguments) {
  int i;
  if (count != 2) return 2;
  for (i = 0; i < 20; ++i) {
    DWORD code = 1;
    HANDLE thread, both[2];
    HMODULE library = LoadLibraryA(arguments[1]);
    FARPROC found = library ? GetProcAddress(library, "laplace_catalogue") : NULL;
    if (!found) return printf("the library was not loaded\n"), 1;
    memcpy(&catalogue, &found, sizeof found);
    used = CreateEventA(NULL, TRUE, FALSE, NULL);
    unloaded = CreateEventA(NULL, TRUE, FALSE, NULL);
    thread = CreateThread(NULL, 0, run, NULL, 0, NULL);
    both[0] = used, both[1] = thread;
    WaitForMultipleObjects(2, both, FALSE, INFINITE);
    if (!FreeLibrary(library)) return printf("the library was not freed\n"), 1;
    if (GetModuleHandleA(arguments[1])) return printf("the library is still in memory\n"), 1;
    SetEvent(unloaded);
    WaitForSingleObject(thread, INFINITE);
    GetExitCodeThread(thread, &code);
    if (code) return printf("the thread ended with %lu\n", code), 1;
    CloseHandle(thread), CloseHandle(used), CloseHandle(unloaded);
  }
  return 0;
}
