// MinGW-only shim. w64devkit links against the classic msvcrt.dll, which has no
// _dupenv_s; camera_adapter.cpp uses it to read camera passwords from the environment.
// Visual Studio builds do not compile this file.
#if defined(__MINGW32__)

#include <cerrno>
#include <cstdlib>
#include <cstring>

extern "C" {

static int cctv_dupenv_s(char** buffer, size_t* count, const char* name) {
    if (!buffer || !name) return EINVAL;
    *buffer = nullptr;
    if (count) *count = 0;
    const char* v = std::getenv(name);
    if (!v) return 0;  // not set: success with a null buffer, as the CRT does
    const size_t n = std::strlen(v) + 1;
    char* copy = static_cast<char*>(std::malloc(n));
    if (!copy) return ENOMEM;
    std::memcpy(copy, v, n);
    *buffer = copy;  // caller frees with free()
    if (count) *count = n;
    return 0;
}

// The header declares _dupenv_s as a DLL import, so the linker looks for this pointer.
int (*__imp__dupenv_s)(char**, size_t*, const char*) = cctv_dupenv_s;

}  // extern "C"

#endif
