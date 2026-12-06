/* win_pread.h - the two POSIX file calls the Glimmer engine needs, on Windows
 * (MinGW): binary-mode open() and a positional pread(). Not used elsewhere. */
#ifndef WIN_PREAD_H
#define WIN_PREAD_H
#include <fcntl.h>
#include <io.h>
#include <stdint.h>
#include <string.h>
#include <sys/types.h>
#include <windows.h>
#undef O_RDONLY
#define O_RDONLY (_O_RDONLY | _O_BINARY)
static inline long long win_pread(int fd, void *buf, size_t n, long long off) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    size_t done = 0; char *p = (char *)buf;
    while (done < n) {
        DWORD chunk = (DWORD)((n - done) > (1u << 30) ? (1u << 30) : (n - done)), got = 0;
        OVERLAPPED ov; memset(&ov, 0, sizeof ov);
        unsigned long long o = (unsigned long long)off + done;
        ov.Offset = (DWORD)o; ov.OffsetHigh = (DWORD)(o >> 32);
        if (!ReadFile(h, p + done, chunk, &got, &ov)) { if (GetLastError() == ERROR_HANDLE_EOF) break; return -1; }
        if (got == 0) break;
        done += got;
    }
    return (long long)done;
}
#define pread(fd, buf, n, off) win_pread((fd), (buf), (n), (long long)(off))
#endif
