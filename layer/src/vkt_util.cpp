// vkt_util.cpp -- logging, OS/ioctl helpers, and small Vulkan helpers.
#include "vkt_util.h"

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <sys/ioctl.h>
#include <unistd.h>

#include "vkt_config.h"

namespace vktuning {

void logMsg(const Config& cfg, const char* fmt, ...) {
    if (!cfg.log) return;
    char buf[2304];
    int pos = snprintf(buf, sizeof(buf), "[vkLayer_tuning] ");
    if (pos < 0) return;
    if (size_t(pos) < sizeof(buf)) {
        va_list ap;
        va_start(ap, fmt);
        int wrote = vsnprintf(buf + pos, sizeof(buf) - size_t(pos), fmt, ap);
        va_end(ap);
        if (wrote > 0) pos += wrote;
    }
    if (size_t(pos) >= sizeof(buf) - 1) pos = int(sizeof(buf) - 2);
    buf[pos++] = '\n';
    buf[pos] = '\0';
    fputs(buf, stderr);
}

long currentPid() {
    return static_cast<long>(getpid());
}

bool drmIoctl(int fd, unsigned long req, void* arg) {
    int rc = 0;
    do {
        rc = ioctl(fd, req, arg);
    } while (rc == -1 && (errno == EINTR || errno == EAGAIN));
    return rc == 0;
}

bool copyAlloc(const VkAllocationCallbacks* src, VkAllocationCallbacks* dst) {
    if (!src) return false;
    *dst = *src;
    return true;
}

} // namespace vktuning
