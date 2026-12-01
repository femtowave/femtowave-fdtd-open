#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace fdtd {
inline bool check_build_options() {

    for (const char* name : {"FDTD_PBC_TB", "FDTD_OPEN_TB"}) {
        const char* value = std::getenv(name);
        if (value && std::strcmp(value, "0") != 0) {
            std::fprintf(stderr, "FATAL: %s=%s: temporal blocking is unavailable in this build\n", name, value);
            return false;
        }
    }

    return true;
}
}  // namespace fdtd
