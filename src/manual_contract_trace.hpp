#pragma once
// Runtime interface observations for the manual-contract test build only.
// Production builds compile these calls out; no solver state is changed.
#ifdef FDTD_MANUAL_CONTRACT_TRACE
#include <cstdio>
#define FDTD_CONTRACT_NUMBER(key, value) std::printf("[contract] %s=%.17g\n", key, double(value))
#define FDTD_CONTRACT_STRING(key, value) std::printf("[contract] %s=%s\n", key, (value).c_str())
#else
#define FDTD_CONTRACT_NUMBER(key, value) ((void)0)
#define FDTD_CONTRACT_STRING(key, value) ((void)0)
#endif
