#pragma once
// rem5 (formerly appllama): settings are read as REM5_<name>; the old name APPLLAMA_<name> is still read when
// REM5_<name> is unset (renamed 2026-11-30). New code uses REM5_ names only.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline const char * rem5_getenv(const char * name) {
    const char * v = getenv(name);
    if (v || strncmp(name, "REM5_", 5) != 0) {
        return v;
    }
    char old[160];
    snprintf(old, sizeof(old), "APPLLAMA_%s", name + 5);
    return getenv(old);
}
