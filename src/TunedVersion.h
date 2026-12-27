// What this build is called, the same in the menu, the log and the release's page. The latest upstream build that it has changes of (the
// README says which one the code starts from), this fork's version, which goes up by one with each release, and its own number of the build
#pragma once

#define VLCK_BASE "Build 30"
#define VLCK_VERSION "vlck v20 HUDless T1"
#define VLCK_BUILD 104

// The commit and the day: written by the workflow that compiles it, never committed
#if __has_include("BuildCommit.h")
#include "BuildCommit.h"
#else
#define VLCK_COMMIT "local"
#define VLCK_DATE "local"
#endif

#define VLCK_NAME VLCK_BASE "+" VLCK_VERSION
