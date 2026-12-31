// What this build is called, the same in the menu, the log and the release's page. The latest upstream build that it has changes of (the
// README says which one the code starts from), this fork's version, which goes up by one with each release, and its own number of the build
#pragma once

#define VLCK_BASE "Build 37"
#define VLCK_VERSION "vlck v25 test 2"
#define VLCK_BUILD 130
// Of the ones given to be tried before a version is out, in the menu, the log and the zip's name. Empty in the one that is published
#define VLCK_BETA " ACO RDNA 3/4"

// The commit and the day: written by the workflow that compiles it, never committed
#if __has_include("BuildCommit.h")
#include "BuildCommit.h"
#else
#define VLCK_COMMIT "local"
#define VLCK_DATE "local"
#endif

#define VLCK_NAME VLCK_BASE "+" VLCK_VERSION VLCK_BETA
