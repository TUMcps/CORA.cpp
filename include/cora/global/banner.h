// banner - the two "CORA info (example):" blocks that every example prints
//
// The Makefile compiles the examples with `-include cora/global/banner.h`, so no example includes
// it and none can forget it: an inline variable is constructed before main and destroyed after
// it. A program that crashes or ends on an exception prints no closing block. The blocks are
// verbose output of the kind Output::banner, switched off like any other (CORA_VERBOSE=banner=0).
//
// Syntax:
//           -include cora/global/banner.h -DCORACPP_PROGRAM='"name.cpp"'   (compiler flags)
//
// Output:
//           CORA info (example): <program> · CORA++ <version> · backend <name> · <n> threads;
//           CORA info (example): <program> done in <seconds> s
//
// See also: Makefile (the example rule), cora/global/verbose.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/threads.h"
#include "cora/global/verbose.h"
#include "cora/global/version.h"

#include <chrono>
#include <cstdio>
#include <iostream> // IWYU pragma: keep  (std::cout is constructed before the banner prints)
#include <string>

#ifndef CORACPP_PROGRAM
#define CORACPP_PROGRAM "program.cpp"
#endif

namespace cora {

/// Prints the opening block when constructed and the closing one when destroyed.
struct Banner {
    /// The time at which the banner was printed.
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

    /// Prints the opening block: the program, the version, the backend and the threads.
    Banner() {
        print_info("example",
                   std::string(CORACPP_PROGRAM) + " \u00b7 CORA++ " + version() +
                       " \u00b7 backend " + backend().name() + " \u00b7 " +
                       std::to_string(max_threads()) + " threads",
                   {}, Output::banner);
    }

    /// Prints the closing block, with the time the program took.
    ~Banner() {
        const std::chrono::duration<double> run = std::chrono::steady_clock::now() - start;
        char seconds[32];
        std::snprintf(seconds, sizeof seconds, "%.3g", run.count());
        print_info("example", std::string(CORACPP_PROGRAM) + " done in " + seconds + " s", {},
                   Output::banner);
    }

    /// A banner cannot be copied.
    Banner(const Banner &) = delete;

    /// A banner cannot be assigned.
    Banner &operator=(const Banner &) = delete;
};

/// One per program: an inline variable is defined once however many files include this.
inline const Banner banner;

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
