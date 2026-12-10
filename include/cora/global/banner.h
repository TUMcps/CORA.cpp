// banner - the CORA START and CORA END blocks that every example prints
//
// The Makefile compiles the examples with `-include cora/global/banner.h`, so no example includes
// it and none can forget it: an inline variable is constructed before main and destroyed after
// it. A program that crashes or ends on an exception prints no END block.
//
// Syntax:
//           -include cora/global/banner.h -DCORACPP_PROGRAM='"name.cpp"'   (compiler flags)
//
// Output:
//           ==== CORA START ==== with `CORA.cpp <version> | <program> | default backend: <name>`;
//           ==== CORA END ==== with `CORA.cpp | <program> | runtime: <seconds>`
//
// See also: Makefile (the example rule), tensor/tensor.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/version.h"

#include <chrono>
#include <cstddef>
#include <iostream>
#include <string>

#ifndef CORACPP_PROGRAM
#define CORACPP_PROGRAM "program.cpp"
#endif

namespace cora {

/// Prints the START block when constructed and the END block when destroyed.
struct Banner {
    /// The time at which the banner was printed.
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

    /// The width of the banner lines.
    static constexpr std::size_t width = 70;

    /// Prints the START block of the example.
    Banner() {
        std::cout << block("CORA START") << "CORA.cpp " << version() << " | " << CORACPP_PROGRAM
                  << " | default backend: " << backend().name() << "\n"
                  << std::string(width, '=') << "\n\n";
    }

    /// Prints the END block of the example, with the time it took.
    ~Banner() {
        const std::chrono::duration<double> run = std::chrono::steady_clock::now() - start;
        std::cout << "\n"
                  << block("CORA END") << prefix() << "runtime: " << run.count() << " s\n"
                  << std::string(width, '=') << "\n";
    }

    /// "CORA.cpp | <program> | ", the start of the line of the END block.
    static std::string prefix() { return std::string("CORA.cpp | ") + CORACPP_PROGRAM + " | "; }

    /// A line of `=` of the block's width with the title in its middle.
    static std::string block(const std::string &title) {
        const std::string text = " " + title + " ";
        const std::size_t left = (width - text.size()) / 2;
        return std::string(left, '=') + text + std::string(width - left - text.size(), '=') + "\n";
    }
};

/// One per program: an inline variable is defined once however many files include this.
inline const Banner banner;

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
