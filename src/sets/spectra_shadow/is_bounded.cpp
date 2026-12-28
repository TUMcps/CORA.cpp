// is_bounded - whether a spectrahedral shadow is bounded
//
// No direction of an axis, either way, has an unbounded support function. The empty set is bounded.
//
// Syntax:
//           bool res = S.is_bounded();
//
// Inputs:
//           S - a spectrahedral shadow
//
// Outputs:
//           res - whether it is bounded
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/isBounded.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <cstddef>
#include <limits>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

bool SpectraShadow::is_bounded_impl() const {
    // 1. the axes, both ways
    const std::size_t n = std::size_t(dim());
    // 2. one program each
    for (std::size_t i = 0; i < 2 * n; ++i) {
        std::vector<double> e(n, 0.0);
        e[i % n] = i < n ? 1.0 : -1.0;
        if (priv_support(*this, e).value == std::numeric_limits<double>::infinity()) {
            return false;
        }
    }
    // 3. every direction has a largest value
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
