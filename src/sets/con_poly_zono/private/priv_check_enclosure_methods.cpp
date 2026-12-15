// priv_check_enclosure_methods - the check of the methods of the constrained-zonotope enclosure
//
// The method of con_zonotope ("all", "extend", "linearize") and the contraction of rescale
// ("forwardBackward", "linearize", "polynomial", "interval", "all") or "none"; con_zonotope and
// polytope share it.
//
// Syntax:
//           priv_check_enclosure_methods(method, contraction);
//
// See also: con_zonotope, polytope, rescale

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the input check that con_zonotope and polytope share

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "sets/con_poly_zono/private/priv.h"

#include <algorithm>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_enclosure_methods(const std::string &method, const std::string &contraction) {
    // 1. the enclosure of the constraints
    if (!(method == "all" || method == "extend" || method == "linearize")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'all', 'extend' or 'linearize', got '" + method + "'");
    }
    // 2. the known contractions of the factors
    const std::vector<std::string> known = {"forwardBackward", "linearize", "polynomial",
                                            "interval",        "all",       "none"};
    // 3. the contraction is one of them
    if (!(std::find(known.begin(), known.end(), contraction) != known.end())) {
        CORA_FAIL(Error::wrong_value, "unknown contraction '" + contraction + "'");
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
