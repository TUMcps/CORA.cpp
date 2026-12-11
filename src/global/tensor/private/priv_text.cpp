// priv_text - a shape as text
//
// See also: priv_text.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_text.h"

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// A shape as text: (d0, d1, ...).
std::string priv_text(const Shape &s) {
    // 1. the opening bracket
    std::string text = "(";
    // 2. the dims, separated by commas
    for (int64_t i = 0; i < s.size(); ++i) {
        text += (i ? ", " : "") + std::to_string(s[i]);
    }
    // 3. the closing bracket
    return text + ")";
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
