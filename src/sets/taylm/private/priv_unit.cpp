// priv_unit - a helper of the functions of Taylm that several files share
//
// See also: priv_unit.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/taylm/embedded

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/taylm/private/priv_unit.h"

#include "cora/sets/taylm/taylm.h"

#include <cstddef>
#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

/// The monomial with exponent 1 at variable i and 0 elsewhere.
Taylm::Monomial priv_unit(int64_t vars, int64_t i) {
    // 1. the exponents 0 of all variables
    Taylm::Monomial m(std::size_t(vars), 0);
    // 2. the exponent 1 of variable i
    m[std::size_t(i)] = 1;
    // 3. the monomial
    return m;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
