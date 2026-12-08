// priv_ids - the identifiers 1, ..., p of the factors of a polynomial zonotope
//
// The default identifiers (and the choice after a block operation): the k-th factor, counted
// from 1, has the identifier k.
//
// Syntax:
//           std::vector<int64_t> id = priv_ids(p);
//
// See also: priv.h

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the identifiers 1, ..., p that CORA writes inline (1:p)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<int64_t> priv_ids(int64_t p) {
    // 1. the identifiers, still zero
    std::vector<int64_t> id(static_cast<std::size_t>(p));
    // 2. the identifiers 1, ..., p
    for (int64_t i = 0; i < p; ++i) {
        id[std::size_t(i)] = i + 1;
    }
    // 3. as the list
    return id;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
