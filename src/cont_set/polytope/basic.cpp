// basic - the small functions of Polytope: accessors and shape queries
//
// See also: polytope

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The text of the refusal of the halfspaces of a polytope that has only vertices.
std::string aux_no_halfspaces() {
    return "The halfspace representation is not available. Call the function 'constraints'.";
}

} // namespace


// ===========================================  MAIN  =========================================== //

// ============================================  A  =========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// the halfspace form exists only if it is held; the vertices of the vertex form likewise
const Tensor &Polytope::A() const {
    detail::InputChecks checks; // ---
    CORA_CHECK(is_h_rep(), Error::special_error, aux_no_halfspaces);
    // end of input checks ---

    return A_;
}


// ============================================  b  =========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

const Tensor &Polytope::b() const {
    detail::InputChecks checks; // ---
    CORA_CHECK(is_h_rep(), Error::special_error, aux_no_halfspaces);
    // end of input checks ---

    return b_;
}


// ===========================================  Ae  =========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

const Tensor &Polytope::Ae() const {
    detail::InputChecks checks; // ---
    CORA_CHECK(is_h_rep(), Error::special_error, aux_no_halfspaces);
    // end of input checks ---

    return Ae_;
}


// ===========================================  be  =========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// the offset of the equalities, and then the vertices
const Tensor &Polytope::be() const {
    detail::InputChecks checks; // ---
    CORA_CHECK(is_h_rep(), Error::special_error, aux_no_halfspaces);
    // end of input checks ---

    return be_;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
