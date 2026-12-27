// basic - the small functions of Polytope: accessors and shape queries
//
// See also: polytope

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"

#include <cmath>
#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The text of the refusal of the halfspaces of a polytope that has only vertices.
std::string aux_no_halfspaces() {
    return "The halfspace representation is not available. Call the function 'constraints'.";
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::A are wrong.
void aux_check_inputs(const Polytope &self) {
    if (!(self.is_h_rep())) {
        CORA_FAIL(Error::special_error, (aux_no_halfspaces)());
    }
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
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    return A_;
}


// ============================================  b  =========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The inequality offset b (m).
const Tensor &Polytope::b() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    return b_;
}


// ===========================================  Ae  =========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

/// The equality matrix Ae.
const Tensor &Polytope::Ae() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    return Ae_;
}


// ===========================================  be  =========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// the offset of the equalities, and then the vertices
const Tensor &Polytope::be() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    return be_;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
