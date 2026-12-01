// poly_level_set - the constructors of the polynomial constraints, as CORALean's PolyLevelSet
//
// The rows are stored as CORALean's PolyLevelSet: A (m, q), b (m) and one exponent column per
// monomial. The operations on the rows (cart_prod, and_rows, contains, ...) have a file each.
//
// Syntax:
//           PolyLevelSet P(A, b, R, p);
//
// Inputs:
//           A - (m, q) coefficients
//           b - (m) right-hand side
//           R - exponents
//           p - the factors
//
// Outputs:
//           the constraint system
//
// See also: none, cart_prod, contains

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORALean's PolyLevelSet and its operations (Float/Operations of PolyLevelSet)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

PolyLevelSet::PolyLevelSet(Tensor A, Tensor b, Exponents R, int64_t p)
    : A_(std::move(A)), b_(std::move(b)), R_(std::move(R)), p_(p) {
    detail::InputChecks checks; // ---
    CORA_CHECK(A_.ndim() == 2 && b_.ndim() == 1 && b_.shape()[0] == A_.shape()[0] &&
                   A_.shape()[1] == int64_t(R_.size()),
               Error::wrong_input_in_constructor, [&] {
                   return "PolyLevelSet: A (m, q), b (m) and one exponent column per column of A, "
                          "got A " +
                          shape_text(A_.shape()) + " and b " + shape_text(b_.shape());
               });
    for (const std::vector<int> &col : R_)
        CORA_CHECK(int64_t(col.size()) == p_, Error::wrong_input_in_constructor, [&] {
            return "PolyLevelSet: every exponent column needs " + std::to_string(p_) + " entries";
        });
    // end of input checks ---
}

PolyLevelSet PolyLevelSet::none(const Tensor &like, int64_t p) {
    return {like.zeros_like({0, 0}), like.zeros_like({0}), {}, p};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
