// enclose - a zonotope that contains two zonotopes
//
// The first generators, as many as the zonotope with fewer has, give (G + G2) / 2 and (G - G2) / 2;
// then come (c - c2) / 2 and the extra generators of the other zonotope. The second form encloses Z
// and its image M Z + Zplus.
//
// Syntax:
//           Zres = Z.enclose(Z2);
//           Zres = Z.enclose(M, Zplus);
//
// Inputs:
//           Z - a zonotope of dimension n
//           Z2 - a zonotope of dimension n
//           M - a square matrix (n, n)
//           Zplus - a zonotope of dimension n
//
// Outputs:
//           Zres - a zonotope that contains the convex hull, with center (c + c2) / 2
//
// Guarantee: outer
//
// See also: linear_combination, convex_hull

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_noops.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::enclose are wrong.
void aux_check_inputs(const Zonotope &self, const Zonotope &Z2, int64_t elem_rank) {
    if (!(Z2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the zonotopes differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(Z2.dim()));
    }
    if (!(elem_rank == 1 && Z2.elem_rank() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("not for a matrix zonotope"));
    }
}

/// Raises if the inputs of Zonotope::enclose are wrong.
void aux_check_inputs(const Zonotope &self, const Tensor &M, const Zonotope &Zplus) {
    // the second zonotope of the form with a map must lie in the space of the first
    if (!(M.size(-2) == self.dim() && M.size(-1) == self.dim() && Zplus.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "M must be square of the dimension " + std::to_string(self.dim()) +
                      " of the zonotope, and Zplus of the same dimension");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::enclose(const Zonotope &Z2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Z2, elem_rank_);
    }

    // 1. generators of the second set
    const Tensor &G2 = Z2.generators();
    // 2. whether the second set has the fewer generators
    const bool second_shorter = G2.size(-2) <= G_.size(-2);
    // 3. the set with more generators is cut where the other ends
    const Tensor &longer = second_shorter ? G_ : G2, &shorter = second_shorter ? G2 : G_;
    // 4. number of generators in common, and in total
    const int64_t common = shorter.size(-2), total = longer.size(-2);
    // 5. half the distance of the centers
    const Tensor half_distance =
        (second_shorter ? (c_ - Z2.center()) / 2.0 : (Z2.center() - c_) / 2.0).expand_dims(-2);
    // 6. the common generators of the longer set
    const Tensor cut = longer.slice(-2, 0, common);
    // 7. generators: sums and differences of the common ones, and the distance
    std::vector<Tensor> parts{(cut + shorter) / 2.0, half_distance, (cut - shorter) / 2.0};
    // 8. the remaining generators of the longer set
    if (total > common) {
        parts.push_back(longer.slice(-2, common, total));
    }
    // 9. zonotope: center in the middle
    return priv_paired_ids({(c_ + Z2.center()) / 2.0, Tensor::concat(parts, -2)}, *this, Z2,
                           common);
}

Zonotope Zonotope::enclose(const Tensor &M, const Zonotope &Zplus) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M, Zplus);
    }

    // 1. hull of the set and its image plus Zplus
    return enclose(linear_map(M) + Zplus);
}

Set Zonotope::enclose_impl(const ContSet &S2) const {
    // 1. other classes are not handled
    if (S2.class_id() != ClassId::zonotope) {
        priv_noops("enclose", *this, &S2);
    }
    // 2. enclose the zonotope
    return enclose(static_cast<const Zonotope &>(S2));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
