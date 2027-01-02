// compact - a polynomial zonotope in canonical form: no constant generator, no unused factor
//
// The generators whose exponents are all 0 are constants and move to the center. The factors that
// no generator uses leave the exponents and the identifiers. The constructor of the result merges
// the generators of equal exponents and drops those that are zero. The set does not change.
//
// Syntax:
//           S = pZ.compact();
//           S = pZ.compact(method);
//           S = pZ.compact(method, tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           method - which generators go (optional):
//             "all" (default)   the constants, the zero generators, the unused factors and the
//                               merged equal exponents
//             "states"          the zero generators and the unused factors; nothing is merged
//             "exponentMatrix"  as "all"; any other string is Error::no_specific_alg
//           tol - checked and unused; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           S - the same set, center (n), dependent generators (h', n), independent generators (q',
//             n)
//
// See also: compact_gens, reduce

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/compact_.m
// CORA: contSet/@polyZonotope/private/priv_removeZeroExponents.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::compact are wrong.
void aux_check_inputs(const Tol &tol, const Tensor &c, const std::optional<std::string> &method) {
    check_tol(tol, c.dtype());
    if (!(!method || *method == "all" || *method == "states" || *method == "exponentMatrix")) {
        CORA_FAIL(Error::no_specific_alg, "a polynomial zonotope has the methods 'all', 'states' "
                                          "and 'exponentMatrix', got '" +
                                              *method + "'");
    }
}


/// The rows of G that are not zero.
std::vector<int64_t> aux_nonzero(const Tensor &G) {
    const std::vector<double> g = G.data();
    const int64_t n = G.shape()[1];
    std::vector<int64_t> out;
    for (int64_t j = 0; j < G.shape()[0]; ++j) {
        const auto first = g.begin() + std::ptrdiff_t(j * n);
        if (std::any_of(first, first + std::ptrdiff_t(n), [](double v) { return v != 0; })) {
            out.push_back(j);
        }
    }
    return out;
}

/// The set without its zero generators and the factors that none of the others uses; nothing is
/// merged.
PolyZonotope aux_states(const PolyZonotope &S) {
    const std::vector<int64_t> keep = aux_nonzero(S.generators());
    Exponents E;
    for (const int64_t j : keep) {
        E.push_back(S.exponents()[std::size_t(j)]);
    }
    std::vector<int64_t> id = S.ids();
    priv_drop_unused_ids(E, id);
    return {S.center(),
            priv_rows(S.generators(), keep),
            priv_rows(S.independent_generators(), aux_nonzero(S.independent_generators())),
            std::move(E),
            std::move(id),
            detail::Verbatim{}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::compact(const std::optional<std::string> &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, c_, method);
    }

    // 1. "states" merges nothing
    if (method && *method == "states") {
        return with_shape_of(aux_states(*this), *this);
    }
    // 2. constants into the center
    PolyZonotope folded = priv_fold_constants(*this);
    // 3. exponents
    Exponents E = folded.exponents();
    // 4. identifiers
    std::vector<int64_t> id = folded.ids();
    // 5. drop the unused identifiers
    priv_drop_unused_ids(E, id);
    // 6. the compact set
    return with_shape_of(PolyZonotope(folded.center(), folded.generators(),
                                      folded.independent_generators(), std::move(E), std::move(id)),
                         *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
