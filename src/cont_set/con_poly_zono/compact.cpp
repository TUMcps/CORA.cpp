// compact - a constrained polynomial zonotope without redundant generators, monomials and factors
//
// The dependent generators of equal exponents are merged (PolyZonotope::compact_gens), the
// monomials of equal exponents of the constraint are merged, and the factors that neither a
// generator nor a monomial reads are dropped. No zero generator goes and no constant generator
// moves to the center. The set does not change.
//
// Syntax:
//           S = cPZ.compact();
//           S = cPZ.compact(method);
//           S = cPZ.compact(method, tol);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           method - which redundancy goes (optional):
//             "all" (default)   all of the above; any other string is Error::no_specific_alg
//           tol - checked and unused; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           S - the same set with fewer generators, monomials and factors
//
// See also: reduce

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/compact_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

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

/// Raises if the inputs of ConPolyZono::compact are wrong.
void aux_check_inputs(const ConPolyZono &self, const Tol &tol,
                      const std::optional<std::string> &method) {
    check_tol(tol, self.c().dtype(), "compact");
    if (!(!method || *method == "all")) {
        CORA_FAIL(Error::no_specific_alg,
                  "compact: the method must be \"all\", got \"" + *method + "\"");
    }
}

/// The factors (positions and ids) that some generator or monomial of P or C reads, in their
/// order.
std::pair<std::vector<int64_t>, std::vector<int64_t>>
aux_used_factors(const PolyZonotope &P, const PolyLevelSet &C, const std::vector<int64_t> &ids) {
    std::vector<int64_t> kept, id;
    for (std::size_t k = 0; k < ids.size(); ++k) {
        bool used = false;
        for (const std::vector<int> &col : P.exponents()) {
            used = used || col[k] != 0;
        }
        for (const std::vector<int> &col : C.exponents()) {
            used = used || col[k] != 0;
        }
        if (used) {
            kept.push_back(int64_t(k));
            id.push_back(ids[k]);
        }
    }
    return {kept, id};
}

/// The exponent columns of P on the kept factors.
Exponents aux_exponents_on(const PolyZonotope &P, const std::vector<int64_t> &kept) {
    Exponents E;
    for (const std::vector<int> &col : P.exponents()) {
        std::vector<int> e;
        e.reserve(kept.size());
        for (const int64_t k : kept) {
            e.push_back(col[std::size_t(k)]);
        }
        E.push_back(std::move(e));
    }
    return E;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::compact(const std::optional<std::string> &method, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol, method);
    }

    // 1. the tolerance is resolved
    (void)resolve_tol(tol, c().dtype());
    // 2. the polynomial zonotope without unused generators
    const PolyZonotope P = poly_.compact_gens();
    // 3. the constraints without unused rows
    const PolyLevelSet C = cons_.compact();
    // 4. the factors some generator or monomial reads
    auto [kept, id] = aux_used_factors(P, C, ids());
    // 5. the exponents on the kept factors
    Exponents E = aux_exponents_on(P, kept);
    // 6. the compact set
    return {PolyZonotope(P.center(), P.generators(), P.independent_generators(), std::move(E),
                         std::move(id), detail::Verbatim{}),
            C.reindex_vars(kept)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
