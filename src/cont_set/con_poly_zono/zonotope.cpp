// zonotope - a zonotope that contains a constrained polynomial zonotope
//
// An enclosure: the factor domain [-1, 1]^p is contracted with the constraint rows by the method,
// the set is restricted to that domain, and the zonotope of the polynomial zonotope that results
// keeps the odd generators, halves the all-even ones into the center and joins the constants to it.
// The constraints enter only through the contracted domain; what the contraction leaves is not cut.
// Raises Error::empty_set if the contraction shows that no point of the domain solves the
// constraints and Error::wrong_value for an unknown method.
//
// Syntax:
//           Z = cPZ.zonotope();
//           Z = cPZ.zonotope(method);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           method - the contraction of the factor domain (optional):
//             "linearize" (default)   the rows as parallel planes, one linear program per bound
//             "forwardBackward"       the forward-backward contractor
//             "polynomial"            box consistency with the extremal functions of each factor
//             "interval"              the rows as parallel planes, solved for one factor at a time
//             "all"                   all four in turn
//             "none"                  no contraction: the domain [-1, 1]^p
//             "drop"                  the exponents and the constraints dropped: both blocks of
//                                     generators side by side
//
// Outputs:
//           Z - the zonotope that contains the set
//
// See also: interval, poly_zonotope, get_subset

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       25-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/cont_set/zonotope/zonotope.h"
#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the method of ConPolyZono::zonotope is unknown.
void aux_check_inputs(const std::string &method) {
    const std::vector<std::string> known = {
        "linearize", "forwardBackward", "polynomial", "interval", "all", "none", "drop"};
    if (std::find(known.begin(), known.end(), method) == known.end()) {
        CORA_FAIL(Error::wrong_value, "zonotope: unknown method '" + method + "'");
    }
}


// The domain --------------------------------------------------------------------------------------

/// The domain [-1, 1]^p of the factors, cut by the constraints with the method ("none": whole).
Interval aux_domain(const ConPolyZono &S, const std::string &method) {
    const int64_t p = int64_t(S.ids().size());
    const Interval whole(Tensor::like(S.c(), std::vector<double>(std::size_t(p), -1.0), {p}),
                         Tensor::like(S.c(), std::vector<double>(std::size_t(p), 1.0), {p}));
    if (S.A().shape()[0] == 0 || method == "none") {
        return whole;
    }
    const std::optional<Interval> cut =
        priv_contract_poly(S.A(), S.b(), S.constraint_exponents(), p, method);
    if (!cut) {
        CORA_FAIL(Error::empty_set, "zonotope: the constraints leave no point of the domain");
    }
    return *cut;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope ConPolyZono::zonotope(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
    }

    // 1. the dependent and the independent generators side by side
    if (method == "drop") {
        return {c(), Tensor::concat({generators(), independent_generators()}, -2)};
    }
    // 2. the polynomial zonotope on the contracted domain of the factors
    const PolyZonotope S = poly_part().get_subset(ids(), aux_domain(*this, method));
    // 3. its zonotope
    return S.zonotope();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
