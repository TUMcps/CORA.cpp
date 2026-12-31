// priv_contracted_zonotope - the zonotope of a constrained polynomial zonotope, or none if empty
//
// The factor domain [-1, 1]^p is cut by the constraint rows with the method ("none": not at all),
// and the zonotope of the polynomial zonotope on that domain is returned; none if no value of the
// factors is left.
//
// Syntax:
//           Z = priv_contracted_zonotope(cPZ, method);
//
// See also: zonotope, interval, priv_contract_poly

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: what zonotope and the interval enclosures of the methods share

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_poly_zono/methods.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::optional<Zonotope> priv_contracted_zonotope(const ConPolyZono &S, const std::string &method) {
    // 1. the whole domain [-1, 1]^p of the factors
    const int64_t p = int64_t(S.ids().size());
    std::optional<Interval> domain =
        Interval(Tensor::like(S.c(), std::vector<double>(std::size_t(p), -1.0), {p}),
                 Tensor::like(S.c(), std::vector<double>(std::size_t(p), 1.0), {p}));
    // 2. cut by the constraints
    if (S.A().shape()[0] > 0 && method != "none") {
        domain = methods::con_poly_zono_contraction().call(method, S.A(), S.b(),
                                                           S.constraint_exponents(), *domain);
    }
    // 3. nothing left: the set is empty
    if (!domain) {
        return std::nullopt;
    }
    // 4. the zonotope of the polynomial zonotope on it
    return S.poly_part().get_subset(S.ids(), *domain).zonotope();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
