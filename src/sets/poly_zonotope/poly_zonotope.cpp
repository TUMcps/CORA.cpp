// poly_zonotope - the constructors of a polynomial zonotope, checked
//
//           pZ = {c + sum_j (prod_i a_i^E[j][i]) g_j + sum_k b_k gi_k | a_i, b_k in [-1, 1]}
//
// The constructor checks the shapes, adds the dependent generators of equal exponents and drops the
// generators that are zero (also the zero independent ones). The constructor with the tag
// detail::Normalized takes exponents that are distinct already and drops the zero generators only;
// the one with detail::Verbatim keeps every generator as given. A zonotope or an interval gives
// dependent generators with E = I. The sets of other classes are refused: conversions.cpp.
//
// Syntax:
//           PolyZonotope pZ(c, G, GI, E, id);
//           PolyZonotope pZ(c, G, GI, E, id, detail::Normalized{});
//           PolyZonotope pZ(c, G, GI, E, id, detail::Verbatim{});
//           PolyZonotope pZ(Z);
//           PolyZonotope pZ(I);
//           PolyZonotope pZ(cz);
//           PolyZonotope pZ(C);
//           PolyZonotope pZ(ell);
//           PolyZonotope pZ(P);
//           PolyZonotope pZ(bundle);
//           PolyZonotope pZ = PolyZonotope::empty(n);
//           PolyZonotope pZ = PolyZonotope::origin(n);
//
// Inputs:
//           c - center (n)
//           G - dependent generators (h, n), one per row
//           GI - independent generators (q, n), one per row
//           E - exponents (h, p): E[j][i] is the exponent of the factor i in the generator j,
//             nonnegative integers
//           id - identifiers of the p factors (p), integers
//           Z - a zonotope of dimension n, not a batch
//           I - an interval of dimension n, not empty
//           cz - a constrained zonotope: Error::not_supported
//           C - a capsule: Error::not_supported
//           ell - an ellipsoid: Error::not_supported
//           P - a polytope: Error::not_supported
//           bundle - a zonotope bundle: Error::not_supported
//           n - the dimension
//
// Outputs:
//           pZ - the polynomial zonotope with center c, dependent generators G, independent
//             generators GI, exponents E and identifiers id; the one of Z or I, whose generators
//             are dependent with E = I and new identifiers (fresh_ids); the set {0} (origin); empty
//             raises Error::not_supported
//
// See also: empty, origin, conversions, Zonotope::poly_zonotope
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Sparse polynomial zonotopes: a novel set representation for
//        reachability analysis", IEEE TAC, 2021.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polyZonotope/polyZonotope.m
// CORA: contSet/@interval/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_flat.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The indices of the rows of G that are not zero: a zero generator adds nothing.
std::vector<int64_t> aux_nonzero_indices(const Tensor &G) {
    const int64_t q = G.shape()[0], n = G.shape()[1];
    const std::vector<double> g = G.data();
    std::vector<int64_t> keep;
    for (int64_t j = 0; j < q; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            if (g[std::size_t(j * n + i)] != 0.0) {
                keep.push_back(j);
                break;
            }
        }
    }
    return keep;
}

/// The rows of GI that are not zero: a zero independent generator adds nothing.
Tensor aux_nonzero_rows(const Tensor &GI) {
    const std::vector<int64_t> keep = aux_nonzero_indices(GI);
    return int64_t(keep.size()) == GI.shape()[0] ? GI : priv_rows(GI, keep);
}

/// The exponent columns j of E.
Exponents aux_columns(const Exponents &E, const std::vector<int64_t> &columns) {
    Exponents out;
    for (const int64_t j : columns) {
        out.push_back(E[std::size_t(j)]);
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::PolyZonotope are wrong.
void aux_check_inputs(const Tensor &c_, const Tensor &G, const Tensor &GI_, const Exponents &E,
                      const std::vector<int64_t> &id_) {
    // the tensors, then the shapes of the center and of both generator matrices
    if (!(c_.defined() && G.defined() && GI_.defined())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the center and the generators must be tensors"));
    }
    if (!(c_.ndim() == 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the center must be a vector (n), got the shape " + shape_text(c_.shape()));
    }
    const int64_t n = c_.shape()[0];
    // one generator per row: G (h, n), GI (q, n)
    if (!(G.ndim() == 2 && G.shape()[1] == n && GI_.ndim() == 2 && GI_.shape()[1] == n)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the generator rows need " + std::to_string(n) +
                      " entries (the dimension of the center), got the shapes " +
                      shape_text(G.shape()) + " and " + shape_text(GI_.shape()));
    }
    // the exponents: one column per dependent generator, one entry per identifier, nonnegative
    if (!(int64_t(E.size()) == G.shape()[0])) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the exponent matrix needs one column per dependent generator (" +
                      std::to_string(G.shape()[0]) + "), got " + std::to_string(E.size()));
    }
    for (const std::vector<int> &col : E) {
        if (!(col.size() == id_.size())) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "every exponent column needs one entry per identifier (" +
                          std::to_string(id_.size()) + "), got " + std::to_string(col.size()));
        }
        if (!(std::all_of(col.begin(), col.end(), [](int e) { return e >= 0; }))) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("the exponents must be nonnegative"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Constructors ------------------------------------------------------------------------------------

// NOLINTNEXTLINE(performance-unnecessary-value-param): by value as the other constructors
PolyZonotope::PolyZonotope(Tensor c, Tensor G, Tensor GI, Exponents E, std::vector<int64_t> id)
    : ContSet(kClassId), c_(std::move(c)), GI_(std::move(GI)), id_(std::move(id)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_, G, GI_, E, id_);
    }

    // 1. the counter of new identifiers counts on above these
    priv_reserve_ids(id_);
    // 2. equal exponents add, zero generators go
    MergedColumns merged = priv_merge_columns(G, E);
    // 3. the generators
    G_ = std::move(merged.G);
    // 4. the exponents
    E_ = std::move(merged.E);
    // 5. no zero independent generator
    GI_ = aux_nonzero_rows(GI_);
}

PolyZonotope::PolyZonotope(Tensor c, Tensor G, const Tensor &GI, Exponents E,
                           std::vector<int64_t> id, detail::Normalized)
    : ContSet(kClassId), c_(std::move(c)), G_(std::move(G)), GI_(aux_nonzero_rows(GI)),
      E_(std::move(E)), id_(std::move(id)) {
    // 1. the counter of new identifiers counts on above these
    priv_reserve_ids(id_);
    // 2. the dependent generators that are not zero
    const std::vector<int64_t> keep = aux_nonzero_indices(G_);
    // 3. none is zero: nothing to drop
    if (int64_t(keep.size()) == G_.shape()[0]) {
        return;
    }
    // 4. their exponents
    E_ = aux_columns(E_, keep);
    // 5. the generators
    G_ = priv_rows(G_, keep);
}

PolyZonotope::PolyZonotope(Tensor c, Tensor G, Tensor GI, Exponents E, std::vector<int64_t> id,
                           detail::Verbatim)
    : ContSet(kClassId), c_(std::move(c)), G_(std::move(G)), GI_(std::move(GI)), E_(std::move(E)),
      id_(std::move(id)) {
    // 1. the counter of new identifiers counts on above these
    priv_reserve_ids(id_);
}

PolyZonotope PolyZonotope::tensor(const Tensor &c, const Tensor &G, const Tensor &GI, Exponents E,
                                  std::vector<int64_t> id, const Shape &shape) {
    // 1. the entries of the elements as vectors
    PolyZonotope S(priv_flat(c, shape), priv_flat(G, shape), priv_flat(GI, shape), std::move(E),
                   std::move(id));
    // 2. with the shape
    S.set_tensor_shape(shape);
    return S;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
