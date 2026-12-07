// poly_zonotope - the constructors of a polynomial zonotope, checked, as CORA's polyZonotope
//
// The constructor checks the shapes, merges the dependent generators with equal exponents and
// drops the generators that are zero (CORA's removeRedundantExponents and the zero columns). A
// zonotope or a box gives dependent generators with E = I.
//
// Syntax:
//           PolyZonotope pZ(c, G, GI, E, id);   PolyZonotope pZ(Z);   PolyZonotope pZ(I);
//
// Inputs:
//           c - center (n)
//           G - dependent generators (n, h)
//           GI - independent generators (n, q)
//           E - the exponents of the h generators over p factors
//           id - the p identifiers
//
// Outputs:
//           pZ - the polynomial zonotope
//
// See also: zonotope, exact_plus
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Sparse polynomial zonotopes: a novel set representation for
//        reachability analysis", IEEE TAC, 2021.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polyZonotope/polyZonotope.m
// CORA: contSet/@zonotope/polyZonotope.m
// CORA: contSet/@interval/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "global/format.h"

#include <algorithm>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The exponent matrix I of h generators over h factors.
Exponents aux_identity(int64_t h) {
    Exponents E(std::size_t(h), std::vector<int>(std::size_t(h), 0));
    for (int64_t j = 0; j < h; ++j) {
        E[std::size_t(j)][std::size_t(j)] = 1;
    }
    return E;
}

/// The identifiers 1, ..., p.
std::vector<int64_t> aux_ids(int64_t p) {
    std::vector<int64_t> id(static_cast<std::size_t>(p), 0);
    for (int64_t i = 0; i < p; ++i) {
        id[std::size_t(i)] = i + 1;
    }
    return id;
}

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
                  std::string("PolyZonotope: the center and the generators must be tensors"));
    }
    if (!(c_.ndim() == 1)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "PolyZonotope: the center must be a vector (n), got the shape " +
                      shape_text(c_.shape()));
    }
    const int64_t n = c_.shape()[0];
    // one generator per row: G (h, n), GI (q, n)
    if (!(G.ndim() == 2 && G.shape()[1] == n && GI_.ndim() == 2 && GI_.shape()[1] == n)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "PolyZonotope: the generator rows need " + std::to_string(n) +
                      " entries (the dimension of the center), got the shapes " +
                      shape_text(G.shape()) + " and " + shape_text(GI_.shape()));
    }
    // the exponents: one column per dependent generator, one entry per identifier, nonnegative
    if (!(int64_t(E.size()) == G.shape()[0])) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "PolyZonotope: the exponent matrix needs one column per dependent generator (" +
                      std::to_string(G.shape()[0]) + "), got " + std::to_string(E.size()));
    }
    for (const std::vector<int> &col : E) {
        if (!(col.size() == id_.size())) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "PolyZonotope: every exponent column needs one entry per identifier (" +
                          std::to_string(id_.size()) + "), got " + std::to_string(col.size()));
        }
        if (!(std::all_of(col.begin(), col.end(), [](int e) { return e >= 0; }))) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      std::string("PolyZonotope: the exponents must be nonnegative"));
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

    // 1. equal exponents add, zero generators go
    MergedColumns merged = priv_merge_columns(G, E);
    // 2. the generators
    G_ = std::move(merged.G);
    // 3. the exponents
    E_ = std::move(merged.E);
    // 4. no zero independent generator
    GI_ = aux_nonzero_rows(GI_);
}

PolyZonotope::PolyZonotope(Tensor c, Tensor G, const Tensor &GI, Exponents E,
                           std::vector<int64_t> id, detail::Normalized)
    : ContSet(kClassId), c_(std::move(c)), G_(std::move(G)), GI_(aux_nonzero_rows(GI)),
      E_(std::move(E)), id_(std::move(id)) {
    // 1. the dependent generators that are not zero
    const std::vector<int64_t> keep = aux_nonzero_indices(G_);
    // 2. none is zero: nothing to drop
    if (int64_t(keep.size()) == G_.shape()[0]) {
        return;
    }
    // 3. their exponents
    E_ = aux_columns(E_, keep);
    // 4. the generators
    G_ = priv_rows(G_, keep);
}

PolyZonotope::PolyZonotope(Tensor c, Tensor G, Tensor GI, Exponents E, std::vector<int64_t> id,
                           detail::Verbatim)
    : ContSet(kClassId), c_(std::move(c)), G_(std::move(G)), GI_(std::move(GI)), E_(std::move(E)),
      id_(std::move(id)) {}


// From the other sets -----------------------------------------------------------------------------

// the zonotope: its generators are dependent with the identity exponents
PolyZonotope::PolyZonotope(const Zonotope &Z)
    : PolyZonotope(Z.center(), Z.generators(), Z.center().zeros_like({0, Z.dim()}),
                   aux_identity(Z.nr_generators()), aux_ids(Z.nr_generators())) {}

PolyZonotope::PolyZonotope(const ConZonotope &)
    : PolyZonotope(detail::refuse_conversion<PolyZonotope>(
          "PolyZonotope(ConZonotope): CORA converts through the vertices of the polytope "
          "(contSet/@conZonotope/polyZonotope.m)")) {}

PolyZonotope::PolyZonotope(const Capsule &)
    : PolyZonotope(detail::refuse_conversion<PolyZonotope>(
          // the next step of the same case
          "PolyZonotope(Capsule): CORA parametrizes the capsule by "
          "Taylor models (contSet/@capsule/polyZonotope.m)")) {}

PolyZonotope::PolyZonotope(const Ellipsoid &)
    : PolyZonotope(detail::refuse_conversion<PolyZonotope>(
          "PolyZonotope(Ellipsoid): CORA parametrizes the ellipsoid by Taylor models "
          "(contSet/@ellipsoid/polyZonotope.m)")) {}

PolyZonotope::PolyZonotope(const Polytope &)
    : PolyZonotope(detail::refuse_conversion<PolyZonotope>(
          "PolyZonotope(Polytope): CORA converts through the "
          "vertices (contSet/@polytope/polyZonotope.m)")) {}

PolyZonotope::PolyZonotope(const ZonoBundle &)
    : PolyZonotope(detail::refuse_conversion<PolyZonotope>(
          "PolyZonotope(ZonoBundle): CORA converts through the vertices of the polytope "
          "(contSet/@zonoBundle/polyZonotope.m)")) {}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
