// representsa - whether a zonotope is also a set of another type, as CORA's zonotope.representsa_
//
// The norm of a zero generator is up to the machine epsilon. The converted set (CORA's second
// output) is not returned: use the conversions. "conHyperplane" and "ellipsoid" are refused
// (Error::not_supported), as CORA does, and so is "polygon", for which CORA's switch has no case.
// Not a batch.
//
// Syntax:
//           bool res = Z.representsa(type);
//           bool res = Z.representsa(type, tol);
//
// Inputs:
//           type - CORA's name of a set type ("origin", "point", "interval", "zonotope", ...)
//           tol - what counts as zero; default: the repository tolerance
//
// Outputs:
//           res - whether the set is exactly such a set, judged without its zero generators
//
// See also: is_full_dim, rank, compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/representsa_.m
// CORA: contSet/@contSet/representsa.m
// CORA: matrixSet/@matZonotope/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/within_tol.h"

#include <algorithm>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The types of CORA's representsa.
const char *const kTypes[] = {
    "capsule",    "conPolyZono", "conHyperplane", "conZonotope", "ellipsoid",    "halfspace",
    "interval",   "levelSet",    "polygon",       "polytope",    "polyZonotope", "probZonotope",
    "zonoBundle", "zonotope",    "origin",        "point",       "hyperplane",   "parallelotope",
    "convexSet",  "emptySet",    "fullspace"};

/// Whether the 0/1 mask holds everywhere.
bool aux_all(const Tensor &mask) { return mask.numel() == 0 || mask.min().item() != 0; }


// Checks ------------------------------------------------------------------------------------------

/// Raises if the type is unknown to CORA, the tolerance is negative, the set is a batch, or the
/// comparison with the type is not supported.
void aux_check_inputs(const std::string &type, const Tol &tol, const Tensor &c, int64_t elem_rank) {
    if (!(std::find(std::begin(kTypes), std::end(kTypes), type) != std::end(kTypes))) {
        CORA_FAIL(Error::wrong_value,
                  "representsa: '" + type + "' is not a type of set that CORA knows");
    }
    check_tol(tol, c.dtype(), "representsa");
    if (elem_rank == 2) {
        if (!(c.ndim() == 2)) {
            CORA_FAIL(Error::not_supported,
                      std::string("representsa: not supported for a batch of sets"));
        }
        return;
    }
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("representsa: it supports a single zonotope, not a batch"));
    }
    if (!(type != "conHyperplane" && type != "ellipsoid" && type != "polygon")) {
        CORA_FAIL(Error::not_supported,
                  "representsa: the comparison of a zonotope with '" + type + "' is not supported");
    }
}


// Steps -------------------------------------------------------------------------------------------

/// Whether the zonotope is the origin or a point, of the compacted zonotope Z (type "origin" or
/// "point").
bool aux_is_point(const Zonotope &Z, const std::string &type, double tol) {
    const int64_t gens = Z.nr_generators();
    const auto norm_of_radius = [&] {
        return Z.generators()
            .matrix_transpose()
            .abs_sum()
            .vector_norm(Tensor::Norm::two, -2, true)
            .item();
    };
    if (type == "origin") {
        return (gens == 0 && aux_all(within_tol(Z.center().expand_dims(-1),
                                                Z.center().expand_dims(-1).zeros_like(), tol))) ||
               Z.interval().norm().item() <= tol;
    }
    return gens == 0 || norm_of_radius() <= tol;
}

/// Whether the zonotope is the set of the type, for the types its dimension and number of
/// generators decide: the sets that every zonotope is, and the ones that none is.
bool aux_decided_by_generators(const Zonotope &Z, const std::string &type, double tol) {
    const int64_t n = Z.dim(), gens = Z.nr_generators();
    if (type == "capsule") {
        return n == 1 || gens <= 1;
    }
    if (type == "interval") {
        return priv_is_box(Z, tol);
    }
    if (type == "parallelotope") {
        return n == 1 || (gens == n && Z.is_full_dim());
    }
    return type != "halfspace" && type != "probZonotope" && type != "hyperplane" &&
           type != "emptySet" && type != "fullspace";
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Zonotope::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol_arg, c_, elem_rank_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 2. a matrix zonotope as the zonotope of its stacked matrices (CORA's matZonotope.representsa)
    if (elem_rank_ == 2) {
        return stacked().representsa(type, tol);
    }
    // 3. CORA judges the zonotope without its zero generators
    const Zonotope Z = compact("zeros", machine_eps(c_.dtype()));
    // 4. the special types first: the origin and a point
    if (type == "origin" || type == "point") {
        return aux_is_point(Z, type, tol);
    }
    // 5. the other types follow from the dimension and the generators
    return aux_decided_by_generators(Z, type, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
