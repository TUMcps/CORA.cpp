// priv_linear_programs - the linear programs of a constrained zonotope: ranges and emptiness
//
// The programs are those of the factor polytope in the unit box (Polytope::LinearPrograms); the
// range and the support of d'(c + G x) are checked as one affine function (linprog_certify_affine).
//
// Syntax:
//           HostConZonotope H = priv_host_con_zonotope(cz);
//           auto r = priv_range(H, d);
//           bool empty = priv_is_empty(H);
//           auto lo_hi = priv_factor_ranges(H);
//
// Inputs:
//           H - a single constrained zonotope on the host
//           d - a direction (n values)
//
// Outputs:
//           R - the range of a linear function, a support point or whether no factor vector exists
//
// See also: priv_blocks, Polytope::LinearPrograms, linprog_certify_affine

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB hands its matrices to CORAlinprog as they are
// CORA.cpp: coracpp/conZonotope/factor_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The functions d'(c + G x) of the directions over the factors, checked: G'd and d'c exact, each
/// bound rounded once, outward.
std::vector<LinProgCertificate> aux_certify(const HostConZonotope &H,
                                            const std::vector<std::vector<double>> &directions) {
    return linprog_certify_affine(H.factors.program(), H.G, H.c, directions);
}

/// The direction negated: the maximum along d is the negated minimum along -d.
std::vector<double> aux_negated(std::vector<double> d) {
    for (double &x : d) {
        x = -x;
    }
    return d;
}

/// The factors of the maximum: the point that holds exactly, else the solver's, else NaN.
std::vector<double> aux_maximizer(LinProgCertificate best, int64_t m) {
    std::vector<double> x = best.point ? std::move(*best.point) : std::move(best.solved.x);
    if (x.size() != std::size_t(m)) {
        x.assign(std::size_t(m), std::numeric_limits<double>::quiet_NaN());
    }
    return x;
}

/// The point c + G x of the set for the factors x.
std::vector<double> aux_point(const HostConZonotope &H, const std::vector<double> &x) {
    std::vector<double> point = H.c;
    for (int64_t i = 0; i < H.n; ++i) {
        for (int64_t j = 0; j < H.m; ++j) {
            point[i] += H.G[i * H.m + j] * x[j];
        }
    }
    return point;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Host copy ---------------------------------------------------------------------------------------

HostConZonotope priv_host_con_zonotope(const ConZonotope &cz) {
    // 1. the programs run on one set; a batch has no single constraint matrix
    if (cz.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported, "a linear program per set supports a single "
                                        "set, not a batch");
    }
    // 2. the dimension, the numbers of generators and constraints, the values and the programs
    return {cz.dim(),
            cz.nr_generators(),
            cz.A().shape()[0],
            cz.c().data(),
            cz.generators().matrix_transpose().data(),
            cz.factor_programs()};
}


// Ranges and supports -----------------------------------------------------------------------------

std::optional<std::pair<double, double>> priv_range(const HostConZonotope &H,
                                                    const std::vector<double> &d) {
    // 1. without factors no program says whether the set is empty
    if (H.m == 0 && H.factors.is_empty()) {
        return std::nullopt;
    }
    // 2. the least value of d'(c + G x) and, negated, of -d'(c + G x), checked
    const std::vector<LinProgCertificate> both = aux_certify(H, {d, aux_negated(d)});
    // 3. a set proved empty has no range
    if (both[0].empty) {
        return std::nullopt;
    }
    // 4. the proved bounds of the two ends, +-Inf where none is proved
    const double inf = std::numeric_limits<double>::infinity();
    return std::pair{both[0].lower.value_or(-inf), both[1].lower ? -*both[1].lower : inf};
}

std::optional<PrivSupport> priv_support(const HostConZonotope &H, const std::vector<double> &d) {
    // 1. without factors no program says whether the set is empty
    if (H.m == 0 && H.factors.is_empty()) {
        return std::nullopt;
    }
    // 2. the maximum of d'(c + G x) is the negated minimum along -d, checked
    LinProgCertificate best = aux_certify(H, {aux_negated(d)}).front();
    // 3. a set proved empty has no maximum
    if (best.empty) {
        return std::nullopt;
    }
    // 4. the proved bound (+Inf where none is) and the point c + G x of the maximizer
    const double value = best.lower ? -*best.lower : std::numeric_limits<double>::infinity();
    return PrivSupport{value, aux_point(H, aux_maximizer(std::move(best), H.m))};
}


// Emptiness and ranges ----------------------------------------------------------------------------

bool priv_is_empty(const HostConZonotope &H) { return H.factors.is_empty(); }

std::pair<std::vector<double>, std::vector<double>> priv_factor_ranges(const HostConZonotope &H) {
    // 1. the least and the largest value of every factor
    return H.factors.bounds();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
