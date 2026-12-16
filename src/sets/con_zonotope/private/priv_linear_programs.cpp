// priv_linear_programs - the linear programs of a constrained zonotope: ranges and emptiness
//
// The programs are those of the factor polytope in the unit box (Polytope::LinearPrograms); here
// only the affine map c + G x is added.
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
// See also: priv_blocks, Polytope::LinearPrograms

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB hands its matrices to CORAlinprog as they are
// CORA.cpp: coracpp/conZonotope/factor_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/con_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The cost G'd of the function d'(c + G x), the generator part.
std::vector<double> aux_cost(const HostConZonotope &H, const std::vector<double> &d) {
    std::vector<double> f(std::size_t(H.m), 0.0);
    for (int64_t j = 0; j < H.m; ++j) {
        for (int64_t i = 0; i < H.n; ++i) {
            f[j] += d[i] * H.G[i * H.m + j];
        }
    }
    return f;
}

/// The offset d'c of the function d'(c + G x).
double aux_offset(const HostConZonotope &H, const std::vector<double> &d) {
    double offset = 0.0;
    for (int64_t i = 0; i < H.n; ++i) {
        offset += d[i] * H.c[i];
    }
    return offset;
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
    // 1. the least and the largest value of d'G x over the factors
    const std::optional<std::pair<double, double>> r = H.factors.range(aux_cost(H, d));
    // 2. none if no factors exist
    if (!r) {
        return std::nullopt;
    }
    // 3. the offset d'c
    const double offset = aux_offset(H, d);
    // 4. the range of d'(c + G x)
    return std::pair{offset + r->first, offset + r->second};
}

std::optional<PrivSupport> priv_support(const HostConZonotope &H, const std::vector<double> &d) {
    // 1. the factors that maximize d'G x
    const std::optional<Polytope::LinearPrograms::Maximum> best = H.factors.maximum(aux_cost(H, d));
    // 2. none if no factors exist
    if (!best) {
        return std::nullopt;
    }
    // 3. the point c + G x of the maximizer
    const std::vector<double> point = aux_point(H, best->x);
    // 4. the largest value of d'(c + G x) and its point
    return PrivSupport{aux_offset(H, d) + best->value, point};
}


// Emptiness and ranges ----------------------------------------------------------------------------

bool priv_is_empty(const HostConZonotope &H) { return H.factors.is_empty(); }

std::pair<std::vector<double>, std::vector<double>> priv_factor_ranges(const HostConZonotope &H) {
    // 1. the least and the largest value of every factor
    return H.factors.bounds();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
