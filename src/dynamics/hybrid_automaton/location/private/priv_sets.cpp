// priv_sets - the set helpers of the location's private functions
//
// A reachable set of a location is a zonotope or a zonotope bundle; these take it apart, put it
// together, test it against a polytope (an approximate test with the tolerance 1e-8), and give
// the bases of a guard hyperplane.
//
// Syntax:
//           std::vector<Zonotope> parts = priv_zonotopes(S);
//           Set S = priv_bundle(parts);
//
// See also: priv.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the guard and invariant tests that the sets of CORA carry themselves
// CORA.cpp: coracpp/location/guard_sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "global/gram_schmidt.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether one constraint of a level set has no solution anywhere (an unevaluable range proves
/// nothing).
bool aux_level_set_empty(const LevelSet &L) {
    try {
        const Interval F = L.fun_han(Interval::unbounded(L.dim()));
        const std::vector<double> lo = F.inf().data(), hi = F.sup().data();
        // one constraint that no point can satisfy is enough
        for (std::size_t i = 0; i < lo.size(); ++i) {
            const CompOp op = L.comp_ops()[i];
            if (op == CompOp::le && lo[i] > 0) {
                return true;
            }
            if (op == CompOp::lt && lo[i] >= 0) {
                return true;
            }
            if (op == CompOp::eq && (lo[i] > 0 || hi[i] < 0)) {
                return true;
            }
        }
    } catch (const Error &) {
        return false;
    }
    return false;
}

/// The vectors Q[j] as the columns of an (n, n) row-major matrix.
std::vector<double> aux_columns(const std::vector<std::vector<double>> &Q) {
    const std::size_t n = Q.size();
    std::vector<double> B(n * n);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            B[i * n + j] = Q[j][i];
        }
    }
    return B;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The zonotopes of a set: itself, those of a bundle, or the zonotope of a polynomial zonotope.
std::vector<Zonotope> priv_zonotopes(const Set &S) {
    // 1. a zonotope is its own zonotope
    if (S.is<Zonotope>()) {
        return {S.as<Zonotope>()};
    }
    // 2. a polynomial zonotope is handled through its zonotope
    if (S.is<PolyZonotope>()) {
        return {S.as<PolyZonotope>().zonotope()};
    }
    // 3. a bundle is the list of its zonotopes
    return S.as<ZonoBundle>().zonotopes();
}

/// One zonotope as itself, several as their bundle.
Set priv_bundle(std::vector<Zonotope> parts) {
    // 1. one part is the set itself
    if (parts.size() == 1) {
        return std::move(parts.front());
    }
    // 2. several parts are their bundle
    return ZonoBundle(std::move(parts));
}

/// Whether a set (zonotope, bundle or polynomial zonotope) meets a polytope, by the approximate
/// test with the tolerance numerics::kGuardMeet.
bool priv_meets(const Polytope &P, const Set &S) {
    // 1. a zonotope against the polytope
    if (S.is<Zonotope>()) {
        return P.is_intersecting(S.as<Zonotope>(), "approx", numerics::kGuardMeet);
    }
    // 2. a polynomial zonotope against the polytope
    if (S.is<PolyZonotope>()) {
        return S.as<PolyZonotope>().is_intersecting(P, numerics::kGuardMeet);
    }
    // 3. a bundle against the polytope
    return P.is_intersecting(S.as<ZonoBundle>(), "approx", numerics::kGuardMeet);
}


// The regions ----------------------------------------------------------------------------------

/// The same for an invariant or a guard that is a polytope or a level set: the level set evaluates
/// its constraints over the interval enclosure of the set.
bool priv_meets(const Region &R, const Set &S) {
    // 1. a polytope region meets by the polytope test
    if (const auto *P = std::get_if<Polytope>(&R)) {
        return priv_meets(*P, S);
    }
    // 2. a level set region meets where its constraints do over the enclosure of the set
    return std::get<LevelSet>(R).is_intersecting(*S, numerics::kGuardMeet);
}

/// Whether the region is certainly empty: a polytope by its constraints, a level set by the range
/// of one constraint over the whole space.
bool priv_region_empty(const Region &R) {
    // 1. a polytope is empty by its constraints
    if (const auto *P = std::get_if<Polytope>(&R)) {
        return P->representsa("emptySet");
    }
    // 2. a level set is empty if one constraint has no solution anywhere
    return aux_level_set_empty(std::get<LevelSet>(R));
}


// The point test ----------------------------------------------------------------------------------

/// Whether the point c (n) lies in the region, up to 100 eps.
bool priv_region_contains(const Region &R, const Tensor &c) {
    // 1. a point of a polytope region
    if (const auto *P = std::get_if<Polytope>(&R)) {
        return P->contains(c, "exact", numerics::kGuardSide).all();
    }
    // 2. a point of a level set region
    return std::get<LevelSet>(R).contains(c, numerics::kGuardSide).all();
}

/// The orthonormal basis (n, n) that Gram-Schmidt makes of the column a and the axes: the first
/// column is a / |a|.
Tensor priv_basis_of(const Tensor &a) {
    // 1. the orthonormal vectors
    const std::vector<std::vector<double>> Q = gram_schmidt(a.data());
    // 2. the vectors as the columns of the basis
    const std::vector<double> B = aux_columns(Q);
    // 3. the basis as a tensor like a
    return Tensor::like(a, B, {int64_t(Q.size()), int64_t(Q.size())});
}

/// Whether the guard is a hyperplane, maybe with inequalities, given by an equality.
bool priv_is_hyperplane(const Polytope &guard) {
    // 1. without an equality there is no normal to read, whatever the rows are up to a tolerance
    return guard.Ae().ndim() == 2 && guard.Ae().shape()[0] > 0 &&
           guard.representsa("conHyperplane", numerics::kGuardHyperplane);
}

/// The unit normal and offset of a hyperplane guard (its first equality).
std::pair<Tensor, double> priv_hyperplane(const Polytope &guard) {
    // 1. the normal of the equality
    const Tensor a = guard.Ae().slice(-2, 0, 1).matrix_transpose();
    // 2. its length
    const double norm = std::sqrt(a.square().sum().item());
    // 3. the equality normalized to a unit normal and its offset
    return {a / norm, guard.be().data()[0] / norm};
}

/// The matrix A of a LinearSys flow; a LinParamSys has none to evaluate during reach, nor a
/// NonlinearSys, so `what` fails with Error::not_supported.
const Tensor &priv_flow_matrix(const Location &loc) {
    // 1. the matrix of a linear flow
    if (const auto *sys = std::get_if<LinearSys>(&loc.flow())) {
        return sys->A();
    }
    // 2. no other flow has one
    CORA_FAIL(Error::not_supported,
              std::string("the flow of a LinParamSys cannot be evaluated during reach, "
                          "nor a nonlinear flow as a matrix"));
}

/// The flow at the point x (n) with the input at the center of U_state: f(x, u) for a nonlinear
/// flow, A x plus the center of the input set for a linear one.
Tensor priv_flow_at(const Location &loc, const Tensor &x, const Zonotope &U_state) {
    // 1. a nonlinear flow evaluates f
    if (const auto *sys = std::get_if<NonlinearSys>(&loc.flow())) {
        return sys->input_dim() == 0 ? sys->dynamics(x) : sys->dynamics(x, U_state.center());
    }
    // 2. a linear flow is A x plus the center of its input
    return priv_flow_matrix(loc).matmul(x.expand_dims(-1)).squeeze(-1) + U_state.center();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
