// priv_meets_polytope - CORALean test of a set of a location against a polytope
//
// A set is apart from a polytope if one row of the polytope has the whole set strictly beyond it:
// an inequality a'x <= b with b below the lowest value of a'x over the zonotope c + G xi, which is
// a'c - sum_j |a'g_j|, or an equality with be outside the range of a'x. A bundle is apart if one of
// its zonotopes is (CORALean IsDisjoint of a polytope with a zonotope and with a bundle, at
// nearest, without a tolerance); a polynomial zonotope is tested by its enclosing zonotope. The set
// meets the polytope unless it is apart, so a NaN or an overflow keeps it.
//
// Syntax:
//           bool meets = priv_meets(P, S);
//
// Inputs:
//           P - a polytope
//           S - a zonotope, a zonotope bundle or a polynomial zonotope
//
// Outputs:
//           meets - false only if S lies strictly beyond a row of P
//
// See also: priv_sets.cpp, Polytope::is_intersecting

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the guard and invariant test that the sets of CORA carry themselves
// CORALean: Specification/Instances.lean
// CORA.cpp: coracpp/location/guard_test

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <cmath>
#include <cstddef>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A zonotope in host numbers: the center (n) and the generators (h x n, one per row).
struct HostZonotope {
    std::vector<double> c, G;
};

/// sum_k a_k x_k, summed from the last term, a the n numbers from `a` on.
double aux_dot(const double *a, const double *x, std::size_t n) {
    double sum = 0;
    for (std::size_t k = n; k-- > 0;) {
        sum = a[k] * x[k] + sum;
    }
    return sum;
}

/// The upper bound a'c + sum_j |a'g_j| of a'x over the zonotope, the generators summed from the
/// last.
double aux_upper(const std::vector<double> &a, const HostZonotope &Z) {
    const std::size_t n = Z.c.size(), h = Z.G.size() / n;
    double radius = 0;
    for (std::size_t j = h; j-- > 0;) {
        radius = std::fabs(aux_dot(a.data(), Z.G.data() + j * n, n)) + radius;
    }
    return (aux_dot(a.data(), Z.c.data(), n) + radius) + 0.0;
}

/// Whether b lies strictly below the lowest value of a'x (equality: or strictly above the
/// highest).
bool aux_beyond(const double *row, double b, bool equality, const HostZonotope &Z) {
    std::vector<double> a(row, row + Z.c.size()), negated = a;
    for (double &x : negated) {
        x = -x;
    }
    return b < -aux_upper(negated, Z) || (equality && aux_upper(a, Z) < b);
}

/// Whether one row of the polytope has the whole zonotope strictly beyond it.
bool aux_disjoint(const Polytope::Constraints &C, const Zonotope &Z) {
    const HostZonotope H{Z.center().data(), Z.generators().data()};
    const std::size_t n = H.c.size();
    const std::vector<double> A = C.A.data(), b = C.b.data(), Ae = C.Ae.data(), be = C.be.data();
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (aux_beyond(A.data() + i * n, b[i], false, H)) {
            return true;
        }
    }
    for (std::size_t i = 0; i < be.size(); ++i) {
        if (aux_beyond(Ae.data() + i * n, be[i], true, H)) {
            return true;
        }
    }
    return false;
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_meets(const Polytope &P, const Set &S) {
    // 1. the rows of the polytope
    const Polytope::Constraints C = P.constraints();
    // 2. a zonotope, and a polynomial zonotope through its enclosure
    if (!S.is<ZonoBundle>()) {
        return !aux_disjoint(C, priv_zonotopes(S).front());
    }
    // 3. a bundle is apart if one of its zonotopes is
    for (const Zonotope &Z : S.as<ZonoBundle>().zonotopes()) {
        if (aux_disjoint(C, Z)) {
            return false;
        }
    }
    // 4. no member is apart: the bundle meets the polytope
    return true;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
