// priv_regions - the lift and the intersection of invariants and guards
//
// A polytope lifts by Polytope::lift (the new states free), a level set by renaming its variables.
// The intersection of two polytopes is Polytope::intersect; with a level set, the rows A x <= b
// and Ae x = be of a polytope become the equations a x - b <= 0 and ae x - be = 0, and the
// equations of both are kept.
//
// Syntax:
//           R = priv_region_lift(R, N, state_bind);
//           R = priv_region_intersect(R1, R2);
//           full = priv_region_is_fullspace(R);
//
// See also: priv_regions.h

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA lifts and intersects any contSet; here the two classes of a Region
// CORA.cpp: coracpp/hybridAutomaton/regions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/hybrid_automaton/private/priv_regions.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"

#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

using cora::tensor::Expr;
using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of a polytope as the equations of a level set: a x - b <= 0 and ae x - be = 0.
LevelSet aux_level_set(const Polytope &P) {
    const Polytope::Constraints C = P.constraints();
    const int64_t n = P.dim();
    std::vector<Expr> eq;
    std::vector<CompOp> ops;
    // one row of A (rows, n) and b
    const auto add = [&](const Tensor &A, const Tensor &b, CompOp op) {
        const std::vector<double> a = A.data(), v = b.data();
        for (std::size_t i = 0; i < v.size(); ++i) {
            Expr e(-v[i]);
            for (int64_t j = 0; j < n; ++j) {
                const double w = a[i * std::size_t(n) + std::size_t(j)];
                e = w == 0.0 ? e : e + Expr(w) * Expr::var(int(j));
            }
            eq.push_back(e);
            ops.push_back(op);
        }
    };
    add(C.A, C.b, CompOp::le);
    add(C.Ae, C.be, CompOp::eq);
    return LevelSet(eq, n, ops);
}

/// The variables state_bind[j] for the variables j of a level set.
std::vector<Expr> aux_renamed(const std::vector<int64_t> &state_bind) {
    std::vector<Expr> values;
    values.reserve(state_bind.size());
    for (const int64_t s : state_bind) {
        values.push_back(Expr::var(int(s)));
    }
    return values;
}

/// The number of rows of a constraint matrix (none if it is undefined).
int64_t aux_rows(const Tensor &A) { return A.defined() && A.ndim() == 2 ? A.shape()[0] : 0; }

/// The level set of a region.
LevelSet aux_as_level_set(const Region &R) {
    if (const LevelSet *L = region_level_set(R)) {
        return *L;
    }
    return aux_level_set(std::get<Polytope>(R));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Region priv_region_lift(const Region &R, int64_t N, const std::vector<int64_t> &state_bind) {
    // 1. a polytope: the new states free
    if (const auto *P = std::get_if<Polytope>(&R)) {
        return P->lift(N, state_bind);
    }
    // 2. a level set: variable j renamed to state_bind[j]
    const LevelSet &L = std::get<LevelSet>(R);
    return LevelSet(tensor::substitute(L.equations(), aux_renamed(state_bind)), N, L.comp_ops());
}

Region priv_region_intersect(const Region &R1, const Region &R2) {
    // 1. the polytopes, if both are
    const auto *P1 = std::get_if<Polytope>(&R1);
    const auto *P2 = std::get_if<Polytope>(&R2);
    // 2. two polytopes stay one
    if (P1 && P2) {
        return P1->intersect(*P2);
    }
    // 3. else the level sets of both
    const LevelSet L1 = aux_as_level_set(R1), L2 = aux_as_level_set(R2);
    std::vector<Expr> eq = L1.equations();
    std::vector<CompOp> ops = L1.comp_ops();
    // 4. the equations of the second after those of the first
    eq.insert(eq.end(), L2.equations().begin(), L2.equations().end());
    ops.insert(ops.end(), L2.comp_ops().begin(), L2.comp_ops().end());
    return LevelSet(eq, L1.dim(), ops);
}

bool priv_region_is_fullspace(const Region &R) {
    // 1. the polytope, if it is one
    const auto *P = std::get_if<Polytope>(&R);
    // 2. a level set is never the full space
    if (!P) {
        return false;
    }
    // 3. a polytope without rows is
    const Polytope::Constraints C = P->constraints();
    return aux_rows(C.A) == 0 && aux_rows(C.Ae) == 0;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
