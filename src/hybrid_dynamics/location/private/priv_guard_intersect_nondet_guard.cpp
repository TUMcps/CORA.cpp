// priv_guard_intersect_nondet_guard - the guard intersection of uncertain guards (nondetGuard)
//
// Per basis B, the sets are enclosed by the interval enclosure of their images B'R, united, and
// mapped back; that zonotope is cut by the guard (its rows kept on the factors, ConZonotope::cut),
// and the cut is enclosed by its interval in the same basis (priv_box_cut: Fourier-Motzkin passes,
// the dual certificates of linear programs, or both). Several bases give a bundle. A basis that is
// orthogonal only up to rounding widens the parallelotope and the member by the interval enclosure
// of (I - B B') x (priv_defect).
//
// Syntax:
//           std::optional<Set> S = priv_guard_intersect_nondet_guard(R, guard, B, box, fm_passes);
//           std::optional<Set> S = priv_guard_intersect_nondet_guard(R, guard, B, box, fm_passes,
//             dense);
//
// Inputs:
//           R - the sets that meet the guard
//           guard - the guard (any polytope)
//           B - the bases (n, n)
//           box - how a cut is boxed (alg::CutBox), fm_passes - the passes of fm and both
//           dense - a generator per axis in every interval, as for an interval converted to a
//             zonotope
//
// Outputs:
//           S - the enclosure (a zonotope, or a bundle for several bases); none if empty
//
// See also: priv_guard_intersect, priv_calc_basis

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   12-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect_nondetGuard.m
// CORALean: HybridDynamics/Operations/GuardIntersectNondetHFloat.lean
// CORALean: HybridDynamics/Operations/OrthDefectFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/cut_box.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "hybrid_dynamics/location/private/priv.h"

#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::optional<Set> priv_guard_intersect_nondet_guard(const std::vector<Set> &R,
                                                     const Polytope &guard,
                                                     const std::vector<Tensor> &B, alg::CutBox box,
                                                     int fm_passes, bool dense) {
    std::vector<Zonotope> parts;
    for (const Tensor &basis : B) {
        // the union of the intervals of the sets in the basis, back in the state space
        const Tensor Bt = basis.matrix_transpose();
        std::optional<Interval> I;
        for (const Set &S : R) {
            const Interval hull = S->linear_map(Bt)->interval();
            if (!hull.is_empty()) {
                I = I ? I->unite(hull) : hull;
            }
        }
        if (!I) {
            return std::nullopt;
        }
        const std::optional<Zonotope> defect = priv_defect(basis, R, dense);
        Zonotope Z = priv_box_zonotope(*I, dense).linear_map(basis);
        if (defect) {
            Z = Z.plus(*defect);
        }
        // its cut by the guard, boxed in the same basis
        const ConZonotope cz(Z);
        const Interval cut = priv_box_cut(cz.cut(guard).linear_map(Bt), box, fm_passes);
        if (cut.is_empty()) {
            return std::nullopt; // CORA drops an empty part, and so the set
        }
        Zonotope member = priv_box_zonotope(cut, dense).linear_map(basis);
        if (defect) {
            member = member.plus(*defect);
        }
        parts.push_back(std::move(member));
    }
    return priv_bundle(std::move(parts));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
