// priv_back_reach_parts - the outer backward set at the end time with its box and a point of it
//
// See priv_back_reach_point.h. The box comes from linear programs, whose answers are proven while
// they are checked (cora/global/linprog.h); it is widened so that it also holds the set with the
// offsets that pay for the error of the normals. Without a point the set is empty, proven by the
// normals of the target with the offsets of the rows.
//
// Syntax:
//           std::optional<BackReachParts> p = priv_back_reach_parts(sys, problem, time_step);
//
// Inputs:
//           sys - a canonical linear system
//           problem - the target set, the input set, the disturbance set and t_final
//           time_step - the step size
//
// Outputs:
//           p - the set and what proves it; empty without a proof
//
// See also: priv_reach_backward
//
// References:
//    [1] M. Wetzlinger, M. Althoff. "Backward reachability analysis of perturbed continuous-time
//        linear systems using set propagation", IEEE Transactions on Automatic Control, 2026.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
// CORALean: ContDynamics/LinearSys/Operations/BackReachPointFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_back_reach_point.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// The set M Z on the host; the origin without Z.
MappedSet aux_mapped(const Tensor &M, const std::optional<Zonotope> &Z) {
    if (!Z) {
        return {M.data(), Vec(std::size_t(M.size(1)), 0.0), {}};
    }
    return {M.data(), Z->center().data(), Z->generators().matrix_transpose().data()};
}

/// What the halfspaces are computed from; the integral is read from the exponential of [A I; 0 0].
BackReachData aux_data(const LinearSys &sys, const BackwardProblem &problem, double time_step) {
    const int64_t n = sys.dim();
    const Tensor &A = sys.A();
    const Tensor top = Tensor::concat({A, A.eye_like(n)}, 1);
    const Tensor both = Tensor::concat({top, A.zeros_like({n, 2 * n})}, 0) * time_step;
    const Tensor S = both.expm().slice(0, 0, n);
    const Polytope::Constraints target = problem.target_set->constraints();
    return {A,
            S.slice(1, 0, n),
            S.slice(1, n, 2 * n),
            time_step,
            std::llround(problem.t_final / time_step),
            target.A.data(),
            target.b.data(),
            aux_mapped(problem.input_set ? *sys.B() : A.eye_like(n), problem.input_set),
            aux_mapped(A.eye_like(n), problem.disturbance_set)};
}

/// The polytope with the normals N, row by row, and the offsets d, on the tensors of `like`.
Polytope aux_polytope(const Vec &N, const Vec &d, const Tensor &like) {
    const int64_t k = int64_t(d.size());
    return Polytope(Tensor::like(like, N, {k, int64_t(N.size()) / k}), Tensor::like(like, d, {k}));
}

/// The largest magnitude of the box.
double aux_magnitude(const Interval &I) {
    return std::max(I.inf().abs().max().item(), I.sup().abs().max().item());
}

/// The box wider by 2^-20 of its largest number.
Interval aux_widened(const Interval &I) {
    const double w = aux_magnitude(I) * 0x1p-20;
    return {I.inf() - w, I.sup() + w};
}

/// Whether the box I is bounded and not empty.
bool aux_bounded(const Interval &I) { return !I.is_empty() && std::isfinite(aux_magnitude(I)); }

/// Whether the box I lies in Y.
bool aux_inside(const Interval &I, const Interval &Y) {
    return I.is_empty() ||
           ((I.inf() - Y.inf()).min().item() >= 0 && (Y.sup() - I.sup()).min().item() >= 0);
}

/// The set over its box: a point of it, and the offsets with the error of the normals; empty if the
/// box does not hold it.
std::optional<BackReachParts> aux_boxed(BackReachData data, BackReachRows rows,
                                        const Tensor &like) {
    const Polytope P = aux_polytope(rows.normal, rows.offset, like);
    const Interval tight = P.interval();
    if (!aux_bounded(tight)) {
        return std::nullopt;
    }
    const Interval Y = aux_widened(tight);
    Vec z = P.center().data(), offset = priv_back_reach_offsets(rows, aux_magnitude(Y));
    // the box must hold the set with these offsets as well
    const Interval held = aux_polytope(rows.normal, offset, like).interval();
    if (!priv_back_reach_holds(rows, z) || !aux_inside(held, Y)) {
        return std::nullopt;
    }
    return BackReachParts{std::move(data), std::move(rows), std::move(z), Y, std::move(offset)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<BackReachParts>
priv_back_reach_parts(const LinearSys &sys, const BackwardProblem &problem, double time_step) {
    // 1. the halfspaces after the steps
    BackReachData data = aux_data(sys, problem, time_step);
    std::optional<BackReachRows> rows = priv_back_reach_rows(data);
    // 2. without a proven distance of the matrices there is no proof
    if (!rows) {
        return std::nullopt;
    }
    // 3. no point if the target with their offsets has none
    if (aux_polytope(data.C, rows->offset, sys.A()).representsa("emptySet")) {
        const Interval none = Interval::empty(sys.dim());
        return BackReachParts{std::move(data), std::move(*rows), {}, none, {}};
    }
    // 4. else the set over its box
    return aux_boxed(std::move(data), std::move(*rows), sys.A());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
