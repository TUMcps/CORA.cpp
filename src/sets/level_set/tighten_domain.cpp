// tighten_domain - an interval cut to the points that can solve f = 0
//
// The forward-backward contractor. The value 0 of each constraint is pushed back through every
// operation, each cut on the box the ones before left. For the operations + - * /, negation,
// integer powers, sqrt, exp, log, sin, cos, tan and atan and a finite box this is the CORALean
// LevelSet.tightenDomainFloat, step by step at nearest: the ranges are read over the box, a
// quotient narrows its numerator only, roots are bisected, tan is inverted on (-pi/2, pi/2) only,
// exp and log only below 2^19, a negative power and a tree not certified defined on the box cut
// nothing, and a step that overflows to NaN cuts nothing. A constraint with an inverse or
// hyperbolic function is cut by CORALean's SyntaxTree.contractFloat where that is certified on the
// box (private/priv_tighten_tree.h); any other one, and an infinite box, by a pass in doubles
// without a theorem (private/priv_tighten_other.cpp). Raises Error::wrong_value for an unknown
// type, Error::not_supported for a type other than "forwardBackward", Error::noops if a constraint
// is not '==' and Error::dimension_mismatch if the interval is not a single nonempty interval of
// dimension n.
//
// Syntax:
//           J = L.tighten_domain(I);
//           J = L.tighten_domain(I, type);
//
// Inputs:
//           L - a level set of dimension n whose constraints are all '=='
//           I - a single nonempty interval of dimension n
//           type - the contractor (optional):
//             "forwardBackward" (default)   the forward-backward contractor
//             "split"                       Error::not_supported
//             "taylor"                      Error::not_supported
//             "linear"                      Error::not_supported
//
// Outputs:
//           J - an interval in I that holds every solution in I of all f_i = 0; none if there is
//             none
//
// See also: contains, is_intersecting
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Reachability analysis for hybrid systems with nonlinear guard
//        sets", HSCC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6,
//                Claude Opus 5.6
// Written:       11-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Zhuoling Li
// CORA: contSet/@levelSet/tightenDomain.m
// CORALean: HybridDynamics/Operations/LevelSetTightenDomain.lean
// CORALean: Specification/SyntaxTree/Operations/ContractFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"
#include "sets/level_set/private/priv_tighten_float.h"
#include "sets/level_set/private/priv_tighten_other.h"
#include "sets/level_set/private/priv_tighten_tree.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps ---------------------------------------------------------------------------------------

/// The bounds of I as one interval per state.
std::vector<Iv> aux_host_box(const Interval &I) {
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    std::vector<Iv> box;
    box.reserve(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) {
        box.push_back({lo[i], hi[i]});
    }
    return box;
}

/// Whether every bound of the box is finite.
bool aux_finite(const std::vector<Iv> &box) {
    return std::all_of(box.begin(), box.end(),
                       [](const Iv &b) { return std::isfinite(b.lo) && std::isfinite(b.hi); });
}

/// Whether a bound of the box is NaN.
bool aux_has_nan(const std::vector<Iv> &box) {
    return std::any_of(box.begin(), box.end(),
                       [](const Iv &b) { return std::isnan(b.lo) || std::isnan(b.hi); });
}

/// One constraint on a finite box: CORALean's step where f has a tree, else its contraction of the
/// syntax tree where that is certified and gives no NaN; else, and on an unbounded box, the pass in
/// doubles. A step of a tree that overflows to a NaN cuts nothing.
std::optional<std::vector<Iv>> aux_step(const Expr &f, const std::vector<Iv> &box) {
    if (!aux_finite(box)) {
        return priv_tighten_other(f, box);
    }
    if (const std::optional<DynExpr> tree = priv_dyn_expr(f)) {
        const std::optional<std::vector<Iv>> cut = priv_tighten_float(*tree, box);
        return cut && aux_has_nan(*cut) ? box : cut;
    }
    const std::optional<TreeCut> contracted = priv_tighten_tree(f, box);
    if (!contracted || (*contracted && aux_has_nan(**contracted))) {
        return priv_tighten_other(f, box);
    }
    return *contracted;
}

/// The interval after each constraint cut the interval the previous ones left, or nothing if one
/// shows that no point satisfies it (an empty coordinate).
std::optional<std::vector<Iv>> aux_contract(const std::vector<Expr> &constraints,
                                            std::vector<Iv> box) {
    for (const Expr &f : constraints) {
        std::optional<std::vector<Iv>> cut = aux_step(f, box);
        if (!cut ||
            std::any_of(cut->begin(), cut->end(), [](const Iv &b) { return b.lo > b.hi; })) {
            return std::nullopt;
        }
        box = std::move(*cut);
    }
    return box;
}


/// The host intervals as an Interval, on the backend of `like`.
Interval aux_interval_of(const std::vector<Iv> &box, const Tensor &like) {
    std::vector<double> lo, hi;
    for (const Iv &b : box) {
        lo.push_back(b.lo);
        hi.push_back(b.hi);
    }
    const int64_t n = static_cast<int64_t>(box.size());
    return Interval(Tensor::like(like, lo, {n}), Tensor::like(like, hi, {n}));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::tighten_domain are wrong.
void aux_check_inputs(const LevelSet &self, const std::string &type, const std::vector<CompOp> &ops,
                      const Interval &I) {
    if (!(type == "forwardBackward" || type == "split" || type == "taylor" || type == "linear")) {
        CORA_FAIL(Error::wrong_value, "the type must be forwardBackward, split, taylor or "
                                      "linear, got '" +
                                          type + "'");
    }
    if (!(type == "forwardBackward")) {
        CORA_FAIL(Error::not_supported,
                  "the contractor '" + type + "' is not ported, only forwardBackward");
    }
    if (!(std::all_of(ops.begin(), ops.end(), [](CompOp op) { return op == CompOp::eq; }))) {
        CORA_FAIL(Error::noops, std::string("all constraints must be equalities"));
    }
    if (!(!I.is_empty() && I.elem_rank() == 1 &&
          I.inf().shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::dimension_mismatch, "the interval must be a single nonempty interval of " +
                                                 std::to_string(self.dim()) + " states");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The checks and the contraction ------------------------------------------------------------------

std::optional<Interval> LevelSet::tighten_domain(const Interval &I, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, type, ops_, I);
    }

    // 1. the interval as host intervals
    const std::vector<Iv> box = aux_host_box(I);
    // 2. each constraint cuts the interval the previous ones left
    const std::optional<std::vector<Iv>> cut = aux_contract(eq_, box);
    // 3. no point satisfies a constraint
    if (!cut) {
        return std::nullopt;
    }
    // 4. the tighter interval
    return aux_interval_of(*cut, I.inf());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
