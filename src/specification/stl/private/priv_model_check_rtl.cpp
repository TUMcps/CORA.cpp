// priv_model_check_rtl - the verdict of a formula on a reachable set by reachset temporal logic
//
// The formula becomes a conjunction of disjunctions of X[a] A(phi) (stl2rtl with the step of R,
// Roehm et al. [1], Sec. 4). A disjunct holds if the set it reads (the set at the time point a for
// a whole a, else the set over step floor(a)) misses every unsafe set of phi: phi in disjunctive
// normal form is a union of polytopes (convert2set), and its complement the union of the
// intersections of one reversed row of each (closed, so touching counts as unsafe), pairs that do
// not meet dropped. The formula holds if every conjunct has a disjunct that holds [1, Thm. 1].
// Raises Error::not_supported for a nonlinear comparison and Error::wrong_value for a formula that
// reads past the end of R; a set with NaN that the formula reads is Error::reach_set_explosion.
//
// Syntax:
//           bool res = priv_model_check_rtl(phi, R);
//
// Inputs:
//           phi - a formula over linear comparisons
//           R - a reachable set of one branch with a uniform step
//
// Outputs:
//           res - whether the reachable set is shown to satisfy phi
//
// See also: model_check_reach_set, stl2rtl
//
// References:
//    [1] H. Roehm et al. "STL Model Checking of Continuous and Hybrid Systems", ATVA 2016.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA.cpp only: CORA's reachSet/private/priv_modelCheckingRTL

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "specification/stl/private/priv_model_check_rtl.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/kleene.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;
using cora::dynamics::ReachSet;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The unsafe sets ---------------------------------------------------------------------------------

/// The polytope of a conjunction of linear comparisons.
Polytope aux_safe_set(const Stl &clause) {
    if (!clause.is_linear_predicate()) {
        CORA_FAIL(Error::not_supported, "model checking by rtl needs linear comparisons, got " +
                                            clause.to_string() + "; use method signals");
    }
    return clause.convert2set().as<Polytope>();
}

/// The halfspaces a x >= b of the rows a x <= b of a polytope, in n dimensions (the variables
/// of the formula are the first ones of the state).
std::vector<Polytope> aux_reversed(const Polytope &P, int64_t n) {
    const Polytope::Constraints H = P.constraints();
    std::vector<Polytope> out;
    for (int64_t i = 0; i < (H.b.defined() ? H.b.shape()[0] : 0); ++i) {
        const Tensor pad = H.A.full_like({1, std::max<int64_t>(n - P.dim(), 0)}, 0.0);
        const Tensor a = Tensor::concat({H.A.slice(0, i, i + 1), pad}, 1);
        out.emplace_back(-a, -H.b.slice(0, i, i + 1));
    }
    return out;
}

/// The unsafe sets in n dimensions of a union of safe polytopes: one reversed row of each,
/// intersected; none if a safe set is everything, nullopt if the union is empty (all unsafe).
std::optional<std::vector<Polytope>> aux_unsafe(const Stl &phi, int64_t n) {
    std::vector<Polytope> safe;
    for (const Stl &c : phi.disjunctive_normal_form().get_clauses("dnf")) {
        if (c.kind() == StlKind::true_) {
            return std::vector<Polytope>{};
        }
        if (c.kind() != StlKind::false_) {
            safe.push_back(aux_safe_set(c));
        }
    }
    if (safe.empty()) {
        return std::nullopt;
    }
    std::vector<Polytope> list = aux_reversed(safe[0], n);
    for (std::size_t i = 1; i < safe.size(); ++i) {
        std::vector<Polytope> next;
        for (const Polytope &r : aux_reversed(safe[i], n)) {
            for (const Polytope &l : list) {
                if (l.is_intersecting(r, "exact", numerics::kStlUnsafeMeet)) {
                    next.push_back(l.intersect(r));
                }
            }
        }
        list = next;
    }
    return list;
}


// The verdicts ------------------------------------------------------------------------------------

/// The set a disjunct X[a] A(phi) reads: at time point a, or over step floor(a).
template <class S>
const S &aux_set(const ReachSet<S> &R, double a) {
    const bool point = a == std::floor(a);
    const auto k = static_cast<std::size_t>(std::floor(a));
    const std::vector<S> &sets = point ? R.time_point : R.time_interval;
    if (!(k < sets.size())) {
        CORA_FAIL(Error::wrong_value, "the formula reads step " + std::to_string(k) +
                                          " of a reachable set of " +
                                          std::to_string(R.time_interval.size()) + " steps");
    }
    return sets[k];
}

/// Whether the set misses every unsafe set of the predicate phi; a union of safe sets that is
/// empty holds nowhere.
bool aux_misses(const ContSet &X, const Stl &phi) {
    sets::priv_check_finite(X);
    const std::optional<std::vector<Polytope>> unsafe = aux_unsafe(phi, X.dim());
    return unsafe && std::ranges::none_of(*unsafe, [&](const Polytope &U) {
               return sets::is_intersecting(U, X, numerics::kStlUnsafeMeet);
           });
}

/// Whether a disjunct X[a] A(phi) holds: its set misses every unsafe set of phi.
template <class S>
bool aux_disjunct(const Rtl &d, const ReachSet<S> &R) {
    return aux_misses(aux_set(R, d.time()), d.lhs().formula());
}

/// Raises for a reachable set without a uniform step.
template <class S>
void aux_check_uniform(const ReachSet<S> &R) {
    if (!(R.time_step > 0 && R.time.empty() && R.time_interval_times.empty())) {
        CORA_FAIL(Error::not_supported,
                  std::string("model checking by rtl needs a reachable set with a uniform step; "
                              "use method signals"));
    }
}

/// Whether the predicate holds at each step time, and over each step whose ends hold it, in the
/// tables of the predicates.
template <class S>
void aux_decide(const Stl &pred, const ReachSet<S> &R, int64_t steps, std::vector<Kleene> &over,
                std::vector<Kleene> &at) {
    for (int64_t k = 0; k <= steps; ++k) {
        const bool point = aux_misses(aux_set(R, static_cast<double>(k)), pred);
        if (k > 0) {
            const bool whole = point && at.back() == Kleene::true_ &&
                               aux_misses(aux_set(R, static_cast<double>(k) - 0.5), pred);
            over.push_back(whole ? Kleene::true_ : Kleene::false_);
        }
        at.push_back(point ? Kleene::true_ : Kleene::false_);
    }
}

/// The formula in sampled time with each predicate of its negation normal form decided.
template <class S>
bool aux_sampled_time(const Stl &phi, const ReachSet<S> &R) {
    const auto [marked, preds] = phi.negation_normal_form().assign_identifiers();
    const double dt = R.time_step;
    const auto steps =
        static_cast<int64_t>(std::ceil(marked.maximum_time() / dt - numerics::kStepMultiple));
    PredicateTable time_int(preds.size()), time_point(preds.size());
    for (std::size_t i = 0; i < preds.size(); ++i) {
        aux_decide(preds[i], R, steps, time_int[i], time_point[i]);
    }
    return marked.sampled_time(dt, StlNnf::given, time_int, time_point).kind() == StlKind::true_;
}

} // namespace


// ===========================================  MAIN  =========================================== //

template <class S>
bool priv_model_check_sampled_time(const Stl &phi, const ReachSet<S> &R) {
    // 1. a uniform step
    aux_check_uniform(R);
    // 2. the formula in sampled time with the predicates decided ([1, Lemma 4 and Table 1])
    return aux_sampled_time(phi, R);
}

template <class S>
bool priv_model_check_rtl(const Stl &phi, const ReachSet<S> &R) {
    // 1. a uniform step, the times of the formula of reachset temporal logic (Sec. 4 of [1])
    aux_check_uniform(R);
    const std::vector<std::vector<Rtl>> clauses = phi.stl2rtl(R.time_step).second;
    // 2. every conjunct has a disjunct that holds ([1, Thm. 1])
    return std::ranges::all_of(clauses, [&](const std::vector<Rtl> &clause) {
        return std::ranges::any_of(clause, [&](const Rtl &d) { return aux_disjunct(d, R); });
    });
}

template bool priv_model_check_rtl(const Stl &, const ReachSet<Zonotope> &);
template bool priv_model_check_rtl(const Stl &, const ReachSet<PolyZonotope> &);
template bool priv_model_check_rtl(const Stl &, const ReachSet<Set> &);
template bool priv_model_check_sampled_time(const Stl &, const ReachSet<Zonotope> &);
template bool priv_model_check_sampled_time(const Stl &, const ReachSet<PolyZonotope> &);
template bool priv_model_check_sampled_time(const Stl &, const ReachSet<Set> &);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
