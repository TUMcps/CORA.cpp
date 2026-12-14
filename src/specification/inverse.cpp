// inverse - the specifications that hold exactly where the given ones do not
//
// The specifications are untimed and all safe sets or all unsafe sets (Error::not_supported for a
// timed or mixed list, another type or no specification). Safe sets hold on their intersection,
// whose specification is one unsafe set. One unsafe set gives its set as a safe set. Several unsafe
// sets give the unsafe sets that cover the complement of their union: the intersections of one
// complement halfspace of each set, without the empty ones. The sets are converted to polytopes:
// Error::noops for a class without a conversion, Error::not_supported for a batch,
// Error::no_exact_alg for a capsule that is no polytope, Error::dimension_mismatch for sets of
// different dimensions; the message names the specification by its position.
//
// Syntax:
//           specs2 = inverse(specs);
//
// Inputs:
//           specs - untimed safe sets, or untimed unsafe sets (not both)
//
// Outputs:
//           specs2 - one unsafe set for safe sets; a safe set for one unsafe set; unsafe sets for
//             several
//
// See also: add

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
//                13-December-2026 (checks its sets up front, #497)
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/inverse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "specification/private/priv_polytope_of.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Polytopes ---------------------------------------------------------------------------------------

/// The complements of the halfspaces of the set, whose union is the complement of the set.
std::vector<Polytope> aux_unsafe_sets(const Set &S) {
    const Polytope::Constraints C = priv_polytope_of(S).constraints();
    const int64_t n = C.A.shape()[1];
    const std::vector<double> A = C.A.data(), b = C.b.data();
    std::vector<Polytope> out;
    for (std::size_t i = 0; i < b.size(); ++i) {
        const std::vector<double> row(A.begin() + i * n, A.begin() + (i + 1) * n);
        out.push_back(
            Polytope(Tensor::like(C.A, row, {1, n}), Tensor::like(C.b, {b[i]}, {1})).complement());
    }
    return out;
}

/// The unsafe sets that cover the complement of the union of the sets:
/// the intersections of one complement halfspace of each, without the empty ones.
std::vector<Polytope> aux_safe_to_unsafe(const std::vector<Set> &sets) {
    std::vector<Polytope> F = aux_unsafe_sets(sets[0]);
    for (std::size_t i = 1; i < sets.size(); ++i) {
        std::vector<Polytope> next;
        for (const Polytope &Fj : F) {
            for (const Polytope &Fk : aux_unsafe_sets(sets[i])) {
                Polytope P = Fj.intersect(Fk);
                if (!P.representsa("emptySet")) {
                    next.push_back(std::move(P));
                }
            }
        }
        F = std::move(next);
    }
    return F;
}


/// The intersection of the safe sets, as one polytope.
Polytope aux_intersection(const std::vector<Set> &safe) {
    Polytope P = priv_polytope_of(safe[0]);
    for (std::size_t i = 1; i < safe.size(); ++i) {
        P = P.intersect(priv_polytope_of(safe[i]));
    }
    return P;
}

/// The unsafe-set specifications of the complement of the union of the unsafe sets.
std::vector<Specification> aux_unsafe_specifications(const std::vector<Set> &unsafe) {
    std::vector<Specification> out;
    for (const Polytope &P : aux_safe_to_unsafe(unsafe)) {
        out.push_back(Specification::unsafe_set(P));
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the set of specification k is no single set that converts to a polytope exactly.
void aux_check_set(const Set &S, std::size_t k) {
    const std::string which = "specification " + std::to_string(k) + ": ";
    const ClassId id = S.class_id();
    // the classes with a conversion to a polytope
    if (!(id == ClassId::polytope || id == ClassId::interval || id == ClassId::zonotope ||
          id == ClassId::con_zonotope || id == ClassId::zono_bundle || id == ClassId::capsule ||
          id == ClassId::empty_set || id == ClassId::fullspace)) {
        CORA_FAIL(Error::noops, which + "no conversion of a " + S.class_name() + " to a polytope");
    }
    // a single set, not a batch (nor an interval matrix)
    const auto rank = [&]() -> int64_t {
        switch (id) {
        case ClassId::polytope: {
            const Polytope &P = S.as<Polytope>();
            return (P.is_h_rep() ? P.A().ndim() : P.V().ndim()) - 1;
        }
        case ClassId::interval:
            return S.as<Interval>().inf().ndim();
        case ClassId::zonotope:
            return S.as<Zonotope>().center().ndim();
        case ClassId::con_zonotope:
            return S.as<ConZonotope>().c().ndim();
        case ClassId::capsule:
            return S.as<Capsule>().c().ndim();
        default:
            return 1;
        }
    };
    // the number of axes of its center: 1 for a single set
    if (!(rank() == 1)) {
        CORA_FAIL(Error::not_supported,
                  which + "the set must be a single " + S.class_name() + ", not a batch");
    }
    // a capsule is a polytope only if it is a point, an interval or a segment
    if (id == ClassId::capsule) {
        const Capsule &C = S.as<Capsule>();
        if (!(C.is_empty() || C.dim() == 1 || C.r().data()[0] == 0)) {
            CORA_FAIL(Error::no_exact_alg, which + "a capsule is no polytope");
        }
    }
}

/// Raises if a specification is timed or neither safe nor unsafe, the sets are mixed, or none is
/// given, or a set is no single set that converts to a polytope, or the sets differ in dimension.
void aux_check_inputs(const std::vector<Specification> &specs) {
    // untimed safe sets or untimed unsafe sets, not both
    bool safe = false, unsafe = false;
    for (const Specification &spec : specs) {
        if (!(!spec.time())) {
            CORA_FAIL(Error::not_supported,
                      std::string("the inverse of a timed specification is not supported"));
        }
        if (!(spec.type() == SpecType::safe_set || spec.type() == SpecType::unsafe_set)) {
            CORA_FAIL(Error::not_supported,
                      std::string("only safe sets and unsafe sets are supported"));
        }
        (spec.type() == SpecType::safe_set ? safe : unsafe) = true;
    }
    if (!(!safe || !unsafe)) {
        CORA_FAIL(Error::not_supported,
                  std::string("mixed safe sets and unsafe sets are not supported"));
    }
    if (!(safe || unsafe)) {
        CORA_FAIL(Error::not_supported, std::string("give at least one specification"));
    }
    for (std::size_t k = 0; k < specs.size(); ++k) {
        aux_check_set(specs[k].set(), k);
        if (!(specs[k].set()->dim() == specs[0].set()->dim())) {
            CORA_FAIL(Error::dimension_mismatch,
                      "the sets differ in dimension, " + std::to_string(specs[0].set()->dim()) +
                          " and " + std::to_string(specs[k].set()->dim()));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Specification> inverse(const std::vector<Specification> &specs) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(specs);
    }

    // 1. the safe sets and the unsafe sets
    std::vector<Set> safe, unsafe;
    // 2. sort the specifications into them
    for (const Specification &spec : specs) {
        (spec.type() == SpecType::safe_set ? safe : unsafe).push_back(spec.set());
    }
    // 3. safe sets: they hold on their intersection, one unsafe set
    if (!safe.empty()) {
        return {Specification::unsafe_set(aux_intersection(safe))};
    }
    // 4. one unsafe set: its complement is safe
    if (unsafe.size() == 1) {
        return {Specification::safe_set(unsafe[0])};
    }
    // 5. unsafe sets: the unsafe sets that cover the complement of their union
    return aux_unsafe_specifications(unsafe);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
