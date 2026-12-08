// inverse - the specifications that hold exactly where the given ones do not
//
// The specifications are untimed and all safe sets or all unsafe sets (Error::not_supported for a
// timed or mixed list, another type or no specification). Safe sets hold on their intersection,
// whose specification is one unsafe set. One unsafe set gives its set as a safe set. Several unsafe
// sets give the unsafe sets that cover the complement of their union: the intersections of one
// complement halfspace of each set, without the empty ones. The sets are converted to polytopes
// (Error::noops for a class without a conversion).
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
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/inverse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/specification.h"
#include "specification/private/priv_polytope_of.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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

/// Raises if a specification is timed or neither safe nor unsafe, the sets are mixed, or none is
/// given.
void aux_check_inputs(const std::vector<Specification> &specs) {
    bool safe = false, unsafe = false;
    for (const Specification &spec : specs) {
        if (!(!spec.time())) {
            CORA_FAIL(
                Error::not_supported,
                std::string("inverse: the inverse of a timed specification is not supported"));
        }
        if (!(spec.type() == SpecType::safe_set || spec.type() == SpecType::unsafe_set)) {
            CORA_FAIL(Error::not_supported,
                      std::string("inverse: only safe sets and unsafe sets are supported"));
        }
        (spec.type() == SpecType::safe_set ? safe : unsafe) = true;
    }
    if (!(!safe || !unsafe)) {
        CORA_FAIL(Error::not_supported,
                  std::string("inverse: mixed safe sets and unsafe sets are not supported"));
    }
    if (!(safe || unsafe)) {
        CORA_FAIL(Error::not_supported, std::string("inverse: give at least one specification"));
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
    // 3. the polytope operations check their operands
    checks.hand_over();
    // 4. safe sets: they hold on their intersection, one unsafe set
    if (!safe.empty()) {
        return {Specification::unsafe_set(aux_intersection(safe))};
    }
    // 5. one unsafe set: its complement is safe
    if (unsafe.size() == 1) {
        return {Specification::safe_set(unsafe[0])};
    }
    // 6. unsafe sets: the unsafe sets that cover the complement of their union
    return aux_unsafe_specifications(unsafe);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
