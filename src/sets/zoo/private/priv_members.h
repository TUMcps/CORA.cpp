// priv_members - the operations of a zoo, member by member
//
// A zoo with the results of an operation on its members, and the operation on the members that two
// zoos have in common (by the names of their methods).
//
// Syntax:
//           Zoo Z = priv_each(A, f);
//           Zoo Z = priv_common(A, B, f);
//
// Inputs:
//           A - the zoo whose methods come first
//           B - the zoo whose methods are looked up
//           f - the operation, a generic function of one object or of two of one class
//
// Outputs:
//           Z - the zoo of the results; without members if A and B have no method in common
//
// See also: cora/sets/zoo/zoo.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/private/priv_combineZooObjects.m
// CORA: contSet/@zoo/private/priv_zooComputation.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zoo/zoo.h"

#include <utility>
#include <variant>
#include <vector>

namespace cora::sets {

/// The way to the constructor of a zoo from its members.
struct ZooMaker {
    /// The zoo of the members, sorted by their methods.
    static Zoo make(std::vector<Zoo::Member> members, double eps) {
        return {std::move(members), eps};
    }
};

/// The zoo of f(object) of every member.
template <class F>
Zoo priv_each(const Zoo &A, const F &f) {
    std::vector<Zoo::Member> out;
    for (const Zoo::Member &a : A.members()) {
        out.push_back(
            {a.method,
             std::visit([&](const auto &x) -> decltype(a.object) { return f(x); }, a.object)});
    }
    return ZooMaker::make(std::move(out), A.eps());
}

/// The zoo of f(object of A, object of B) of every method that both have.
template <class F>
Zoo priv_common(const Zoo &A, const Zoo &B, const F &f) {
    std::vector<Zoo::Member> out;
    for (const Zoo::Member &a : A.members()) {
        for (const Zoo::Member &b : B.members()) {
            if (a.method != b.method) {
                continue;
            }
            // one method holds one class: an interval meets an interval, a model a model
            if (const auto *I = std::get_if<Interval>(&a.object)) {
                out.push_back({a.method, f(*I, std::get<Interval>(b.object))});
            } else {
                out.push_back({a.method, f(std::get<Taylm>(a.object), std::get<Taylm>(b.object))});
            }
        }
    }
    return ZooMaker::make(std::move(out), A.eps());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
