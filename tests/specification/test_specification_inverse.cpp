// test_specification_inverse - the inverse of safe and unsafe sets

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/inverse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box [lo1, hi1] x [lo2, hi2] as a polytope.
Polytope box(double lo1, double hi1, double lo2, double hi2) {
    return {Tensor({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}),
            vec({hi1, -lo1, hi2, -lo2})};
}

void inverses(const std::string &b) {
    const Polytope sq = box(0, 1, 0, 1), right = box(0.5, 2, 0, 1);
    // safe sets: the unsafe set of their intersection
    const std::vector<Specification> one =
        inverse({Specification::safe_set(sq), Specification::safe_set(right)});
    check(one.size() == 1 && one[0].type() == SpecType::unsafe_set,
          b + ": safe sets: one unsafe set");
    check(one[0].set().as<Polytope>().isequal(box(0.5, 1, 0, 1)), b + ": the intersection");
    // one unsafe set: the safe set
    const std::vector<Specification> safe = inverse({Specification::unsafe_set(sq)});
    check(safe.size() == 1 && safe[0].type() == SpecType::safe_set &&
              safe[0].set().as<Polytope>().isequal(sq),
          b + ": one unsafe set: the same set, safe");
    // several unsafe sets: unsafe sets covering the complement of their union
    const std::vector<Specification> many =
        inverse({Specification::unsafe_set(sq), Specification::unsafe_set(right)});
    // a point violates when one of the unsafe sets contains it
    const auto violated = [&](double x, double y) {
        bool bad = false;
        for (const Specification &spec : many) {
            bad = bad || !spec.check_points(Tensor({{x, y}}));
        }
        return bad;
    };
    // the points the sets allow and the ones they violate
    check(!violated(0.75, 0.5), b + ": inside both sets: allowed");
    // inside either set, nothing is violated
    check(!violated(0.25, 0.5), b + ": inside one set: allowed");
    check(!violated(1.5, 0.5), b + ": inside the other: allowed");
    check(violated(3.0, 3.0), b + ": outside both: violated");
    check(violated(-1.0, 0.5), b + ": left of both: violated");
    for (const Specification &spec : many) {
        check(spec.type() == SpecType::unsafe_set, b + ": all unsafe");
    }
}

void errors(const std::string &b) {
    const Polytope sq = box(0, 1, 0, 1);
    check(test::raises([&] { inverse({Specification::safe_set(sq).with_time(0.0, 1.0)}); },
                       Error::not_supported),
          b + ": timed");
    check(test::raises([&] { inverse({Specification::invariant(sq)}); }, Error::not_supported),
          b + ": an invariant");
    check(
        test::raises([&] { inverse({Specification::safe_set(sq), Specification::unsafe_set(sq)}); },
                     Error::not_supported),
        b + ": mixed");
    check(test::raises([&] { inverse({}); }, Error::not_supported), b + ": none");
}

/// The checks that intersect and the conversions to polytopes made before #497, now up front.
void checks_up_front(const std::string &b) {
    const Polytope sq = box(0, 1, 0, 1);
    const Polytope cube(Tensor({{1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}}), vec({1.0, 0.0}));
    // sets of two dimensions, safe (intersect refused them) and unsafe
    check(
        test::raises([&] { inverse({Specification::safe_set(sq), Specification::safe_set(cube)}); },
                     Error::dimension_mismatch,
                     "Specification.inverse: the sets differ in dimension, 2 and 3"),
        b + ": safe sets of two dimensions");
    check(test::raises(
              [&] { inverse({Specification::unsafe_set(sq), Specification::unsafe_set(cube)}); },
              Error::dimension_mismatch, "Specification.inverse: the sets differ in dimension"),
          b + ": unsafe sets of two dimensions");
    // a class without a conversion to a polytope
    const Ellipsoid E(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { inverse({Specification::safe_set(sq), Specification::safe_set(E)}); },
                       Error::noops, "Specification.inverse: specification 1: no conversion"),
          b + ": an ellipsoid");
    // a batch, refused by the conversions of the zonotope and the interval
    const Zonotope Zb(Tensor({{0.0, 0.0}, {1.0, 1.0}}),
                      Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 1, 2}));
    check(test::raises([&] { inverse({Specification::safe_set(Zb)}); }, Error::not_supported,
                       "Specification.inverse: specification 0: the set must be a single"),
          b + ": a batch of zonotopes");
    const Interval Ib(Tensor({{0.0, 0.0}, {1.0, 1.0}}), Tensor({{1.0, 1.0}, {2.0, 2.0}}));
    check(test::raises([&] { inverse({Specification::unsafe_set(Ib)}); }, Error::not_supported,
                       "specification 0: the set must be a single Interval"),
          b + ": a batch of intervals");
    // a capsule with a radius is no polytope (its exact conversion refused it)
    const Capsule C(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5);
    check(test::raises([&] { inverse({Specification::safe_set(C)}); }, Error::no_exact_alg,
                       "Specification.inverse: specification 0: a capsule is no polytope"),
          b + ": a capsule");
    check(
        inverse({Specification::safe_set(Capsule(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.0))}).size() ==
            1,
        b + ": a segment is a polytope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        inverses(b);
        errors(b);
        checks_up_front(b);
    });
    return test::finish("test_specification_inverse");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
