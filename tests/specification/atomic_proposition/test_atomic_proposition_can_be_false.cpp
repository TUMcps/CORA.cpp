// test_atomic_proposition_can_be_false - whether a set can violate a proposition

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/atomicProposition.m:canBeFalse

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/atomic_proposition.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using sets::Ellipsoid;
using sets::Polytope;
using sets::Zonotope;

/// A matrix (r, c) of the rows.
Tensor mat(const std::vector<double> &d, int64_t r, int64_t c) {
    return Tensor::from_data(d, {r, c});
}

/// A vector of the entries.
Tensor vec(const std::vector<double> &d) {
    return Tensor::from_data(d, {static_cast<int64_t>(d.size())});
}

/// CORA's cases: the set leaves the proposition's set, or the location is not one of it.
void run(const std::string &b) {
    // CORA's propositions and sets, the generators (CORA's columns) as rows
    const AtomicProposition ap1(Polytope(mat({0, 1, 0}, 1, 3), vec({3})));
    const AtomicProposition ap2(Polytope(mat({-1, 0, 0}, 1, 3), vec({-2})));
    const AtomicProposition ap3(Polytope(mat({-1, 0, -1}, 1, 3), vec({-9})));
    const AtomicProposition ap4(Ellipsoid(vec({1, 2}), mat({13, 7, 7, 5}, 2, 2)),
                                std::vector<int64_t>{0, 2});
    const auto zono = [](const std::vector<double> &c, const std::vector<double> &g) {
        return Zonotope(vec(c), mat(g, 3, 3));
    };
    const Zonotope set1 = zono({1, 1, 1}, {1, 1, 0, 1, -1, 1, 1, 0, 1}),
                   set2 = zono({-7, 1, 4}, {1, 1, 0, 1, -1, 1, 1, 0, 1}),
                   set3 = zono({1, 1, 2}, {0.5, 0.2, 0, 1, -1, 1, 0.2, 0, 0.2});
    check(!ap1.can_be_false(set1), b + ": polytope 1");
    check(ap2.can_be_false(set1), b + ": polytope 2");
    check(ap3.can_be_false(set1), b + ": polytope 3");
    check(ap4.can_be_false(set1) && ap4.can_be_false(set2) && !ap4.can_be_false(set3),
          b + ": ellipsoid");
    const AtomicProposition ap5(Polytope(mat({0, 1, 0}, 1, 3), vec({3})), std::nullopt, {2});
    check(!ap5.can_be_false(set1, 2), b + ": in the location");
    check(ap5.can_be_false(set1, 1), b + ": outside the location");
    // a set with NaN has no answer in the location, and is not looked at outside it
    const Zonotope broken(vec({std::nan(""), 0, 0}), mat({1, 0, 0}, 1, 3));
    check(test::raises([&] { (void)ap5.can_be_false(broken, 2); }, Error::reach_set_explosion),
          b + ": a set with NaN");
    check(ap5.can_be_false(broken, 1), b + ": a set with NaN outside the location");
    // an invalid input is refused
    check(test::raises([&ap4] { ap4.can_be_false(Zonotope(vec({1}), mat({1}, 1, 1))); },
                       Error::wrong_value),
          b + ": a set without the dimensions");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(!ap1.can_be_false(set1), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_atomic_proposition_can_be_false");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
