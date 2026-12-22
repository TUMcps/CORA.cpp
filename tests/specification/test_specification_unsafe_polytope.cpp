// test_specification_unsafe_polytope - an unsafe set of several halfspaces, as CORA's unsafeSet
//
// polytope
//
// The expected answers are those of MATLAB CORA's check(specification(polytope(A, b),
// 'unsafe_set'), zonotope(c, G)): safe iff the zonotope and the polytope have no common point.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: specification/@specification/specification.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One row of a polytope: a1 x1 + a2 x2 <= b.
struct Row {
    double a1, a2, b;
};

Row hs(double a1, double a2, double b) { return {a1, a2, b}; }

/// The polytope {x | a_i'x <= b_i}.
Polytope polytope(const std::vector<Row> &rows) {
    std::vector<double> A, b;
    for (const Row &r : rows) {
        A.insert(A.end(), {r.a1, r.a2});
        b.push_back(r.b);
    }
    const int64_t m = static_cast<int64_t>(rows.size());
    return Polytope(Tensor::from_data(A, {m, 2}), Tensor::from_data(b, {m}));
}

/// The box [l1, u1] x [l2, u2] as four rows.
std::vector<Row> box(double l1, double l2, double u1, double u2) {
    return {hs(1, 0, u1), hs(0, 1, u2), hs(-1, 0, -l1), hs(0, -1, -l2)};
}

bool safe(const Zonotope &Z, const std::vector<Row> &P) {
    return Specification::unsafe_set(polytope(P)).check(Z);
}

void unsafe_polytope(const std::string &b) {
    const Zonotope Z1(Tensor({2.0, 1.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}})); // [1, 3] x [0, 2]
    check(safe(Z1, box(0, 0, 0.5, 2)), b + ": disjoint box");
    check(!safe(Z1, box(2.5, 0.5, 5, 1)), b + ": overlapping box");
    check(!safe(Z1, box(3, 0, 5, 2)), b + ": touching counts");
    check(safe(Z1, box(3.1, 0, 5, 2)), b + ": just apart");
    check(!safe(Z1, box(-5, -5, 5, 5)), b + ": containing box");

    // the segment from (0, 0) to (2, 2): each halfspace alone meets it, together they may not
    const Zonotope Z2(Tensor({1.0, 1.0}), Tensor({{1.0, 1.0}}));
    check(safe(Z2, {hs(-1, 0, -1.5), hs(0, 1, 0.5)}), b + ": apart, no separating halfspace");
    check(!safe(Z2, {hs(-1, 0, -0.5), hs(0, 1, 1.5)}), b + ": overlapping segment");

    // three generators
    const Zonotope Z3(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}, {0.2, -0.3}}));
    check(safe(Z3, {hs(-1, -1, -3.5), hs(1, 0, 5)}), b + ": separated by one halfspace");
    check(safe(Z3, {hs(-1, -1, -3.0), hs(1, 0, 5)}), b + ": separated by one halfspace, close");
    check(safe(Z3, {hs(-1, -1, -2), hs(1, -1, 0), hs(0, 1, 0.5)}), b + ": three halfspaces");

    // parallel rows are not one halfspace: x1 <= 2 and x1 <= 5 with normals of other lengths
    const Zonotope Z4(Tensor({1.25, 0.0}), Tensor({{0.25, 0.0}, {0.0, 0.1}}));
    check(!safe(Z4, {hs(10, 0, 20), hs(1, 0, 5)}) && !safe(Z4, {hs(1, 0, 5), hs(10, 0, 20)}),
          b + ": inside two parallel rows");
    check(safe(Z4, {hs(10, 0, 5), hs(1, 0, 5)}) && safe(Z4, {hs(1, 0, 5), hs(10, 0, 5)}),
          b + ": beyond one of two parallel rows");
    // x1 <= 0 with a row at an angle of 2e-7
    const Zonotope Z5(Tensor({-0.5, -1e7}), Tensor({{0.1, 0.0}}));
    check(!safe(Z5, {hs(1, 0, 0), hs(1, 2e-7, -1)}), b + ": inside two nearly parallel rows");

    // the type, the halfspaces, and the errors
    const Specification spec = Specification::unsafe_set(polytope(box(0, 0, 1, 1)));
    check(spec.type() == SpecType::unsafe_set && spec.set().as<Polytope>().A().shape()[0] == 4,
          b + ": stored");
    check(test::raises([&] { spec.check(Zonotope(Tensor({1.0}), Tensor({{1.0}}))); },
                       Error::dimension_mismatch),
          b + ": a set of another dimension");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { unsafe_polytope(b); });
    return test::finish("specification unsafe_polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
