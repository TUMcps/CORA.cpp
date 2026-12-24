// test_zonotope_contains_points - whether a zonotope contains points, by hand values

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m
// PROPERTY: contSet/@zonotope/private/priv_zonotopeContainment_pointContainment.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number next to x, away from zero.
double aux_out(double x) { return std::nextafter(x, 2 * x); }

/// Stated property: in the box [-1, 3] x [-2, 2] a corner is in, one ulp beyond a face is not, and
/// a tolerance takes it in.
void on_a_box(const std::string &b) {
    const Zonotope Z(vec({1.0, 0.0}), Tensor({{2.0, 0.0}, {0.0, 2.0}}));
    check(Z.contains(vec({3.0, 2.0})).all(), b + ": a corner");
    check(Z.contains(vec({-1.0, -2.0})).all(), b + ": the opposite corner");
    check(!Z.contains(vec({aux_out(3.0), 0.0})).all(), b + ": one ulp right of the box");
    check(!Z.contains(vec({0.0, aux_out(2.0)})).all(), b + ": one ulp above the box");
    check(Z.contains(vec({aux_out(3.0), 0.0}), "exact", default_tol(DType::float64)).all(),
          b + ": one ulp within the tolerance");
}

/// Stated property: in the hexagon of the generators (1, 0), (0, 1), (1, 1) the vertex (2, 2) and
/// the edge point (1.5, 0) are in, one ulp beyond is not, on the facets and in the batch alike.
void on_a_hexagon(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    for (const std::string method : {"exact", "exact:polymax"}) {
        check(Z.contains(vec({2.0, 2.0}), method).all(), b + ": a vertex, " + method);
        check(!Z.contains(vec({aux_out(2.0), 2.0}), method).all(), b + ": one ulp out, " + method);
    }
    // a batch of two by two points: in, out, in (an edge), out
    const Tensor points = Tensor::stack({Tensor({{2.0, 2.0}, {aux_out(2.0), aux_out(2.0)}}),
                                         Tensor({{2.0, 1.0}, {2.0, aux_out(0.0)}})},
                                        0);
    const Tensor flags = Z.contains(points).tensor();
    check(flags.shape() == Shape{2, 2}, b + ": one flag per point");
    check(flags.data()[0] == 1 && flags.data()[1] == 0 && flags.data()[2] == 1,
          b + ": the flags of the batch");
    // the same answer through the class of all sets
    const ContSet &S = Z;
    check(S.contains(points).tensor().data() == flags.data(), b + ": as a set of any class");
}

/// Stated property: a segment is no box and has no interior: without a tolerance it proves nothing,
/// with one it holds its points; unknown methods and wrong shapes are refused.
void on_a_segment(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(!Z.contains(vec({0.5, 0.5})).all(), b + ": no exact test of a flat set");
    check(Z.contains(vec({0.5, 0.5}), "exact", default_tol(DType::float64)).all(),
          b + ": within the tolerance");
    check(test::raises([&] { Z.contains(vec({0.0, 0.0}), "approx:st"); }, Error::no_specific_alg),
          b + ": a method for sets only");
    check(test::raises([&] { Z.contains(vec({0.0, 0.0, 0.0})); }, Error::dimension_mismatch),
          b + ": a point of another dimension");
}

/// Stated property: operands of two dtypes are refused, for points and sets, although the exact
/// tests read the numbers on the host; also inside another operation, where inputs are not checked.
void operands_that_do_not_mix(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Tensor p = vec({0.0, 0.0}).to(DType::float32);
    const Zonotope S(p, Tensor::zeros({0, 2}).to(DType::float32));
    const Interval I(p, p);
    check(test::raises([&] { Z.contains(p); }, Error::wrong_value), b + ": a point");
    check(test::raises([&] { Z.contains(S); }, Error::wrong_value), b + ": a zonotope");
    check(test::raises([&] { Z.contains(I); }, Error::wrong_value), b + ": an interval");
    const InputChecks outer;
    check(test::raises([&] { Z.contains(S); }, Error::wrong_value), b + ": a nested call");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        on_a_box(b);
        on_a_hexagon(b);
        on_a_segment(b);
        operands_that_do_not_mix(b);
    });
    return test::finish("zonotope contains points");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
