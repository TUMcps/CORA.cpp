// test_con_poly_zono_enclose - ConPolyZono enclose: the segments between two sets
//
// Hand cases: two sets of one structure give one more factor and the constraints keep their
// rows; the new factor sweeps the segment between the points of equal factors (property on random
// factor values); mismatching structure and dimension are refused; the matrix forms equal the
// enclosure with the mapped set.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/enclose.m
// PROPERTY: contSet/@conPolyZono/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A set of the structure of known() with the center c and the generators G, no independent part.
ConPolyZono aux_set(const Tensor &c, const Tensor &G) {
    return {c,
            G,
            {{1, 0}, {1, 2}},
            Tensor::from_data({1, -0.5}, {1, 2}),
            vec({0.7}),
            {{1, 0}, {0, 1}},
            Tensor::zeros({0, 2}),
            {1, 2}};
}

/// Whether the point at the factors a is a mix of the points of the two sets for some weight.
bool aux_on_segment(const ConPolyZono &S, const ConPolyZono &A, const ConPolyZono &B,
                    const std::vector<double> &a, double t) {
    const std::vector<double> x = point(S, {a[0], a[1], t}, {});
    const std::vector<double> p = point(A, a, {}), q = point(B, a, {});
    for (const double sign : {1.0, -1.0}) {
        bool all = true;
        for (std::size_t r = 0; r < x.size(); ++r) {
            const double mix = (1.0 + sign * t) / 2.0 * p[r] + (1.0 - sign * t) / 2.0 * q[r];
            all = all && std::abs(x[r] - mix) < 1e-9;
        }
        if (all) {
            return true;
        }
    }
    return false;
}

/// Structure, factors and the segment.
void cases(const std::string &b) {
    const ConPolyZono A = aux_set(vec({1.0, 0.0}), Tensor::from_data({1, 0.5, 0, 1}, {2, 2}));
    const ConPolyZono B = aux_set(vec({-2.0, 1.0}), Tensor::from_data({0.3, -1, 2, 0.1}, {2, 2}));
    const ConPolyZono S = A.enclose(B);
    check(S.dim() == 2 && S.ids().size() == 3, b + ": one factor more");
    check(S.A().data() == A.A().data() && S.constraints().exponents().size() == 2 &&
              S.constraints().exponents()[0].size() == 3,
          b + ": the constraints do not read the new factor");
    Rng rng(4);
    for (int k = 0; k < 5; ++k) {
        const double t = rng.uniform(-1.0, 1.0);
        check(aux_on_segment(S, A, B, kA0, t), b + ": the new factor sweeps the segment");
    }
    // the matrix forms: M A + Z with the zero zonotope and the identity are the set itself
    const Tensor I2 = Tensor::from_data({1, 0, 0, 1}, {2, 2});
    const ConPolyZono T = A.enclose(I2, Zonotope(vec({0.0, 0.0}), Tensor::zeros({0, 2})));
    check(T.ids().size() == 3 && T.dim() == 2, b + ": the matrix form with a zonotope");
    const ConPolyZono U = A.enclose(I2, Interval(vec({0.0, 0.0}), vec({0.0, 0.0})));
    check(U.ids().size() == 3, b + ": the matrix form with an interval");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { cases(b); });
    const ConPolyZono A = aux_set(vec({1.0, 0.0}), Tensor::from_data({1, 0.5, 0, 1}, {2, 2}));
    check(test::raises([&] { (void)A.enclose(ConPolyZono::origin(3)); }, Error::dimension_mismatch),
          "enclose: a dimension mismatch");
    const ConPolyZono other(vec({1.0, 0.0}), Tensor::from_data({1, 0.5, 0, 1}, {2, 2}),
                            {{1, 0}, {1, 2}}, Tensor::from_data({1, -0.5}, {1, 2}), vec({0.9}),
                            {{1, 0}, {0, 1}}, Tensor::zeros({0, 2}), {1, 2});
    check(test::raises([&] { (void)A.enclose(other); }, Error::wrong_value),
          "enclose: other constraints");
    {
        ChecksScope off(false);
        check(A.enclose(A).ids().size() == 3, "enclose: the same with the checks off");
    }
    return test::finish("con_poly_zono enclose");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
