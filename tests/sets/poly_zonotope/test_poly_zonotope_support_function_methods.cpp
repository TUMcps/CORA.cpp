// test_poly_zonotope_support_function_methods - the methods of the support function hold the set

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// {a + 0.5 b + 0.25 a^2 | a, b in [-1, 1]} has the values [-1.25, 1.75]: "split" finds them, the
/// other methods hold them; along (0, 1) the second coordinate a^2 has [0, 1].
void the_methods(const std::string &b) {
    const PolyZonotope S(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.25, 1.0}}), Tensor({{0.5, 0.0}}),
                         {{1}, {2}}, {1});
    const Tensor D({{1.0, 0.0}, {0.0, 1.0}});
    for (const char *method : {"interval", "split", "bnb", "bnbAdv", "bernstein"}) {
        const std::string name = b + ": " + method;
        const Tensor upper = S.support_function(D, "upper", method),
                     lower = S.support_function(D, "lower", method);
        check(upper.data()[0] >= 1.75 - 1e-9 && upper.data()[1] >= 1.0 - 1e-9 &&
                  lower.data()[0] <= -1.25 + 1e-9 && lower.data()[1] <= 1e-9,
              name + " holds the values");
        const Interval I = S.support_function_range(D, method);
        check(test::close(I.inf().squeeze(-1), lower, 0) &&
                  test::close(I.sup().squeeze(-1), upper, 0),
              name + ": the range");
    }
    check(test::close(S.support_function(D, "upper", "interval"), S.support_function(D)),
          b + ": interval is the bound without a method");
    check(test::close(S.support_function(D, "upper", "split"), {1.75, 1.0}, 1e-2) &&
              test::close(S.support_function(D, "lower", "split"), {-1.25, 0.0}, 1e-2),
          b + ": split is tight");
}

// PROPERTY: quadProg bounds the values at sampled factors, and is exact on a convex square
void quadratic() {
    const PolyZonotope square(vec({1.0}), Tensor({{1.0}}), Tensor::zeros({0, 1}), {{2}}, {1});
    check(
        test::close(square.support_function(vec({1.0}), "upper", "quadProg").item(), 2.0, 1e-9) &&
            test::close(square.support_function(vec({1.0}), "lower", "quadProg").item(), 1.0, 1e-9),
        "quadProg: 1 + x^2");
    // a saddle and a cubic term: x y + x^3
    const PolyZonotope saddle(vec({0.0}), Tensor({{1.0}, {1.0}}), Tensor({{0.5}}), {{1, 1}, {3, 0}},
                              {1, 2});
    check(saddle.support_function(vec({1.0}), "upper", "quadProg").item() >= 2.5 - 1e-9,
          "quadProg: the saddle");
    Rng rng(13);
    for (int trial = 0; trial < 40; ++trial) {
        const PolyZonotope P = test::random_poly(rng, 2);
        const Tensor d = test::normal(rng, 2, 1).squeeze(-1);
        const double hi = P.support_function(d, "upper", "quadProg").item();
        const double lo = P.support_function(d, "lower", "quadProg").item();
        const std::vector<double> x = test::sample(P, rng, 200).data(), w = d.data();
        bool inside = true;
        for (std::size_t k = 0; k < x.size(); k += 2) {
            const double v = w[0] * x[k] + w[1] * x[k + 1];
            inside = inside && v <= hi + 1e-9 && v >= lo - 1e-9;
        }
        check(inside, "quadProg: trial " + std::to_string(trial));
    }
}

/// The refusals, and the checks off.
void refusals() {
    const PolyZonotope S(vec({0.0}), Tensor({{1.0}}), Tensor::zeros({0, 1}), {{2}}, {1});
    const Tensor d = vec({1.0});
    check(test::raises([&] { S.support_function(d, "upper", "globOpt"); }, Error::not_supported,
                       "globOpt"),
          "globOpt");
    check(test::raises([&] { S.support_function_range(d, "quadProg"); }, Error::wrong_value),
          "quadProg gives one bound, no range");
    check(test::raises([&] { S.support_function(d, "upper", "box"); }, Error::wrong_value), "box");
    ChecksScope off(false);
    check(test::close(S.support_function(d, "upper", "interval").item(), 1.0), "the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_methods(b); });
    refusals();
    quadratic();
    return test::finish("poly_zonotope support_function methods");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
