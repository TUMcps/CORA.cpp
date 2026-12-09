// test_con_poly_zono_zonotope - the zonotope of a constrained polynomial zonotope, with MATLAB CORA
//
// The zonotope contracts the factor domain with the constraints (the method), restricts the set to
// it and takes the zonotope of the polynomial zonotope. The centers and generators of four sets and
// the methods are those of CORA's zonotope(cPZ, method) (MATLAB R2024b, CORA v2026.1.0), to 1e-7
// per element (the linear programs of 'linearize' differ in the last digits). The set of T1 is
// known(); T2 is the example of CORA's zonotope.m (three factors); T3 has two nonlinear rows and an
// independent block; T4 a row of degree four, whose 'polynomial' contractor fails in CORA (a
// syntaxTree without rdivide), so it is not compared. The set of T5 has the row x1 = 5 on [-1, 1]:
// every contractor but 'polynomial' (which CORA leaves unchanged, as here) and 'none' raises
// Error::empty_set.
// 'drop' is the two blocks of generators side by side. 20 random points of T1 and T2 (seed 448)
// that meet the constraint lie in every zonotope.

// Authors:       Claude Sonnet 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/zonotope.m
// PROPERTY: contSet/@conPolyZono/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The center, the number of generators and the generators (row-major) of CORA's zonotope(cPZ, m).
struct Reference {
    int set;
    std::string method;
    std::vector<double> c;
    std::size_t h;
    std::vector<double> G;
};

/// The values of MATLAB CORA.
const std::vector<Reference> kReferences = {
    // T1, known()
    {1, "all", {1.6, 0.516}, 6, {0, -0.192, 0, -0.128, 0, 0.256, 0.4, 0.216, 0, 0.192, 0.25, 0}},
    {1,
     "forwardBackward",
     {1.6, 0.516},
     6,
     {0, -0.192, 0, -0.128, 0, 0.256, 0.4, 0.216, 0, 0.192, 0.25, 0}},
    {1,
     "interval",
     {1.6, 0.516},
     6,
     {0, -0.192, 0, -0.128, 0, 0.256, 0.4, 0.216, 0, 0.192, 0.25, 0}},
    {1,
     "linearize",
     {1.6, 0.516},
     6,
     {0, -0.192, 0, -0.128, 0, 0.256, 0.4, 0.216, 0, 0.192, 0.25, 0}},
    {1, "none", {1, 0}, 3, {1, 0.5, 0, 1, 0.25, 0}},
    {1, "polynomial", {1.5, 0.43}, 6, {0, -0.16, 0, -0.16, 0, 0.32, 0.5, 0.27, 0, 0.16, 0.25, 0}},
    // T2, the example of zonotope.m
    {2, "all", {0.5, 0}, 5, {1, 1, 1.5, 0, 0.75, 0.75, 1.125, 1.125, 1.125, 2.125}},
    {2, "forwardBackward", {0.5, 0}, 5, {1, 1, 1.5, 0, 0.75, 0.75, 1.125, 1.125, 1.125, 2.125}},
    {2, "interval", {0, 0}, 4, {2, 0, 1, 2, 2, 2, 1, 1}},
    {2, "linearize", {0, 0}, 4, {2, 0, 1, 2, 2, 2, 1, 1}},
    {2, "none", {0, 0}, 4, {2, 0, 1, 2, 2, 2, 1, 1}},
    {2, "polynomial", {0.5, 0}, 5, {1, 1, 1.5, 0, 0.75, 0.75, 1.125, 1.125, 1.125, 2.125}},
    // T3, two nonlinear rows and an independent block
    {3,
     "all",
     {1.9585, -0.417},
     8,
     {-0.2, -0, 0.5, 0, 0.0625, -0.125, 0.03, -0.06, 1, 0.5, -0.0375, 0.075, 0.1, 0, 0, 0.2}},
    {3,
     "forwardBackward",
     {1.9585, -0.417},
     8,
     {-0.2, -0, 0.5, 0, 0.0625, -0.125, 0.03, -0.06, 1, 0.5, -0.0375, 0.075, 0.1, 0, 0, 0.2}},
    {3, "interval", {2, -0.5}, 5, {1, 0, 0.5, -1, 1, 0.5, 0.1, 0, 0, 0.2}},
    {3, "linearize", {2, -0.5}, 5, {1, 0, 0.5, -1, 1, 0.5, 0.1, 0, 0, 0.2}},
    {3, "none", {2, -0.5}, 5, {1, 0, 0.5, -1, 1, 0.5, 0.1, 0, 0, 0.2}},
    {3,
     "polynomial",
     {1.9585, -0.417},
     8,
     {-0.2, -0, 0.5, 0, 0.0625, -0.125, 0.03, -0.06, 1, 0.5, -0.0375, 0.075, 0.1, 0, 0, 0.2}},
    // T4, a row of degree four
    {4,
     "forwardBackward",
     {0, 1},
     4,
     {0.914691219229, 1.82938243846, -0.76528557975, 0, 0.418330013267, 0.836660026534, 0.3, 0}},
    {4, "interval", {0, 1}, 4, {1, 2, -1, 0, 0.5, 1, 0.3, 0}},
    {4, "linearize", {0, 1}, 4, {1, 2, -1, 0, 0.5, 1, 0.3, 0}},
    {4, "none", {0, 1}, 4, {1, 2, -1, 0, 0.5, 1, 0.3, 0}},
    // T5, the row x1 = 5 on [-1, 1]
    {5, "polynomial", {0.5, 0}, 2, {1, 1, 0.5, 0}},
    {5, "none", {0, 0}, 2, {1, 0, 1, 1}},
};

/// The sets T2, T3, T4 and T5 (T1 is known()).
ConPolyZono aux_set(int k) {
    // the set without independent generators
    const Tensor none = Tensor::zeros({0, 2});
    switch (k) {
    case 2:
        return {test::vec({0, 0}),
                Tensor::from_data({2, 0, 1, 2, 2, 2, 1, 1}, {4, 2}),
                {{1, 0, 0}, {0, 1, 0}, {2, 1, 0}, {0, 0, 1}},
                Tensor::from_data({1, -0.5, 0.5}, {1, 3}),
                test::vec({0.5}),
                {{1, 0, 0}, {0, 1, 1}, {0, 2, 0}},
                none,
                {1, 2, 3}};
    case 3:
        // two nonlinear rows and an independent block
        return {test::vec({1, -1}),
                Tensor::from_data({1, 0, 2, 1, 0.5, -1}, {3, 2}),
                {{1, 1}, {2, 0}, {0, 3}},
                Tensor::from_data({1, 1, 0, 0, 0.5, -1}, {2, 3}),
                test::vec({0.3, 0.1}),
                {{2, 0}, {0, 1}, {1, 1}},
                Tensor::from_data({0.1, 0, 0, 0.2}, {2, 2}),
                {1, 2}};
    case 4:
        // a row of degree four
        return {test::vec({0, 1}),
                Tensor::from_data({1, 2, -1, 0, 0.5, 1}, {3, 2}),
                {{1, 2}, {3, 0}, {2, 1}},
                Tensor::from_data({1, 0.5}, {1, 2}),
                test::vec({0.2}),
                {{4, 0}, {1, 1}},
                Tensor::from_data({0.3, 0}, {1, 2}),
                {1, 2}};
    default:
        return {test::vec({0, 0}),
                Tensor::from_data({1, 0, 1, 1}, {2, 2}),
                {{1, 0}, {0, 1}},
                Tensor::from_data({1}, {1, 1}),
                test::vec({5}),
                {{1, 0}},
                none,
                {1, 2}};
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &bk) {
        // the values of MATLAB CORA
        for (const Reference &ref : kReferences) {
            const ConPolyZono S = ref.set == 1 ? known() : aux_set(ref.set);
            const Zonotope Z = S.zonotope(ref.method);
            const std::string what = bk + ": T" + std::to_string(ref.set) + " " + ref.method;
            check(Z.generators().shape()[0] == int64_t(ref.h) &&
                      test::close(Z.center(), ref.c, 1e-7) &&
                      test::close(Z.generators(), ref.G, 1e-7),
                  what);
        }
        // the default is 'linearize'
        check(test::close(known().zonotope().generators(),
                          known().zonotope("linearize").generators()),
              bk + ": the default method");
        // an empty domain
        for (const std::string m : {"linearize", "forwardBackward", "interval", "all"}) {
            check(test::raises([&] { (void)aux_set(5).zonotope(m); }, Error::empty_set),
                  bk + ": an empty domain, " + m);
        }
        (void)aux_set(5).zonotope("none");
        // the unknown method
        check(test::raises([&] { (void)known().zonotope("fixpoint"); }, Error::wrong_value),
              bk + ": an unknown method");
        // the two blocks side by side, and the points of the set inside the zonotope
        const ConPolyZono S = known();
        const std::vector<double> x0 = point(S, kA0, {kBeta0});
        const Zonotope D = S.zonotope("drop");
        check(D.generators().shape()[0] == 3 && test::close(D.center(), S.c()),
              bk + ": drop, the two blocks");
        const std::vector<std::string> methods = {
            "linearize", "forwardBackward", "polynomial", "interval", "all", "none", "drop"};
        // random points of T1 (a1 - 0.5 a2 = 0.7) and T2 (a1 - 0.5 a2 a3 + 0.5 a2^2 = 0.5)
        Rng rng(448);
        const ConPolyZono T2 = aux_set(2);
        for (int t = 0; t < 20; ++t) {
            std::vector<double> u(4);
            rng.uniform(u.data(), u.size(), -1.0, 1.0);
            const double a1 = 0.6 + 0.4 * u[0];
            const std::vector<double> p1 = point(S, {a1, 2 * (a1 - 0.7)}, {u[1]});
            const double a1b = 0.5 + 0.5 * u[0] * u[1] - 0.5 * u[0] * u[0];
            if (std::abs(a1b) > 1) {
                continue;
            }
            const std::vector<double> p2 = point(T2, {a1b, u[0], u[1]}, {});
            for (const std::string &m : methods) {
                check(S.zonotope(m).contains(test::vec(p1)), bk + ": a point of T1 in " + m);
                check(T2.zonotope(m).contains(test::vec(p2)), bk + ": a point of T2 in " + m);
            }
        }
    });
    {
        ChecksScope off(false);
        (void)known().zonotope();
    }
    return test::finish("con_poly_zono zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
