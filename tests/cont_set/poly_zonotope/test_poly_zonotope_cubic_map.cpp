// test_poly_zonotope_cubic_map - PolyZonotope cubic_map: the image under a cubic map
//
// The independent generators become dependent on new factors (absorbRounding), so the image is
// exact: its point at the factors (alpha, the old independent coefficients on the new factors) is
// the cubic map of the point of the set. One generator per ordered triple of columns.
// Bit for bit against CORALean: tests/global/oracle/test_lean_poly_zonotope_maps.cpp.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/cubMap.m
// PROPERTY: contSet/@polyZonotope/cubMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// z_i = sum_k (k in ind[i]) x_k (x' T[i][k] x) at the point x of two coordinates.
std::vector<double> cubic(const std::vector<std::vector<Tensor>> &T, const std::vector<double> &x,
                          const std::vector<std::vector<int64_t>> &ind) {
    std::vector<double> z;
    for (std::size_t i = 0; i < T.size(); ++i) {
        double sum = 0.0;
        for (const int64_t k : ind[i]) {
            const std::vector<double> M = T[i][std::size_t(k)].data();
            double quad = 0.0;
            for (std::size_t r = 0; r < 2; ++r) {
                for (std::size_t c = 0; c < 2; ++c) {
                    quad += x[r] * M[2 * r + c] * x[c];
                }
            }
            sum += x[std::size_t(k)] * quad;
        }
        z.push_back(sum);
    }
    return z;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(36);
        const PolyZonotope P = test::random_poly(rng, 2);
        std::vector<std::vector<Tensor>> T;
        for (int i = 0; i < 2; ++i) {
            T.emplace_back();
            for (int k = 0; k < 2; ++k) {
                T.back().push_back(test::normal(rng, 2, 2));
            }
        }
        // the exact image
        const PolyZonotope S = P.cubic_map(T);
        // [c, G] has 1 + 4 columns, the independent part and the error box add 2 + 2 more
        const int64_t N = 1 + 4 + 2 + 2;
        check(S.dim() == 2 && S.num_dependent() == N * N * N, b + ": a generator per triple");
        check(S.independent_generators().shape()[0] == 0 && S.num_factors() == 2 + 4,
              b + ": no independent generators, a factor per absorbed one");
        check(close(S.center(), S.center().zeros_like(), 0.0), b + ": the center is 0");
        // the point of the set, its factors at the new ids
        const std::vector<double> beta = {0.5, -0.25};
        const std::vector<double> x = test::point(P, {{1, 0.4}, {2, -0.8}}, beta);
        const std::vector<int64_t> &id = S.ids();
        const std::map<int64_t, double> at = {
            {id[0], 0.4}, {id[1], -0.8}, {id[2], beta[0]}, {id[3], beta[1]}};
        const std::vector<std::vector<int64_t>> all = {{0, 1}, {0, 1}};
        check(close(Tensor::from_data(test::point(S, at, {}), {2}),
                    Tensor::from_data(cubic(T, x, all), {2}), 1e-12),
              b + ": the cubic map of the point");
        // ind: the matrices that do not enter are taken as zero
        const std::vector<std::vector<int64_t>> ind = {{1}, {0}};
        // the same point, the columns of ind only
        const PolyZonotope R = P.cubic_map(T, ind);
        const std::vector<int64_t> &idr = R.ids();
        const std::map<int64_t, double> at_r = {
            {idr[0], 0.4}, {idr[1], -0.8}, {idr[2], beta[0]}, {idr[3], beta[1]}};
        check(close(Tensor::from_data(test::point(R, at_r, {}), {2}),
                    Tensor::from_data(cubic(T, x, ind), {2}), 1e-12),
              b + ": the columns of ind");
        // the refused arguments
        check(test::raises([&] { P.cubic_map({}); }, Error::wrong_value), b + ": no output");
        check(test::raises([&] { P.cubic_map({{T[0][0]}}); }, Error::dimension_mismatch),
              b + ": one matrix per coordinate");
        check(
            test::raises([&] { P.cubic_map({{test::normal(rng, 3, 3), test::normal(rng, 3, 3)}}); },
                         Error::dimension_mismatch),
            b + ": the shape of the matrices");
        check(test::raises([&] { P.cubic_map(T, {{0}}); }, Error::dimension_mismatch),
              b + ": ind per output");
        check(test::raises([&] { P.cubic_map(T, {{0, 2}, {0}}); }, Error::wrong_value),
              b + ": ind in range");
    });
    Rng rng(37);
    const PolyZonotope P = test::sample_poly();
    const std::vector<std::vector<Tensor>> T = {{test::normal(rng, 2, 2), test::normal(rng, 2, 2)}};
    ChecksScope off(false);
    check(P.cubic_map(T).dim() == 1, "cubic_map: valid, checks off");
    // every sum nests to the right (cubContractDown): 1 + (1 + 2^53) is 2^53, not 2^53 + 2
    const double big = 9007199254740992.0;
    const PolyZonotope C(Tensor::from_data({1.0, 1.0, 1.0}, {3}),
                         Tensor::from_data({1.0, 1.0, 1.0}, {1, 3}), Tensor::zeros({0, 3}), {{1}},
                         {1});
    const Tensor none = Tensor::zeros({3, 3});
    const Tensor row = Tensor::from_data({1.0, 1.0, big, 0, 0, 0, 0, 0, 0}, {3, 3});
    const auto first = [&](const std::vector<Tensor> &Tk) {
        return C.cubic_map({Tk}).generators().data()[0];
    };
    check(first({row, none, none}) == big, "cubic_map: the sums over the rows nest to the right");
    const auto corner = [&](double q) {
        return Tensor::from_data({q, 0, 0, 0, 0, 0, 0, 0, 0}, {3, 3});
    };
    check(first({corner(1.0), corner(1.0), corner(big)}) == big,
          "cubic_map: the sum over k nests to the right");
    return test::finish("poly_zonotope cubic_map");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
