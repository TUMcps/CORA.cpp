// test_poly_zonotope_sum - PolyZonotope sum: over shared factors, and along an axis of the elements
//
// The points of the sum at the shared factors are the sum of the points of the summands, with
// the center of every summand added (CORA adds the first one's again, docs/cora-differences.md).
//
// Bit for bit against CORALean: tests/global/oracle/test_lean_poly_zonotope_maps.cpp.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       23-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/sum.m
// PROPERTY: contSet/@polyZonotope/sum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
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
using test::vec;


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sums of the entries of the elements along an axis.
void along_an_axis(const std::string &b) {
    const PolyZonotope S = PolyZonotope::tensor(Tensor::from_data({1, 2, 3, 4, 5, 6}, {2, 3}),
                                                Tensor::from_data({1, 0, 0, 0, 0, 1}, {1, 2, 3}),
                                                Tensor::zeros({0, 2, 3}), {{1}}, {1}, Shape{2, 3});
    const PolyZonotope rows = S.sum(1), columns = S.sum(-2);
    check(close(rows.center(), {6.0, 15.0}) && close(rows.generators(), {1.0, 1.0}),
          b + ": the sums of the rows");
    check(close(columns.center(), {5.0, 7.0, 9.0}) && columns.ids() == S.ids(),
          b + ": of the columns, over the same factors");
    check(rows.sum(0).dim() == 1 && rows.tensor_shape().empty(), b + ": of one axis");
    check(test::raises([&] { S.sum(2); }, Error::wrong_value, "axes"), b + ": no such axis");
    check(S.sum({S}).dim() == 6, b + ": a list is the sum of sets");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(21);
        const PolyZonotope P = test::random_poly(rng, 2), Q = test::random_poly(rng, 2),
                           R(vec({5.0, -1.0}), Tensor::from_data({1, 2}, {1, 2}),
                             Tensor::from_data({1, 1}, {1, 2}), {{1}}, {3});
        const PolyZonotope S = P.sum({Q, R});
        check(S.ids() == std::vector<int64_t>({1, 2, 3}), b + ": the union of the identifiers");
        // the points of the sum at shared factor values
        const std::map<int64_t, double> alpha = {{1, 0.3}, {2, -0.6}, {3, 0.9}};
        const std::vector<double> sp = test::point(S, alpha, {0.1, -0.2, 0.3, 0.4, 0.5}),
                                  pp = test::point(P, alpha, {0.1, -0.2}),
                                  qp = test::point(Q, alpha, {0.3, 0.4}),
                                  rp = test::point(R, alpha, {0.5});
        // the sum of the points of the summands
        std::vector<double> sum(2);
        for (int i = 0; i < 2; ++i) {
            sum[std::size_t(i)] = pp[std::size_t(i)] + qp[std::size_t(i)] + rp[std::size_t(i)];
        }
        check(close(Tensor::from_data(sp, {2}), Tensor::from_data(sum, {2}), 1e-12),
              b + ": the points add");
        check(close(S.center(), (P.center() + Q.center() + R.center()), 1e-12),
              b + ": every center is added once");
        check(P.sum({}).isequal(P), b + ": an empty list");
        along_an_axis(b);
    });
    const PolyZonotope P = test::sample_poly();
    check(test::raises([&] { P.sum({PolyZonotope::origin(3)}); }, Error::dimension_mismatch),
          "sum: dimension");
    ChecksScope off(false);
    check(P.sum({P}).dim() == 2 && P.sum(0).dim() == 1, "sum: valid with the checks off");
    return test::finish("poly_zonotope sum");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
