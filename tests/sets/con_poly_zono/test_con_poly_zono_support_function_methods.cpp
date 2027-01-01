// test_con_poly_zono_support_function_methods - the methods of the support function hold the set

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "testing.h"

#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bounds along (1, 1) as CORA gives them, and that they hold the values at points of the set.
void the_methods(const std::string &b) {
    const ConPolyZono S = known();
    const Tensor d = vec({1.0, 1.0});
    const std::vector<std::pair<std::string, std::vector<double>>> known_values = {
        {"conZonotope", {0.866, 3.366}}, {"interval", {0.482, 3.75}}, {"split", {1.2066875, 3.11}}};
    for (const auto &[method, ends] : known_values) {
        const Interval I = S.support_function_range(d, method);
        check(test::close(I.inf(), {ends[0]}) && test::close(I.sup(), {ends[1]}),
              b + ": the range by " + method);
        check(test::close(S.support_function(d, "upper", method).item(), ends[1]) &&
                  test::close(S.support_function(d, "lower", method).item(), ends[0]),
              b + ": both ends by " + method);
        for (int k = 0; k <= 64; ++k) {
            const double a2 = -1.0 + 1.6 * k / 64;
            const std::vector<double> x = point(S, {0.7 + 0.5 * a2, a2}, {k % 2 == 0 ? 1.0 : -1.0});
            check(I.contains(vec({x[0] + x[1]}), 1e-9).all(), b + ": a point: " + method);
        }
    }
    // "quadProg": a bound by a program, holds the same points
    const Interval Q = S.support_function_range(d, "quadProg");
    for (int k = 0; k <= 64; ++k) {
        const double a2 = -1.0 + 1.6 * k / 64;
        const std::vector<double> x = point(S, {0.7 + 0.5 * a2, a2}, {k % 2 == 0 ? 1.0 : -1.0});
        check(Q.contains(vec({x[0] + x[1]}), 1e-9).all(), b + ": a point: quadProg");
    }
    // more halvings are no wider; none is the method "interval"
    const Interval none = S.support_function_range(d, "split", 0),
                   four = S.support_function_range(d, "split", 4);
    check(test::close(none.sup(), {3.75}) && four.sup().item() <= 3.75 && four.sup().item() >= 3.11,
          b + ": the number of halvings");
}

/// A batch of directions, the empty set, and the refusals.
void batches_empty_and_refusals() {
    const ConPolyZono S = known();
    const Tensor D({{1.0, 0.0}, {1.0, 1.0}});
    check(test::close(S.support_function(D, "upper", "interval"), {2.25, 3.75}), "a batch");
    check(S.support_function_range(D, "interval").inf().shape() == Shape{2, 1}, "ranges");
    // a = 3 for a in [-1, 1]
    const ConPolyZono none(vec({5.0}), Tensor({{1.0}}), {{1}}, Tensor({{1.0}}), vec({3.0}), {{1}},
                           Tensor::zeros({0, 1}), {1});
    const double inf = std::numeric_limits<double>::infinity();
    check(none.support_function(vec({1.0}), "upper", "split").item() == -inf &&
              none.support_function(vec({1.0}), "lower", "interval").item() == inf &&
              none.support_function_range(vec({1.0}), "conZonotope").is_empty(),
          "the empty set");
    check(S.support_function(D, "upper", "quadProg").shape() == Shape{2}, "quadProg: a batch");
    check(test::raises([&] { S.support_function(D, "upper", "box"); }, Error::wrong_value), "box");
    check(test::raises([&] { S.support_function(D, "most", "split"); }, Error::wrong_value),
          "a type");
    check(test::raises([&] { S.support_function(D, "upper", "split", -1); }, Error::wrong_value),
          "splits");
    ChecksScope off(false);
    check(test::close(S.support_function(D, "upper", "interval"), {2.25, 3.75}), "checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_methods(b); });
    batches_empty_and_refusals();
    return test::finish("con_poly_zono support_function methods");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
