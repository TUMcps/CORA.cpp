// test_interval_cart_prod - interval cart_prod: intervals stacked, a point as a degenerate interval

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/cartProd_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void cart_prod_stacks_columns(const std::string &b) {
    const Interval I1(vec({-1.0, -3.0}), vec({1.0, 6.0})), I2(vec({-2.0, 1.0}), vec({4.0, 2.0}));
    const Interval P = I1.cart_prod(I2);
    check(P.dim() == 4 && close(P.inf(), std::vector<double>{-1, -3, -2, 1}) &&
              close(P.sup(), std::vector<double>{1, 6, 4, 2}),
          b + ": the columns are stacked");
    const Set S = cart_prod(I1, I2);
    check(close(S.as<Interval>().inf(), P.inf()), b + ": the registry gives the same interval");
}

/// Two rows are joined side by side; a column with a row is refused.
void cart_prod_joins_rows(const std::string &b) {
    const Interval R1 = Interval::matrix(Tensor({{0.0, 1.0}}), Tensor({{1.0, 2.0}})),
                   R2 = Interval::matrix(Tensor({{5.0}}), Tensor({{6.0}}));
    const Interval P = R1.cart_prod(R2);
    check(P.inf().shape() == std::vector<int64_t>({1, 3}) &&
              close(P.sup(), std::vector<double>{1, 2, 6}),
          b + ": the rows are joined");
    check(test::raises([&] { R1.cart_prod(Interval(vec({0.0, 1.0}), vec({1.0, 2.0}))); },
                       Error::dimension_mismatch),
          b + ": a row and a column of 2 entries");
}

/// The product with an empty operand is empty, member by member; a point is the interval [p, p], on
/// either side.
void cart_prod_with_empty_and_with_a_point(const std::string &b) {
    const Interval I(vec({0.0, 1.0}), vec({1.0, 2.0}));
    const Interval E = Interval::empty(2);
    check(E.cart_prod(I).is_empty() && E.cart_prod(I).dim() == 4 && I.cart_prod(E).is_empty(),
          b + ": the product with the empty interval is empty, of dimension n + m");
    const Interval P = Interval::stack({I, E}).cart_prod(Interval::stack({I, I}));
    check(P.empty_mask().flags({2}) == std::vector<uint8_t>({0, 1}), b + ": a batch, by member");
    const Tensor p = vec({7.0});
    check(close(I.cart_prod(p).inf(), std::vector<double>{0, 1, 7}) &&
              close(I.cart_prod(p).sup(), std::vector<double>{1, 2, 7}),
          b + ": the point after the interval");
    check(close(Interval::cart_prod(p, I).inf(), std::vector<double>{7, 0, 1}),
          b + ": the point before the interval");
}

/// A batch is stacked member by member; mismatched batches are refused; checks off give the same.
void checks_and_their_switch() {
    const Interval A(vec({0.0}), vec({1.0})), B(vec({2.0}), vec({3.0}));
    const Interval two = Interval::stack({A, B}), three = Interval::stack({A, B, A});
    const Interval P = two.cart_prod(two);
    check(P.inf().shape() == std::vector<int64_t>({2, 2}) &&
              close(P.sup(), std::vector<double>{1, 1, 3, 3}),
          "cart_prod: a batch of two");
    check(test::raises([&] { two.cart_prod(three); }, Error::dimension_mismatch),
          "cart_prod: batches of 2 and 3");
    check(test::raises([&] { A.cart_prod(Tensor::from_data({1.0}, {1}).squeeze(0)); },
                       Error::dimension_mismatch),
          "cart_prod: a point without an element axis");
    const Tensor on = A.cart_prod(B).sup();
    ChecksScope off(false);
    check(close(A.cart_prod(B).sup(), on, 0), "cart_prod: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        cart_prod_stacks_columns(b);
        cart_prod_joins_rows(b);
        cart_prod_with_empty_and_with_a_point(b);
    });
    checks_and_their_switch();
    return test::finish("interval cart_prod");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
