// test_lean_interval_intersect - Interval::intersect against the CORALean oracle (its `and`)

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "oracle_testing.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("interval.and", [](test::oracle::Random &rnd) {
        for (const int n : {2, 5, 20}) {
            // J is I shifted by a third of its width, so the intervals overlap
            const Interval I = rnd.box(n);
            const Tensor shift = (I.sup() - I.inf()) * 0.3;
            const Interval J(I.inf() + shift, I.sup() + shift);
            test::oracle::check(I.intersect(J), lean::Interval(I).intersect(lean::Interval(J)));
        }
    });
    // a second interval that ends first, and one behind a gap of 2^-12: the oracle leaves crossed
    // bounds, the empty set
    test::oracle::run("interval.and", [](test::oracle::Random &) {
        const Interval I(Tensor({0.0, 0.0}), Tensor({1.0, 4.0}));
        const Interval J(Tensor({-1.0, -1.0}), Tensor({0.5, 2.0}));
        test::oracle::check(I.intersect(J), lean::Interval(I).intersect(lean::Interval(J)));
        const Interval gap(Tensor({1.0 + 0x1p-12, 0.0}), Tensor({2.0, 1.0}));
        const lean::Interval none = lean::Interval(I).intersect(lean::Interval(gap));
        test::check(I.intersect(gap).is_empty() && none.representsa("emptySet"),
                    "and: a gap is the empty set");
        // crossed by one machine epsilon: empty in CORALean, CORA's tolerance keeps the ordered
        // bounds (a superset)
        const Interval eps(Tensor({1.0 + 0x1p-52, 0.0}), Tensor({2.0, 1.0}));
        const Interval X = I.intersect(eps);
        test::check(lean::Interval(I).intersect(lean::Interval(eps)).representsa("emptySet"),
                    "and: crossed bounds are empty in the oracle");
        test::check(X.inf().data() == std::vector<double>{1.0, 0.0} &&
                        X.sup().data() == std::vector<double>{1.0 + 0x1p-52, 1.0},
                    "and: crossed within eps, the ordered bounds");
    });
    // an empty second operand: the empty set
    test::oracle::run("interval.and", [](test::oracle::Random &rnd) {
        const Interval I = rnd.box(3), none = Interval::empty(3);
        const lean::Interval theirs = lean::Interval(I).intersect(lean::Interval(none));
        test::check(I.intersect(none).is_empty() && theirs.representsa("emptySet"),
                    "and: the empty set");
    });
    return test::finish("lean interval intersect");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
