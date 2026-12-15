// test_finite_signal_combine - the combination of two finite signals by an operation

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/combine.m
// PROPERTY: specification/signals/@finiteSignal/combine.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "specification/finite_signal/finite_testing.h"
#include "testing.h"

#include <algorithm>
#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using FB = FiniteSignal<bool>;
using FK = FiniteSignal<Kleene>;
const Kleene kt = Kleene::true_, ku = Kleene::unknown, kf = Kleene::false_;

/// CORA's conjunction case; on random signals op at every time up to the shorter duration.
void run(const std::string &b) {
    const FK s1({1.2, 2.4, 2.7, 3.9, 4.0, 4.5, 6.7}, {kt, ku, kf, ku, kf, kt, ku});
    const FK s2({0.9, 1.3, 3.0, 3.9, 4.2, 6.3}, {ku, kf, kt, ku, kt, ku});
    const auto conj = [](Kleene x, Kleene y) { return x & y; };
    check(fin_test::is(FK::combine(conj, s1, s2), {0.9, 1.3, 2.4, 2.7, 3.9, 4.0, 4.2, 6.3},
                       {ku, kf, ku, kf, ku, kf, kt, ku}),
          b + ": conjunction");
    Rng rng(42);
    const auto imp = [](Kleene x, Kleene y) { return (~x) | y; };
    for (int i = 0; i < 20; ++i) {
        const FK x = fin_test::random_signal<Kleene>(rng), y = fin_test::random_signal<Kleene>(rng);
        const FK r = FK::combine(imp, x, y);
        check(r.duration() == std::min(x.duration(), y.duration()), b + ": the shorter duration");
        for (const double t : fin_test::times(r.duration())) {
            check(t == r.duration() || r.at(t) == imp(x.at(t), y.at(t)), b + ": pointwise");
        }
    }
    // an invalid input is refused
    check(test::raises([&s1] { FK::combine(nullptr, s1, s1); }, Error::wrong_value),
          b + ": no operation");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(FK::combine(conj, s1, s1).value() == s1.value(), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_combine");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
