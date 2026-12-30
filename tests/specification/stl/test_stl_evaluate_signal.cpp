// test_stl_evaluate_signal - the signal of a formula on the signals of its propositions

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/@stl/evaluateSignal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::sets::Interval;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const Kleene T = Kleene::true_, U = Kleene::unknown, F = Kleene::false_;

/// A proposition of the name.
Stl prop(const std::string &name) {
    return Stl::proposition(name, AtomicProposition(Interval(test::vec({0}), test::vec({1}))));
}

/// CORA's case, the Boolean form, the connectives and constants, invalid inputs.
void run(const std::string &b) {
    const Stl p = prop("P"), q = prop("Q");
    const std::map<std::string, FiniteSignal<Kleene>> sigs{
        {"P", FiniteSignal<Kleene>({1.5, 2.5, 7.0, 8.5, 10}, {F, U, T, U, F})},
        {"Q",
         FiniteSignal<Kleene>({2.0, 3.5, 4.5, 5.5, 6.5, 7.5, 9.0, 10}, {F, U, T, U, T, F, U, F})}};
    const FiniteSignal<Kleene> s1 = p.until(q, StlInterval(0, 0.5)).evaluate_signal(9, sigs);
    // CORA's case, half-open: on [8.5, 9) P is false, but the unknown Q is its own witness
    check(test::close(test::vec(s1.time()), {1.5, 3.0, 4.5, 5.0, 6.5, 7.0, 9}) &&
              s1.value() == std::vector<Kleene>{F, U, T, U, T, F, U},
          b + ": CORA's case");
    // the connectives and constants act at every time
    const FiniteSignal<Kleene> s2 = ((~p & q) | Stl(false)).evaluate_signal(9, sigs);
    check(s2.at(4.6) == F && s2.at(8.0) == U && s2.at(1.0) == F, b + ": ~, & and |");
    check(Stl(true).evaluate_signal(3, sigs).value() == std::vector<Kleene>{T}, b + ": true");
    // Boolean signals
    const std::map<std::string, FiniteSignal<bool>> bools{
        {"P", FiniteSignal<bool>({3.5, 10}, {true, false})},
        {"Q", FiniteSignal<bool>({3, 4, 10}, {false, true, false})}};
    const FiniteSignal<bool> s3 = p.until(q, StlInterval(0, 2)).evaluate_signal(5, bools);
    check(s3.at(1.5) && !s3.at(0.5) && !s3.at(4.5), b + ": the Boolean until");
    // invalid inputs
    check(test::raises([&] { (void)p.finally(StlInterval(0, 1)).evaluate_signal(5, sigs); },
                       Error::not_supported),
          b + ": not desugared");
    check(test::raises([&] { (void)prop("R").evaluate_signal(5, sigs); }, Error::wrong_value),
          b + ": no signal");
    check(test::raises([&] { (void)p.evaluate_signal(11, sigs); }, Error::wrong_value),
          b + ": too short");
    check(test::raises([&] { (void)p.evaluate_signal(-1, sigs); }, Error::wrong_value),
          b + ": a negative duration");
    ChecksScope off(false);
    check(p.evaluate_signal(9, sigs).at(3) == T, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_evaluate_signal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
