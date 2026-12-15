// test_finite_signal_basic - the logic operations of finite signals

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/signals/@finiteSignal/combine.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "specification/finite_signal/finite_testing.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using FB = FiniteSignal<bool>;
using FK = FiniteSignal<Kleene>;
const bool tt = true, ff = false;
const Kleene kt = Kleene::true_, ku = Kleene::unknown, kf = Kleene::false_;

/// CORA's cases of &, | and ~.
void run(const std::string &b) {
    const FK s1({1.2, 2.4, 2.7, 3.9, 4.0, 4.5, 6.7}, {kt, ku, kf, ku, kf, kt, ku});
    const FK s2({0.9, 1.3, 3.0, 3.9, 4.2, 6.3}, {ku, kf, kt, ku, kt, ku});
    const FK sf({5}, {kf}), st({5}, {kt}), su({5}, {ku});
    check(fin_test::is(s1.and_(s2), {0.9, 1.3, 2.4, 2.7, 3.9, 4.0, 4.2, 6.3},
                       {ku, kf, ku, kf, ku, kf, kt, ku}),
          b + ": and");
    check(fin_test::is(sf.and_(s1), {5.0}, {kf}) && fin_test::is(sf.and_(s2), {5.0}, {kf}),
          b + ": false and");
    check(fin_test::is(s1.or_(s2), {1.2, 1.3, 3.0, 3.9, 4.5, 6.3}, {kt, ku, kt, ku, kt, ku}),
          b + ": or");
    check(fin_test::is(st.or_(s1), {5.0}, {kt}), b + ": true or");
    check(fin_test::is(s1.not_(), s1.time(), {kf, ku, kt, ku, kt, kf, ku}), b + ": not");
    check(fin_test::is(s2.not_(), s2.time(), {ku, kt, kf, ku, kf, ku}), b + ": not 2");
    check(fin_test::is(st.not_(), {5.0}, {kf}) && fin_test::is(su.not_(), {5.0}, {ku}),
          b + ": not constant");
    check(fin_test::is(FB({1, 2}, {tt, ff}).and_(FB({1.5, 2}, {ff, tt})), {1.5, 2.0}, {ff, ff}) ==
              false,
          b + ": Boolean");
    // an invalid input is refused (the operand)
    check(test::raises([&s1] { s1.and_(FK({1, 1}, {kt, kf})); }, Error::wrong_input_in_constructor),
          b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(s1.or_(s1).value() == s1.value(), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_finite_signal_basic");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
