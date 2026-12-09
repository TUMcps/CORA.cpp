// test_interval_uplus - interval uplus: the unary plus of an interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/uplus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void uplus_is_the_identity(const std::string &b) {
    const Interval I(vec({-1.0, 0.0}), vec({2.0, 0.5}));
    check(close(I.uplus().inf(), I.inf(), 0) && close(I.uplus().sup(), I.sup(), 0),
          b + ": the interval itself");
    check(close((+I).inf(), I.inf(), 0) && close((+I).sup(), I.sup(), 0), b + ": the operator");
}

/// uplus has no input to refuse; with the checks off the result is the same.
void checks_and_their_switch() {
    const Interval I(vec({0.0, 1.0}), vec({1.0, 2.0}));
    const Tensor on = I.uplus().sup();
    ChecksScope off(false);
    check(close(I.uplus().sup(), on, 0), "uplus: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(uplus_is_the_identity);
    checks_and_their_switch();
    return test::finish("interval uplus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
