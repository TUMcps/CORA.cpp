// test_point_segment_signal_operators - the operators of logic signals

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/logicSignal.m:and
// CORA: specification/signals/logicSignal.m:or

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
const bool tt = true, ff = false;

/// ~, &, | and == are not_, and_, or_ and isequal.
void run(const std::string &b) {
    const B a({0, 1}, {tt, tt, ff, ff}), c({0, 2}, {ff, tt, tt, ff});
    check((a & c) == B::and_({a, c}) && (a | c) == B::or_({a, c}) && ~a == a.not_(),
          b + ": Boolean");
    const KleeneSignal k = KleeneSignal::from_bool_signal(a), m = KleeneSignal::from_bool_signal(c);
    check((k & m) == KleeneSignal::from_bool_signal(a & c) &&
              (k | m) == KleeneSignal::from_bool_signal(a | c) &&
              ~k == KleeneSignal::from_bool_signal(~a),
          b + ": Kleene");
    const FourValuedSignal f = FourValuedSignal::from_kleene_signal(k);
    const FourValuedSignal g = FourValuedSignal::from_kleene_signal(m);
    check((f & g) == FourValuedSignal::from_kleene_signal(k & m) &&
              (f | g) == FourValuedSignal::from_kleene_signal(k | m) &&
              ~f == FourValuedSignal::from_kleene_signal(~k) && !(f == ~f),
          b + ": four-valued");
    // an invalid input is refused (the operand)
    check(test::raises([&a] { return a & B({0}, {tt}); }, Error::wrong_input_in_constructor),
          b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check((a & c) == B::and_({a, c}), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_operators");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
