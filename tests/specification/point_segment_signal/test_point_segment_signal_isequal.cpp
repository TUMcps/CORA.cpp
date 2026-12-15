// test_point_segment_signal_isequal - the equality of logic signals

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/kleeneSignal.m:eq
// CORA: specification/signals/fourValuedSignal.m:eq

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/kleene.h"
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

/// Equal values and time points up to the tolerance; a negative tolerance refused.
void run(const std::string &b) {
    const B a({0, 1}, {tt, tt, ff, ff});
    check(a.isequal(B({0, 1}, {tt, tt, ff, ff})) && a == B({0, 1}, {tt, tt, ff, ff}),
          b + ": equal");
    check(!a.isequal(B({0, 2}, {tt, tt, ff, ff})) && !a.isequal(B({0}, {tt, tt})),
          b + ": different");
    check(a.isequal(B({0, 1.25}, {tt, tt, ff, ff}), 0.5) &&
              !a.isequal(B({0, 1.25}, {tt, tt, ff, ff})),
          b + ": tolerance");
    check(KleeneSignal::uniform_signal(Kleene::unknown) ==
              KleeneSignal({0}, {Kleene::unknown, Kleene::unknown}),
          b + ": Kleene");
    // an invalid input is refused
    check(test::raises([&a] { a.isequal(a, -1.0); }, Error::wrong_value),
          b + ": a negative tolerance");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(a.isequal(a, 0.0), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_isequal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
