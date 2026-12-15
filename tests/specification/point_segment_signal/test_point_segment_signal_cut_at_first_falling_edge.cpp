// test_point_segment_signal_cut_at_first_falling_edge - a signal false from its first fall on

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/signals/@pointSegmentSignal/cutAtFirstFallingEdge.m
// PROPERTY: specification/signals/@pointSegmentSignal/cutAtFirstFallingEdge.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/point_segment_signal.h"
#include "specification/point_segment_signal/signal_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {


using B = PointSegmentSignal<bool>;
const bool tt = true, ff = false;

/// CORA's cases; on random signals the values up to the first fall are kept and false after it.
void run(const std::string &b) {
    check(B({0}, {tt, ff}).cut_at_first_falling_edge() == B({0}, {tt, ff}), b + ": 1");
    check(B({0}, {ff, tt}).cut_at_first_falling_edge() == B({0}, {ff, tt}),
          b + ": no falling edge");
    check(B({0, 1, 2}, {ff, tt, tt, ff, tt, tt}).cut_at_first_falling_edge() ==
              B({0, 1}, {ff, tt, tt, ff}),
          b + ": 3");
    check(B({0, 1, 2}, {ff, tt, ff, tt, ff, tt}).cut_at_first_falling_edge() ==
              B({0, 1}, {ff, tt, ff, ff}),
          b + ": 4");
    check(B({0, 2, 3}, {tt, tt, ff, ff, ff, tt}).cut_at_first_falling_edge() ==
              B({0, 2}, {tt, tt, ff, ff}),
          b + ": 5");
    // random signals against the first fall on the sample times
    Rng rng(34);
    const std::vector<double> times = sig_test::times();
    for (int i = 0; i < 30; ++i) {
        const B s = sig_test::random_signal<bool>(rng);
        const B r = s.cut_at_first_falling_edge();
        bool fallen = false;
        for (std::size_t k = 0; k < times.size(); ++k) {
            check(r.at(times[k]) == (!fallen && s.at(times[k])), b + ": pointwise");
            fallen = fallen || (k + 1 < times.size() && s.at(times[k]) && !s.at(times[k + 1]));
        }
    }
    // an invalid input is refused (the operand)
    check(test::raises([] { B({0, 1}, {ff, ff, ff, ff}).cut_at_first_falling_edge(); },
                       Error::wrong_input_in_constructor),
          b + ": an invalid operand");
    // the same with the checks off
    {
        ChecksScope off(false);
        check(B({0}, {tt, ff}).cut_at_first_falling_edge().at(0), b + ": checks off");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_point_segment_signal_cut_at_first_falling_edge");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
