// basic - the four-valued reading of the observations of a Kleene value
//
// to_four_valued: true_ where only true was observed, false_ where only false, unknown where both,
// inconclusive where neither.
//
// See also: tentative_kleene_signal.h, get_interval

// CORA.cpp only: the small members of the class (toFourValued is private in CORA)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/four_valued.h"
#include "cora/specification/point_segment_signal.h"
#include "cora/specification/tentative_kleene_signal.h"
#include "specification/point_segment_signal/private/priv.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

// =====================================  to_four_valued  ===================================== //
// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

/// The observations as a four-valued signal: inconclusive where none was made.
FourValuedSignal TentativeKleeneSignal::to_four_valued() const {
    return priv_zip<FourValued>(can_be_true_, can_be_false_, [](bool t, bool f) {
        return t && f ? FourValued::unknown
               : t    ? FourValued::true_
               : f    ? FourValued::false_
                      : FourValued::inconclusive;
    });
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
