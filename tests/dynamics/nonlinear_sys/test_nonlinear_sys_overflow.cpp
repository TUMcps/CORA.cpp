// test_nonlinear_sys_overflow - no set and no verdict from dynamics that overflow over a box
//
// The cases of overflow_testing.h on every backend.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "overflow_testing.h"
#include "testing.h"


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(test::overflow::all_are_refused);
    return test::finish("nonlinearSys overflow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
