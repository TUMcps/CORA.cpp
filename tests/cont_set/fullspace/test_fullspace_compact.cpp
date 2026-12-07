// test_fullspace_compact - Fullspace::compact_impl: the whole space is returned as it is

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/compact.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"
#include "testing.h"

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const Fullspace S(3);
    // CORA returns before it reads the method and tol: any of them is accepted
    const Set R = static_cast<const ContSet &>(S).compact("anything", -1.0);
    check(R.is<Fullspace>() && R->dim() == S.dim(), "Fullspace: the same class and dimension");
    ChecksScope off(false);
    check(static_cast<const ContSet &>(S).compact().is<Fullspace>(), "the checks off");
    return test::finish("fullspace compact");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
