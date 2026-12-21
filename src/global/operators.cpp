// operators - the operators of the global classes: printing a table of choices, comparing owners

// CORA.cpp only: CORA has no registries.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/help.h"
#include "cora/global/message.h"
#include "cora/global/registry.h"

#include <ostream>

namespace cora {


// ===========================================  MAIN  =========================================== //

// =======================================  operator<<  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

/// Prints the table with the C++ calls (help.h).
std::ostream &operator<<(std::ostream &out, const Choices &choices) {
    return out << choices.text(Language::cpp);
}


// =======================================  operator<<  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

/// Prints one entry in detail with the C++ calls.
std::ostream &operator<<(std::ostream &out, const Choice &choice) {
    return out << choice_text(choice, Language::cpp);
}


// =======================================  operator==  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

/// Whether two owners are the same operation of the same class, told apart by type (registry.h).
bool Owner::operator==(const Owner &other) const {
    return type == other.type && operation == other.operation;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
