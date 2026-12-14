// call_name - the name of a function as a message shows it, from its place in the code
//
// Errors and warnings start with the function the user called, as Python writes it
// ("LinearSys.reach"), and, if another public function inside it raised, that one as a hint
// ("LinearSys.reach (in Zonotope.plus)"). The names come from std::source_location: the class and
// the function from the compiler's name of the function, a free function's class from the folder
// of its file (call_classes.def). The text is put together only when a message is raised.
//
// Syntax:
//           CallName n = call_name(where.function_name(), where.file_name());
//           CallNames names = call_names(where);
//           std::string prefix = call_prefix(where);
//
// See also: cora/global/error.h, cora/global/settings.h (InputChecks), call_classes.def

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's CORAerror reads the class and the function from dbstack.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"

#include <source_location>
#include <string>
#include <string_view>
#include <vector>

namespace cora::detail {

/// The name of a function in a message, and whether the function is a helper (aux_, priv_, of an
/// anonymous namespace, detail, a private/ or Python binding file), whose errors are named by the
/// public function it works for.
struct CallName {
    std::string name; ///< "Zonotope.contains", "Zonotope" (a constructor), "mat_exp.expm"
    bool helper;      ///< whether the function only helps a public one
};

/// The name of the function `function` (a compiler's std::source_location::function_name(), of
/// GCC, Clang or MSVC) in the file `file`; no part of the path is in the name.
CallName call_name(std::string_view function, std::string_view file);

/// The class of the folder of `file` (call_classes.def; private/ and algorithms/ count as the
/// folder above), "" if it has none or is not in the library.
std::string folder_class(std::string_view file);

/// The operators that a message names by `word` ("plus" is "+" and "+="), none for another word.
std::vector<std::string> symbols_of_word(std::string_view word);

/// The names of a message raised at `where`: the user's call (the outermost public function of
/// the thread), and the one that raised, if another (for a helper or a check, the innermost public
/// function); both empty if nothing has a name.
struct CallNames {
    std::string call;       ///< "LinearSys.reach"
    std::string inner_call; ///< "Zonotope.plus", or "" if it is the call
};

/// The names of a message raised at `where` (see CallNames).
CallNames call_names(const std::source_location &where);

/// The names of the active public function of the thread, for a message that is not raised in a
/// guarded function (an info of a verbose run).
CallNames active_call_names();

/// The names of the calls from `innermost` outwards, as active_call_names for the thread that made
/// it; the calls must still be running.
CallNames call_names_from(const Call *innermost);

/// The place of the guard of the user's call (the outermost public function of the thread) below
/// the library's roots, "sets/cont_set/plus.cpp:41"; empty if there is none or it is named by hand.
std::string active_call_place();

/// What a message raised at `where` starts with: the user's call (the outermost public function
/// of the thread), then the one that raised, if another, in parentheses (for a helper or a check,
/// the innermost public function); empty if nothing has a name.
std::string call_prefix(const std::source_location &where);

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
