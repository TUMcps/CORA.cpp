// call_name - the name of a function as a message shows it, from its place in the code
//
// Syntax:
//           CallName n = call_name(where.function_name(), where.file_name());
//           std::string prefix = call_prefix(where);
//
// See also: global/call_name.h, call_classes.def

// Authors:       Claude Opus 5.5
// Written:       13-December-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's CORAerror reads the class and the function from dbstack.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/call_name.h"

#include "cora/global/settings.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cora::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Tables ------------------------------------------------------------------------------------------

/// The folders of call_classes.def and their classes.
constexpr std::pair<std::string_view, std::string_view> kFolders[] = {
#define CORA_FOLDER(folder, name) {folder, name},
#include "global/call_classes.def"
#undef CORA_FOLDER
};

/// The names of operators in files that hold several (operators.cpp, basic.cpp).
// NOLINTBEGIN(clones): a table of pairs of words, as the Greek letters of svg.cpp
constexpr std::pair<std::string_view, std::string_view> kOperators[] = {
    {"+", "plus"},  {"-", "minus"},  {"*", "mtimes"},  {"/", "mrdivide"},  {"==", "eq"},
    {"!=", "ne"},   {"<", "lt"},     {"<=", "le"},     {">", "gt"},        {">=", "ge"},
    {"&", "and"},   {"|", "or"},     {"!", "not"},     {"[]", "subsref"},  {"()", "call"},
    {"+=", "plus"}, {"-=", "minus"}, {"*=", "mtimes"}, {"/=", "mrdivide"}, {"<<", "display"},
};
// NOLINTEND(clones)


// Parsing -----------------------------------------------------------------------------------------

/// Whether c can be part of an identifier.
bool aux_identifier(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

/// `text` with every `from` replaced by `to`.
std::string aux_replace(std::string_view text, std::string_view from, std::string_view to) {
    std::string out;
    std::size_t start = 0;
    for (std::size_t at = text.find(from); at != std::string_view::npos;
         at = text.find(from, start)) {
        out.append(text.substr(start, at - start)).append(to);
        start = at + from.size();
    }
    return out.append(text.substr(start));
}

/// The end of the word "operator" and its symbol at `at` of `s` (MSVC writes "operator +"), or
/// `at` if no operator starts there.
std::size_t aux_operator_end(const std::string &s, std::size_t at) {
    const std::string_view word = "operator";
    if (s.compare(at, word.size(), word) != 0 || (at > 0 && aux_identifier(s[at - 1])) ||
        (at + word.size() < s.size() && aux_identifier(s[at + word.size()]))) {
        return at;
    }
    std::size_t end = at + word.size();
    while (end < s.size() && s[end] == ' ') {
        ++end;
    }
    if (s.compare(end, 2, "()") == 0) {
        return end + 2;
    }
    while (end < s.size() && std::strchr("+-*/%^&|~!=<>[]", s[end]) != nullptr && s[end] != '\0') {
        ++end;
    }
    return end;
}

/// The qualified name of `function`, split at "::": the text before the parameter list, after
/// the return type, without template arguments, and cut before a lambda ("<lambda_1>", MSVC).
std::vector<std::string> aux_parts(std::string_view function) {
    // the anonymous namespaces of GCC, Clang and MSVC, as one word without brackets
    std::string s(function);
    for (const std::string_view anonymous :
         {"(anonymous namespace)", "{anonymous}", "`anonymous namespace'"}) {
        s = aux_replace(s, anonymous, "@anonymous");
    }
    // the parameter list starts at the first "(" outside template arguments and operator names
    std::vector<std::string> parts(1);
    int depth = 0;
    for (std::size_t i = 0; i < s.size();) {
        const std::size_t end = aux_operator_end(s, i);
        if (end != i) {
            std::string op = s.substr(i, end - i);
            op.erase(std::remove(op.begin(), op.end(), ' '), op.end());
            parts.back() += op;
            i = end;
            continue;
        }
        // brackets of template arguments, the parameter list, and the separators of the parts
        const char c = s[i++];
        if (c == '<') {
            ++depth;
        } else if (c == '>') {
            --depth;
        } else if (depth > 0) {
            continue;
        } else if (c == '(') {
            break;
        } else if (c == ' ' || c == '*' || c == '&') {
            parts.assign(1, "");
        } else if (c == ':' && i < s.size() && s[i] == ':') {
            ++i;
            parts.emplace_back();
        } else {
            parts.back() += c;
        }
    }
    // a lambda of MSVC is a part of its own: the function is the one around it
    if (parts.size() > 1 && parts[0].empty()) {
        parts.erase(parts.begin());
    }
    for (std::size_t k = 0; k < parts.size(); ++k) {
        if (parts[k].empty()) {
            parts.resize(k);
            break;
        }
    }
    return parts;
}


// Names -------------------------------------------------------------------------------------------

/// The path of `file` below src/ or include/cora/ with '/' between folders; empty for a file of
/// another place (a user's program, a test).
std::string aux_library_path(std::string_view file) {
    std::string path(file);
    std::replace(path.begin(), path.end(), '\\', '/');
    for (const std::string_view root : {"/include/cora/", "/src/"}) {
        const std::size_t at = path.rfind(root);
        if (at != std::string::npos) {
            return path.substr(at + root.size());
        }
    }
    return "";
}

/// The name of a file without its folder and extension.
std::string aux_stem(std::string_view file) {
    const std::size_t slash = file.find_last_of("/\\");
    std::string_view stem = slash == std::string_view::npos ? file : file.substr(slash + 1);
    return std::string(stem.substr(0, stem.find('.')));
}

/// The name of the operator `op` ("operator+") of a function in `file`: the file's name, as a
/// set's plus.cpp, or a name for the operator in a file of several.
std::string aux_operator_name(std::string_view op, std::string_view file) {
    const std::string stem = aux_stem(file);
    if (stem != "operators" && stem != "basic" && stem.rfind("priv_", 0) != 0) {
        return stem;
    }
    for (const auto &[symbol, name] : kOperators) {
        if (op.substr(std::strlen("operator")) == symbol) {
            return std::string(name);
        }
    }
    return std::string(op);
}

/// The classes that a function of the qualified name `parts` is a member of, joined by '.' (C++
/// classes are capitalized); none for a backend, which implements an operation of Tensor.
std::string aux_classes(const std::vector<std::string> &parts, const std::string &path) {
    std::string classes;
    for (std::size_t k = 0; k + 1 < parts.size() && !path.starts_with("global/backend/"); ++k) {
        if (std::isupper(static_cast<unsigned char>(parts[k][0])) != 0) {
            classes += (classes.empty() ? "" : ".") + parts[k];
        }
    }
    return classes;
}

/// Whether a function is a helper: aux_ or priv_, of an anonymous namespace, detail or option (the
/// checks of options), of a private or binding file.
bool aux_helper(const std::vector<std::string> &parts, const std::string &path) {
    bool helper = parts.back().starts_with("aux_") || parts.back().starts_with("priv_");
    for (const std::string &part : parts) {
        for (const std::string_view namespace_ : {"@anonymous", "detail", "option"}) {
            helper = helper || part == namespace_;
        }
    }
    return helper || path.find("/private/") != std::string::npos ||
           path.starts_with("global/python/");
}

/// The function as a message names it: an operator by its file or a word, an _impl as the
/// operation it implements.
std::string aux_function(const std::string &last, std::string_view file) {
    std::string fn = last.starts_with("operator") ? aux_operator_name(last, file) : last;
    if (fn.ends_with("_impl")) {
        fn.resize(fn.size() - std::strlen("_impl"));
    }
    return fn;
}


// Calls -------------------------------------------------------------------------------------------

/// Whether the function of `name` ("Zonotope.check_x") checks inputs: check... or validate...
bool aux_checks(const std::string &name) {
    const std::string_view function = std::string_view(name).substr(name.rfind('.') + 1);
    return function.starts_with("check") || function.starts_with("validate");
}

/// The name of the public function of a call: the name given by hand, else the one of its place.
CallName aux_name(const Call &call) {
    if (call.name != nullptr) {
        return {call.name, false};
    }
    return call_name(call.where.function_name(), call.where.file_name());
}

/// The name of the outermost call from `innermost` outwards that is no helper (or, if not
/// `outermost`, the innermost one that is no check either); empty if there is none.
std::string aux_active(bool outermost, const Call *innermost) {
    std::string found;
    for (const Call *call = innermost; call != nullptr; call = call->caller) {
        CallName n = aux_name(*call);
        if (!n.helper && !n.name.empty() && (outermost || !aux_checks(n.name))) {
            found = std::move(n.name);
            if (!outermost) {
                break;
            }
        }
    }
    return found;
}

/// The names of the user's call `first` and the function `hint` that raises: both, or the hint
/// alone for ContSet.op handed over to the op of a class (the class says more).
CallNames aux_join(const std::string &first, const std::string &hint) {
    const std::size_t dot = hint.rfind('.');
    if (first.starts_with("ContSet.") && dot != std::string::npos &&
        first.substr(first.rfind('.')) == hint.substr(dot)) {
        return {hint, ""};
    }
    return {first, hint.empty() || hint == first ? "" : hint};
}

/// The symbols of the operators table with a word ("mtimes" is "*").
std::vector<std::string> aux_symbols(std::string_view word) {
    std::vector<std::string> out;
    for (const auto &[symbol, name] : kOperators) {
        if (name == word) {
            out.emplace_back(symbol);
        }
    }
    return out;
}

/// The outermost active call of the thread that is no helper; nullptr if none.
const Call *aux_outermost_call() {
    const Call *outermost = nullptr;
    for (const Call *call = calls().innermost; call != nullptr; call = call->caller) {
        const CallName n = aux_name(*call);
        outermost = n.helper || n.name.empty() ? outermost : call;
    }
    return outermost;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string folder_class(std::string_view file) {
    // 1. the path below the library's roots, without private/ and algorithms/
    std::string path =
        aux_replace(aux_replace(aux_library_path(file), "/private/", "/"), "/algorithms/", "/");
    // 2. a header named as a folder (include/cora/nn/train/options.h) is that folder
    std::string folder = path.substr(0, path.rfind('.'));
    // 3. the nearest folder of the list, going up
    while (!folder.empty()) {
        for (const auto &[listed, name] : kFolders) {
            if (listed == folder) {
                return std::string(name);
            }
        }
        const std::size_t slash = folder.rfind('/');
        folder = slash == std::string::npos ? "" : folder.substr(0, slash);
    }
    // 4. result
    return "";
}

std::vector<std::string> symbols_of_word(std::string_view word) {
    // 1. result: every symbol of the table with this word
    return aux_symbols(word);
}

CallName call_name(std::string_view function, std::string_view file) {
    // 1. the qualified name: namespaces, classes and the function
    const std::vector<std::string> parts = aux_parts(function);
    // 2. no name at all
    if (parts.empty()) {
        return {"", true};
    }
    // 3. the place in the library, the classes, the function, and whether it is a helper
    const std::string path = aux_library_path(file), classes = aux_classes(parts, path);
    const std::string fn = aux_function(parts.back(), file);
    const bool helper = aux_helper(parts, path);
    // 4. a constructor is its class; a member is class.function
    if (!classes.empty()) {
        return {classes == fn || classes.ends_with("." + fn) ? classes : classes + "." + fn,
                helper};
    }
    // 5. a free function is named after the class of its folder
    const std::string owner = folder_class(file);
    // 6. result
    return {owner.empty() ? fn : owner + "." + fn, helper};
}

CallNames call_names(const std::source_location &where) {
    // 1. the function that raises
    const CallName here = call_name(where.function_name(), where.file_name());
    // 2. if a helper or a check, the public function it works for: the innermost active one
    const std::string hint =
        here.helper || aux_checks(here.name) ? aux_active(false, calls().innermost) : here.name;
    // 3. the function the user called: the outermost active one, else the one that raises
    const std::string outermost = aux_active(true, calls().innermost);
    const std::string first =
        !outermost.empty() ? outermost : (hint.empty() && !here.helper ? here.name : hint);
    // 4. result: the user's call, and the one that raises as a hint
    return aux_join(first, hint);
}

CallNames active_call_names() {
    // 1. result: the names from the innermost call of this thread
    return call_names_from(calls().innermost);
}

CallNames call_names_from(const Call *innermost) {
    // 1. the outermost and the innermost public function from that call outwards
    const std::string outermost = aux_active(true, innermost), inner = aux_active(false, innermost);
    // 2. result
    return aux_join(outermost, inner);
}

std::string active_call_place() {
    // 1. the outermost public function of the thread
    const Call *outermost = aux_outermost_call();
    // 2. result: the file below the library's roots and the line of its guard
    return outermost == nullptr || outermost->name != nullptr
               ? ""
               : aux_library_path(outermost->where.file_name()) + ":" +
                     std::to_string(outermost->where.line());
}

std::string call_prefix(const std::source_location &where) {
    // 1. the names
    const CallNames names = call_names(where);
    // 2. result: "call (in inner)", the call alone, or nothing
    return names.inner_call.empty() ? names.call : names.call + " (in " + names.inner_call + ")";
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
