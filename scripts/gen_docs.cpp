// gen_docs - the documentation the library and the Python package carry, written from the headers
//
// The help of a class, method or function (cora.help in Python, help() in C++) and the docstrings
// of the Python bindings are the comments above the declarations in include/, never a second text.
// This program reads the headers with a small scanner of declarations (no libclang, no Python) and
// writes four files into the build directory. CMake runs it again when a header, a source file, a
// binding or an example changes (scripts/cmake/docs.cmake); a file whose text did not change is not
// written, so nothing recompiles for a change elsewhere in the code.
//
// A record is a documented class, constructor, method, property, operator or function, with the
// parts of its block as JSON for help_json, and for the MCP tool source its header, lines and
// implementing files. A docstring constant is docs::<Class>_<name>, with the parameter types
// appended for an overloaded name (docs::Zonotope_plus_Zonotope); a py::init or py::overload_cast
// that spells other types fails. The scanner reads a `///` block above a declaration, `///<` after
// it, and the first `//` block of src/.
//
// Syntax:
//           gen_docs <repository> <output directory>
//
// Inputs:
//           repository - the folder with include/, src/ and the Python bindings
//           output directory - where the four output files go
//
// Outputs:
//           global/doc_records.cpp, global/python/docstrings.{h,cpp}, documented_names.txt
//
// See also: scripts/cmake/docs.cmake, docs/CONTRIBUTING.md (Hover and help), src/global/doc_index.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       10-December-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's help reads the comments of the files.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace fs = std::filesystem;

namespace {

// A token of a header: identifier, number, literal or punctuation ("::", "->", "..." are one).
struct Token {
    char kind; // 'i' identifier, 'n' number, 's' literal, 'p' punctuation
    std::string text;
    int line;
};

// A header or source file as the scanner sees it.
struct Source {
    std::string rel;                   // the path from the repository, with /
    std::vector<std::string> lines;    // the lines, line k at lines[k - 1]
    std::vector<bool> comment_only;    // per line (index line - 1): nothing but a // comment
    std::vector<std::string> trailing; // per line: the ///< comment after code, else ""
    std::vector<Token> tokens;         // the code, without comments and preprocessor lines
};

// One declaration as the table of names keeps it.
struct Decl {
    std::string kind;   // the libclang cursor kind: CLASS_DECL, CXX_METHOD, FIELD_DECL, ...
    std::string name;   // qualified: Zonotope::plus, lean::Vertices
    std::string header; // the path from the repository
    std::string raw;    // the comment above the declaration, as written ("" if none)
    bool has_comment = false;
    std::vector<std::string> params; // the parameter types as written
    bool is_const = false;           // a member function declared const
    std::string bases;               // the base classes of a class, separated by commas
    int first = 0, last = 0; // the lines of the comment and the declaration (an inline body too)
};

// One record of the help.
struct Record {
    std::string qualified, name, parent, kind, module, group, bases, comment, block, marks,
        signature, json, header, sources;
    int first = 0, last = 0;
    std::size_t order =
        0; // the place in the table of names, which keeps the overloads of a name in header order
};

bool is_ident_start(char c) { return std::isalpha(static_cast<unsigned char>(c)) || c == '_'; }
bool is_ident_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

std::string read_file(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// The lines of a text, without the line breaks.
std::vector<std::string> split_lines(const std::string &text) {
    std::vector<std::string> out;
    std::string current;
    for (char c : text) {
        if (c == '\n') {
            if (!current.empty() && current.back() == '\r') {
                current.pop_back();
            }
            out.push_back(current);
            current.clear();
        } else {
            current += c;
        }
    }
    out.push_back(current);
    return out;
}

// The parts joined by a separator.
std::string join(const std::vector<std::string> &parts, const std::string &sep) {
    std::string out;
    for (std::size_t k = 0; k < parts.size(); ++k) {
        out += (k == 0 ? "" : sep) + parts[k];
    }
    return out;
}

// Whether a string begins with a prefix.
bool starts_with(const std::string &s, const std::string &prefix) {
    return s.compare(0, prefix.size(), prefix) == 0;
}

std::string replace_all(std::string s, const std::string &from, const std::string &to) {
    for (std::size_t at = s.find(from); at != std::string::npos;
         at = s.find(from, at + to.size())) {
        s.replace(at, from.size(), to);
    }
    return s;
}

// The namespaces that help names keep (lean.Zonotope, kleene.from_bool); a module's are left out.
const char *const kKeptNamespaces[] = {"lean", "mcp", "kleene", "four_valued"};

// A qualified name with the kept namespaces dotted: lean::Vertices -> lean.Vertices.
std::string dotted_namespaces(std::string s) {
    for (const std::string ns : kKeptNamespaces) {
        s = replace_all(s, ns + "::", ns + ".");
    }
    return s;
}

std::string strip(const std::string &s) {
    std::size_t a = 0;
    std::size_t b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    return s.substr(a, b - a);
}

// The tokens and the comment lines of a text.
Source lex(const std::string &rel, const std::string &text) {
    Source src;
    src.rel = rel;
    src.lines = split_lines(text);
    src.comment_only.assign(src.lines.size() + 1, false);
    src.trailing.assign(src.lines.size() + 1, "");
    int line = 1;
    bool code_on_line = false;
    std::size_t i = 0;
    const std::size_t n = text.size();
    auto add = [&](char kind, std::string t, int at) {
        src.tokens.push_back({kind, std::move(t), at});
    };
    // One pass over the characters; comments and preprocessor lines are skipped.
    while (i < n) {
        const char c = text[i];
        if (c == '\n') {
            ++line;
            code_on_line = false;
            ++i;
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            ++i;
        } else if (c == '#' && !code_on_line) {
            // a preprocessor line, with its continuation lines
            while (i < n && text[i] != '\n') {
                if (text[i] == '\\' && i + 1 < n && text[i + 1] == '\n') {
                    ++line;
                    ++i;
                }
                ++i;
            }
        } else if (text.compare(i, 2, "//") == 0) {
            // a // comment: only a ///< comment after code is kept
            const std::size_t end = std::min(text.find('\n', i), n);
            std::string comment = text.substr(i, end - i);
            if (!comment.empty() && comment.back() == '\r') {
                comment.pop_back();
            }
            if (!code_on_line) {
                src.comment_only[static_cast<std::size_t>(line) - 1] = true;
            } else if (starts_with(comment, "///<")) {
                src.trailing[static_cast<std::size_t>(line) - 1] = comment;
            }
            i = end;
        } else if (text.compare(i, 2, "/*") == 0) {
            // a block comment: only its line breaks are counted
            const std::size_t end = std::min(text.find("*/", i + 2), n);
            for (std::size_t k = i; k < end; ++k) {
                line += text[k] == '\n' ? 1 : 0;
            }
            i = std::min(end + 2, n);
        } else if (is_ident_start(c)) {
            std::size_t j = i;
            while (j < n && is_ident_char(text[j])) {
                ++j;
            }
            std::string word = text.substr(i, j - i);
            const bool raw =
                word == "R" || word == "u8R" || word == "LR" || word == "uR" || word == "UR";
            const bool prefix = raw || word == "L" || word == "u" || word == "U" || word == "u8";
            if (prefix && j < n && text[j] == '"') {
                i = j;
                // a raw string ends at )delimiter"; an ordinary one at the next unescaped quote
                std::size_t end;
                if (raw) {
                    const std::size_t open = text.find('(', i);
                    const std::string close = ")" + text.substr(i + 1, open - i - 1) + "\"";
                    end = text.find(close, open) + close.size();
                } else {
                    end = i + 1;
                    while (end < n && text[end] != '"') {
                        end += text[end] == '\\' ? 2U : 1U;
                    }
                    ++end;
                }
                // the lines that the literal spans
                const int at = line;
                for (std::size_t k = i; k < std::min(end, n); ++k) {
                    line += text[k] == '\n' ? 1 : 0;
                }
                add('s', "\"\"", at);
                i = std::min(end, n);
            } else {
                add('i', word, line);
                i = j;
            }
            code_on_line = true;
        } else if (std::isdigit(static_cast<unsigned char>(c)) ||
                   (c == '.' && i + 1 < n &&
                    std::isdigit(static_cast<unsigned char>(text[i + 1])))) {
            // a number with its suffix, exponent and digit separators
            std::size_t j = i + 1;
            while (j < n && (is_ident_char(text[j]) || text[j] == '.' ||
                             (text[j] == '\'' && j + 1 < n &&
                              std::isalnum(static_cast<unsigned char>(text[j + 1]))) ||
                             ((text[j] == '+' || text[j] == '-') &&
                              std::strchr("eEpP", text[j - 1]) != nullptr))) {
                ++j;
            }
            add('n', text.substr(i, j - i), line);
            i = j;
            code_on_line = true;
        } else if (c == '"' || c == '\'') {
            // a string or character literal ends at the next unescaped quote
            std::size_t end = i + 1;
            while (end < n && text[end] != c) {
                end += text[end] == '\\' ? 2U : 1U;
            }
            add('s', std::string(2, c), line);
            i = std::min(end + 1, n);
            code_on_line = true;
        } else {
            // a punctuation sign; "::", "->" and "..." are one token
            if (text.compare(i, 2, "::") == 0 || text.compare(i, 2, "->") == 0) {
                add('p', text.substr(i, 2), line);
                i += 2;
            } else if (text.compare(i, 3, "...") == 0) {
                add('p', "...", line);
                i += 3;
            } else {
                add('p', std::string(1, c), line);
                ++i;
            }
            code_on_line = true;
        }
    }
    return src;
}

// the declarations --------------------------------------------------------------------------------

// Where a declaration stands: a namespace, a class or an enum, and the names that its members get.
struct Scope {
    char kind;              // 'n' namespace, 'c' class, 'e' enum
    std::string class_name; // the simple name of the class, to find its constructors
    std::string container;  // the prefix of the container declarations (classes, enums) inside
    std::string member;     // the prefix of the other declarations inside
    bool is_public;         // the current access of a class
};

const std::set<std::string> kSpecifiers = {"inline",    "static",       "constexpr", "consteval",
                                           "constinit", "virtual",      "explicit",  "extern",
                                           "mutable",   "thread_local", "friend",    "typedef"};
const std::set<std::string> kBuiltinTypes = {"int",      "long",   "short",  "char",
                                             "unsigned", "signed", "double", "float",
                                             "bool",     "void",   "auto"};
const std::set<std::string> kNotAName = {"decltype", "alignas",       "noexcept", "requires",
                                         "sizeof",   "__attribute__", "if"};

// The scanner of one source: its declarations in order, as libclang walks them.
class Scanner {
  public:
    Scanner(const Source &source, std::vector<Decl> &out)
        : s_(source), t_(source.tokens), out_(out) {}

    // Scans the whole file.
    void run() {
        Scope top{'n', "", "", "", true};
        while (pos_ < t_.size()) {
            scan_scope(top);
            if (pos_ < t_.size()) {
                ++pos_; // an unmatched }
            }
        }
    }

  private:
    const Source &s_;
    const std::vector<Token> &t_;
    std::vector<Decl> &out_;
    std::size_t pos_ = 0;
    int body_end_ = 0; // the line of the closing brace of the last statement's body, 0 if none

    bool at(std::size_t k, const char *text) const {
        return k < t_.size() && t_[k].text == text && t_[k].kind != 's';
    }
    bool ident_at(std::size_t k) const { return k < t_.size() && t_[k].kind == 'i'; }

    // The index after the group that opens at k, counting the one kind of bracket.
    std::size_t skip_group(std::size_t k, const char *open, const char *close) const {
        int depth = 0;
        for (; k < t_.size(); ++k) {
            if (at(k, open)) {
                ++depth;
            } else if (at(k, close) && --depth == 0) {
                return k + 1;
            }
        }
        return k;
    }

    // The index after the template parameter list that opens at k.
    std::size_t skip_angle(std::size_t k) const {
        int depth = 0;
        for (; k < t_.size(); ++k) {
            if (at(k, "<")) {
                ++depth;
            } else if (at(k, ">")) {
                if (--depth == 0) {
                    return k + 1;
                }
            } else if (at(k, "(")) {
                k = skip_group(k, "(", ")") - 1;
            } else if (at(k, ";") || at(k, "{")) {
                return k;
            }
        }
        return k;
    }

    // The declarations of a scope, up to its closing }.
    void scan_scope(Scope &scope) {
        while (pos_ < t_.size() && !at(pos_, "}")) {
            scan_statement(scope);
        }
    }

    // The comment above the line, the way clang attaches it: the // lines directly above.
    std::string comment_above(int line) const {
        std::vector<std::string> rows;
        for (int k = line - 1; k >= 1 && s_.comment_only[static_cast<std::size_t>(k) - 1]; --k) {
            const std::string &row = s_.lines[static_cast<std::size_t>(k) - 1];
            if (starts_with(strip(row), "///<")) {
                break; // the continuation of a trailing comment of the declaration above
            }
            rows.push_back(row);
        }
        std::reverse(rows.begin(), rows.end());
        return join(rows, "\n");
    }

    void add(const std::string &kind, const std::string &name, int first_line, int last_line,
             const std::vector<std::string> &params = {}, const std::string &bases = "",
             bool is_const = false) {
        Decl d;
        d.kind = kind;
        d.name = name;
        d.header = s_.rel;
        // the lines of the declaration, through the body of an inline function
        d.first = first_line;
        d.last = std::max(last_line, body_end_ >= first_line ? body_end_ : 0);
        // a ///< comment after the declaration wins, with its continuation; else the one above
        if (last_line >= 1 && !s_.trailing[static_cast<std::size_t>(last_line) - 1].empty()) {
            d.raw = s_.trailing[static_cast<std::size_t>(last_line) - 1];
            for (std::size_t k = static_cast<std::size_t>(last_line);
                 k < s_.lines.size() && s_.comment_only[k] &&
                 starts_with(strip(s_.lines[k]), "///<");
                 ++k) {
                d.raw += "\n" + s_.lines[k];
                d.last = std::max(d.last, static_cast<int>(k) + 1);
            }
        } else {
            d.raw = comment_above(first_line);
            d.first -= d.raw.empty()
                           ? 0
                           : static_cast<int>(std::count(d.raw.begin(), d.raw.end(), '\n')) + 1;
        }
        d.has_comment = !d.raw.empty();
        d.params = params;
        d.is_const = is_const;
        d.bases = bases;
        out_.push_back(std::move(d));
    }

    struct Statement {
        std::size_t begin = 0, end = 0; // the tokens, end at the terminator or the brace
        char how = ';'; // ';' ended by a semicolon, '{' at the brace of a scope, 'b' with a body,
                        // 'e' unended
    };

    // The tokens of one statement and how it ended; the pointer stands after it.
    Statement read_statement() {
        Statement st;
        st.begin = pos_;
        body_end_ = 0;
        int paren = 0;
        int angle = 0;
        bool seen_paren = false;
        bool init_list = false;
        const std::string &first = t_[pos_].text;
        // a statement that opens a scope (class, enum, namespace) ends at its brace
        const bool scope_like = first == "class" || first == "struct" || first == "union" ||
                                first == "enum" || first == "namespace" ||
                                (first == "inline" && at(pos_ + 1, "namespace"));
        const bool concept_like = first == "concept";
        // walk the tokens up to the end of the statement
        for (; pos_ < t_.size(); ++pos_) {
            const Token &tk = t_[pos_];
            if (tk.kind != 'p') {
                continue;
            }
            const std::string &x = tk.text;
            // round and square brackets nest; angle brackets count only after a name
            if (x == "(" || x == "[") {
                seen_paren = seen_paren || (x == "(" && paren == 0 && angle == 0);
                ++paren;
            } else if (x == ")" || x == "]") {
                paren = std::max(0, paren - 1);
            } else if (paren == 0 && x == "<" && pos_ > st.begin && ident_at(pos_ - 1) &&
                       t_[pos_ - 1].text != "operator") {
                ++angle;
            } else if (paren == 0 && x == ">" && angle > 0) {
                --angle;
                // a semicolon ends the statement, a closing brace ends the scope
            } else if (x == ";" && paren == 0) {
                st.end = pos_++;
                st.how = ';';
                return st;
            } else if (x == "}" && paren == 0) {
                st.end = pos_;
                st.how = 'e';
                return st;
                // a colon after a function head starts an initializer list
            } else if (x == ":" && paren == 0 && angle == 0 && seen_paren && !scope_like) {
                init_list = true;
            } else if (x == "{") {
                if (paren > 0 || concept_like) {
                    pos_ = skip_group(pos_, "{", "}") - 1;
                    continue;
                }
                if (scope_like) {
                    st.end = pos_;
                    st.how = '{';
                    return st;
                }
                // a brace after =, a name or in an initializer list opens an initializer
                const Token &prev = t_[pos_ - 1];
                const bool initializer = prev.text == "=" || (!seen_paren && prev.kind == 'i') ||
                                         (init_list && prev.kind == 'i' && prev.text != "const" &&
                                          prev.text != "noexcept");
                if (initializer) {
                    pos_ = skip_group(pos_, "{", "}") - 1;
                    continue;
                }
                // else the brace opens the body of a function, which is skipped
                st.end = pos_;
                pos_ = skip_group(pos_, "{", "}");
                body_end_ = t_[std::min(pos_, t_.size()) - 1].line;
                st.how = 'b';
                return st;
            }
        }
        st.end = pos_;
        st.how = 'e';
        return st;
    }

    // One statement of a scope: an access label, namespace, class, enum or other declaration.
    void scan_statement(Scope &scope) {
        if (scope.kind == 'c' && ident_at(pos_) && at(pos_ + 1, ":") &&
            (t_[pos_].text == "public" || t_[pos_].text == "private" ||
             t_[pos_].text == "protected")) {
            scope.is_public = t_[pos_].text == "public";
            pos_ += 2;
            return;
        }
        if (at(pos_, ";")) {
            ++pos_;
            return;
        }
        if (scope.kind == 'e') {
            scan_enumerator(scope);
            return;
        }
        const int first_line = t_[pos_].line;
        // template <...>, then the declaration
        bool templated = false;
        bool explicit_specialization = false;
        while (ident_at(pos_) && t_[pos_].text == "template") {
            if (!at(pos_ + 1, "<")) {
                skip_to_semicolon();
                return;
            }
            const std::size_t after = skip_angle(pos_ + 1);
            explicit_specialization = after == pos_ + 3;
            templated = true;
            pos_ = after;
        }
        // attributes [[...]] are skipped
        while (at(pos_, "[") && at(pos_ + 1, "[")) {
            pos_ = skip_group(pos_, "[", "]");
        }
        if (pos_ >= t_.size() || at(pos_, "}")) {
            return;
        }
        // the statement itself: a scope, a concept, a using declaration or another declaration
        const Statement st = read_statement();
        const std::string &head = t_[st.begin].text;
        if (st.how == '{') {
            scan_container(scope, st, first_line, templated, explicit_specialization);
        } else if (head == "concept" && ident_at(st.begin + 1)) {
            add("CONCEPT_DECL", scope.member + t_[st.begin + 1].text, first_line, last_line(st));
        } else if (head == "using") {
            scan_alias(scope, st, first_line, templated);
        } else if (head == "TORCH_MODULE" && st.end == st.begin + 4 && at(st.begin + 1, "(") &&
                   ident_at(st.begin + 2)) {
            // TORCH_MODULE(Name); declares the class Name (a torch module holder)
            if (scope.kind != 'c' || scope.is_public) {
                add("CLASS_DECL", scope.container + t_[st.begin + 2].text, first_line,
                    last_line(st));
            }
        } else if (head == "class" || head == "struct" || head == "union" || head == "enum") {
            // a forward declaration (class X;) has no declaration, unless it is a class template
            if (templated && !specialization_after_template(st) && st.end == st.begin + 2 &&
                ident_at(st.begin + 1) && (scope.kind != 'c' || scope.is_public)) {
                add("CLASS_TEMPLATE", scope.container + t_[st.begin + 1].text, first_line,
                    last_line(st));
            }
            return;
        } else if (head != "static_assert" && head != "friend" && head != "typedef" &&
                   st.end > st.begin) {
            scan_declarator(scope, st, first_line, templated);
        }
    }

    // Whether the template header just read was template <> (an explicit specialization).
    bool specialization_after_template(const Statement &st) const {
        return st.begin >= 3 && at(st.begin - 1, ">") && at(st.begin - 2, "<") &&
               ident_at(st.begin - 3) && t_[st.begin - 3].text == "template";
    }

    int last_line(const Statement &st) const {
        const std::size_t k = std::min(st.end, t_.size() - 1);
        return t_[k].line;
    }

    void skip_to_semicolon() {
        while (pos_ < t_.size() && !at(pos_, ";")) {
            if (at(pos_, "{")) {
                pos_ = skip_group(pos_, "{", "}");
            } else {
                ++pos_;
            }
        }
        ++pos_;
    }

    // using Name = type;
    void scan_alias(const Scope &scope, const Statement &st, int first_line, bool templated) {
        for (std::size_t k = st.begin + 1; k + 1 < st.end; ++k) {
            if (at(k + 1, "=") && ident_at(k)) {
                if (scope.kind == 'c' && !scope.is_public) {
                    return;
                }
                add(templated ? "TYPE_ALIAS_TEMPLATE_DECL" : "TYPE_ALIAS_DECL",
                    scope.member + t_[k].text, first_line, last_line(st));
                return;
            }
            if (at(k, "=")) {
                return;
            }
        }
    }

    // enum constants: Name [= value] , ...
    void scan_enumerator(Scope &scope) {
        const int line = t_[pos_].line;
        if (ident_at(pos_)) {
            add("ENUM_CONSTANT_DECL", scope.member + t_[pos_].text, line, line);
        }
        int depth = 0;
        for (; pos_ < t_.size(); ++pos_) {
            if (at(pos_, "(") || at(pos_, "{") || at(pos_, "[")) {
                ++depth;
            } else if (at(pos_, ")") || at(pos_, "]") || (at(pos_, "}") && depth > 0)) {
                --depth;
            } else if (depth == 0 && (at(pos_, ",") || at(pos_, "}"))) {
                break;
            }
        }
        if (at(pos_, ",")) {
            ++pos_;
        }
    }

    // A namespace, class, struct, union or enum with its body.
    void scan_container(Scope &scope, const Statement &st, int first_line, bool templated,
                        bool specialization) {
        const std::string &key = t_[st.begin].text == "inline" ? "namespace" : t_[st.begin].text;
        std::size_t k = st.begin + (t_[st.begin].text == "inline" ? 2 : 1);
        if (key == "namespace") {
            std::string last;
            for (; k < st.end; ++k) {
                if (ident_at(k)) {
                    last = t_[k].text;
                }
            }
            const bool kept = std::find(std::begin(kKeptNamespaces), std::end(kKeptNamespaces),
                                        last) != std::end(kKeptNamespaces);
            // mcp's and the truth values' functions keep it; the oracle's are bare, as bound
            const bool keeps_functions = last == "mcp" || last == "kleene" || last == "four_valued";
            Scope inner{'n', "", kept ? last + "::" : "", keeps_functions ? last + "::" : "", true};
            pos_ = st.end + 1;
            scan_scope(inner);
            ++pos_; // the }
            return;
        }
        // class, struct, union, enum [class|struct] [attributes] Name [final] [: bases] {
        const bool is_enum = key == "enum";
        if (is_enum && (at(k, "class") || at(k, "struct"))) {
            ++k;
        }
        while (at(k, "[") && at(k + 1, "[")) {
            k = skip_group(k, "[", "]");
        }
        std::string name;
        if (ident_at(k) && t_[k].text != "final") {
            name = t_[k].text;
            ++k;
            while (at(k, "::") && ident_at(k + 1)) {
                name = t_[k + 1].text;
                k += 2;
            }
        }
        const bool partial = at(k, "<") && !specialization;
        // the bases follow a single colon
        std::string bases;
        std::size_t colon = k;
        while (colon < st.end && !at(colon, ":")) {
            ++colon;
        }
        if (colon < st.end && !is_enum) {
            bases = base_names(colon + 1, st.end);
        }
        // the members of a private section are not documented
        const bool visible = scope.kind != 'c' || scope.is_public;
        if (name.empty() || partial || !visible) {
            pos_ = skip_group(st.end, "{", "}");
            skip_to_semicolon_if_declarator();
            return;
        }
        // the kind of the declaration
        std::string kind = key == "class"    ? "CLASS_DECL"
                           : key == "struct" ? "STRUCT_DECL"
                           : key == "union"  ? "UNION_DECL"
                                             : "ENUM_DECL";
        if (templated && !specialization && !is_enum) {
            kind = "CLASS_TEMPLATE";
        }
        // the class is recorded, then its members are scanned
        const std::string qualified = scope.container + name;
        add(kind, qualified, first_line, t_[st.end].line, {}, bases);
        const std::string inside = qualified + "::";
        Scope inner{is_enum ? 'e' : 'c', name, inside, inside, key != "class"};
        pos_ = st.end + 1;
        scan_scope(inner);
        ++pos_; // the }
        skip_to_semicolon_if_declarator();
    }

    // After the } of a class or enum: the declarators of an object, up to the semicolon.
    void skip_to_semicolon_if_declarator() {
        while (pos_ < t_.size() && !at(pos_, ";") && !at(pos_, "}")) {
            pos_ = at(pos_, "{") ? skip_group(pos_, "{", "}") : pos_ + 1;
        }
        if (at(pos_, ";")) {
            ++pos_;
        }
    }

    // The base classes between the colon and the brace, the names without qualifiers and arguments.
    std::string base_names(std::size_t from, std::size_t to) const {
        std::vector<std::string> names;
        std::string current;
        int angle = 0;
        for (std::size_t k = from; k < to; ++k) {
            const Token &tk = t_[k];
            if (tk.text == "<") {
                ++angle;
            } else if (tk.text == ">") {
                --angle;
            } else if (tk.text == "," && angle == 0) {
                names.push_back(current);
                current.clear();
            } else if (angle == 0 && tk.kind == 'i' && tk.text != "public" &&
                       tk.text != "protected" && tk.text != "private" && tk.text != "virtual") {
                current = tk.text; // the last identifier: the name without its qualifiers
            }
        }
        names.push_back(current);
        std::string out;
        for (const std::string &name : names) {
            if (!name.empty()) {
                out += (out.empty() ? "" : ",") + name;
            }
        }
        return out;
    }

    // A function, a variable or a data member.
    void scan_declarator(const Scope &scope, const Statement &st, int first_line, bool templated) {
        std::size_t k = st.begin;
        bool is_static = false;
        while (k < st.end &&
               (kSpecifiers.count(t_[k].text) != 0 || (at(k, "[") && at(k + 1, "[")))) {
            if (at(k, "[")) {
                k = skip_group(k, "[", "]");
                continue;
            }
            is_static = is_static || t_[k].text == "static";
            if (t_[k].text == "friend" || t_[k].text == "typedef") {
                return;
            }
            ++k;
        }
        const bool visible = scope.kind != 'c' || scope.is_public;
        // the function name: the identifier before the first ( outside <> and (), or an operator
        std::string name;
        std::size_t open = 0;
        bool qualified_out_of_line = false;
        int angle = 0;
        for (std::size_t i = k; i < st.end; ++i) {
            // an operator is named as spelled, e.g. operator+ or operator()
            if (ident_at(i) && t_[i].text == "operator") {
                std::size_t j = i + 1;
                if (at(j, "(") && at(j + 1, ")")) {
                    name = "operator()";
                    open = j + 2;
                } else {
                    std::string spelled;
                    for (; j < st.end && !at(j, "("); ++j) {
                        const bool word = t_[j].kind == 'i';
                        spelled +=
                            (word && !spelled.empty() && is_ident_char(spelled.back()) ? " " : "") +
                            t_[j].text;
                    }
                    name = "operator" +
                           (!spelled.empty() && is_ident_start(spelled[0]) ? " " : std::string()) +
                           spelled;
                    open = j;
                }
                qualified_out_of_line = i >= 2 && at(i - 1, "::");
                break;
            }
            // the angle brackets of a template argument list
            if (at(i, "<") && i > k && ident_at(i - 1)) {
                ++angle;
            } else if (at(i, ">") && angle > 0) {
                --angle;
            } else if (at(i, "=") && angle == 0) {
                break;
            } else if (at(i, "(") && angle == 0) {
                if (i > k && ident_at(i - 1) && kNotAName.count(t_[i - 1].text) == 0) {
                    name = (i >= 2 && at(i - 2, "~")) ? "~" + t_[i - 1].text : t_[i - 1].text;
                    qualified_out_of_line = i >= 3 && at(i - 2, "::");
                    open = i;
                    break;
                }
                i = skip_group(i, "(", ")") - 1;
            }
        }
        if (!name.empty()) {
            if (starts_with(name, "~") || !visible) {
                return;
            }
            scan_function(scope, st, first_line, templated, name, open, qualified_out_of_line);
            return;
        }
        // variables or data members: in each declarator the last identifier before =, {, [ or :
        if (!visible) {
            return;
        }
        std::vector<std::string> names;
        std::string var;
        angle = 0;
        int depth = 0;
        bool skipping = false; // inside an initializer, up to the next comma
        for (std::size_t i = k; i < st.end; ++i) {
            // brackets nest; the initializer of a declarator is skipped
            if (at(i, "(") || at(i, "{") || at(i, "[")) {
                depth += 1;
                skipping = skipping || at(i, "{") || at(i, "[");
            } else if (at(i, ")") || at(i, "}") || at(i, "]")) {
                depth -= 1;
            } else if (at(i, "<") && i > k && ident_at(i - 1)) {
                ++angle;
            } else if (at(i, ">") && angle > 0) {
                --angle;
            } else if (depth == 0 && angle == 0 && at(i, ",")) {
                // a comma ends a declarator
                if (!var.empty()) {
                    names.push_back(var);
                }
                var.clear();
                skipping = false;
            } else if (depth == 0 && angle == 0 && (at(i, "=") || at(i, ":"))) {
                skipping = true;
            } else if (depth == 0 && angle == 0 && !skipping && ident_at(i)) {
                var = t_[i].text;
            }
        }
        if (!var.empty()) {
            names.push_back(var);
        }
        for (const std::string &v : names) {
            if (kBuiltinTypes.count(v) == 0 && v != "const") {
                add(scope.kind == 'c' && !is_static ? "FIELD_DECL" : "VAR_DECL", scope.member + v,
                    first_line, last_line(st));
            }
        }
    }

    // A function declared at `open`, the ( of its parameters.
    void scan_function(const Scope &scope, const Statement &st, int first_line, bool templated,
                       const std::string &name, std::size_t open, bool out_of_line) {
        const std::size_t close = skip_group(open, "(", ")") - 1;
        std::string kind;
        if (starts_with(name, "operator ") && !templated) {
            kind = "CONVERSION_FUNCTION";
        } else if (templated) {
            kind = "FUNCTION_TEMPLATE";
        } else if (scope.kind == 'c' && name == scope.class_name) {
            kind = "CONSTRUCTOR";
        } else if (scope.kind == 'c' || out_of_line) {
            kind = "CXX_METHOD";
        } else {
            kind = "FUNCTION_DECL";
        }
        const bool is_const = close + 1 < s_.tokens.size() && s_.tokens[close + 1].text == "const";
        add(kind, scope.member + name, first_line, last_line(st), parameters(open + 1, close), "",
            is_const);
    }

    // The parameter types between the parentheses, as written.
    std::vector<std::string> parameters(std::size_t from, std::size_t to) const {
        std::vector<std::string> out;
        std::size_t begin = from;
        int depth = 0;
        int angle = 0;
        auto flush = [&](std::size_t end) {
            if (end > begin) {
                std::string type = parameter_type(begin, end);
                if (!type.empty()) {
                    out.push_back(type);
                }
            }
            begin = end + 1;
        };
        // a comma outside all brackets ends a parameter
        for (std::size_t k = from; k < to; ++k) {
            if (at(k, "(") || at(k, "[") || at(k, "{")) {
                ++depth;
            } else if (at(k, ")") || at(k, "]") || at(k, "}")) {
                --depth;
            } else if (at(k, "<") && k > from && ident_at(k - 1)) {
                ++angle;
            } else if (at(k, ">") && angle > 0) {
                --angle;
            } else if (at(k, ",") && depth == 0 && angle == 0) {
                flush(k);
            }
        }
        flush(to);
        return out;
    }

    // The type of one parameter: the tokens without the default value and the name.
    std::string parameter_type(std::size_t begin, std::size_t end) const {
        int depth = 0;
        int angle = 0;
        for (std::size_t k = begin; k < end; ++k) {
            if (at(k, "(") || at(k, "[") || at(k, "{")) {
                ++depth;
            } else if (at(k, ")") || at(k, "]") || at(k, "}")) {
                --depth;
            } else if (at(k, "<") && k > begin && ident_at(k - 1)) {
                ++angle;
            } else if (at(k, ">") && angle > 0) {
                --angle;
            } else if (at(k, "=") && depth == 0 && angle == 0) {
                end = k;
                break;
            }
        }
        std::vector<std::string> words;
        for (std::size_t k = begin; k < end; ++k) {
            words.push_back(t_[k].text);
        }
        if (words.empty() || (words.size() == 1 && (words[0] == "void" || words[0] == "..."))) {
            return "";
        }
        // the name: a last identifier that is not part of the type
        const std::string &last = words.back();
        const bool named = words.size() >= 2 && ident_at(end - 1) &&
                           kBuiltinTypes.count(last) == 0 && last != "const" &&
                           words[words.size() - 2] != "::";
        if (named) {
            words.pop_back();
        }
        return spell(words);
    }

    // The tokens of a type as a compiler prints it: "const Tensor &", "std::vector<int>".
    static std::string spell(const std::vector<std::string> &words) {
        std::string out;
        for (const std::string &w : words) {
            if (!out.empty()) {
                const char last = out.back();
                const bool tight =
                    w == "::" || w == "," || w == ">" || w == ")" || w == "]" || w == "..." ||
                    w == "[" || w == "<" ||
                    (w == "(" &&
                     (last == '<' ||
                      (out.size() >= 8 && out.compare(out.size() - 8, 8, "decltype") == 0))) ||
                    last == ':' || last == '<' || last == '(' || last == '[' ||
                    ((w == "&" || w == "*") && (last == '&' || last == '*')) ||
                    (last == '*' && w == "const");
                out += tight ? "" : " ";
            }
            out += w;
        }
        return out;
    }
};

// the table of names ------------------------------------------------------------------------------

// Every declaration of the headers by qualified name, in the order of first appearance.
struct Table {
    std::vector<std::string> order;
    std::unordered_map<std::string, std::vector<Decl>> names;
};

std::string last_part(const std::string &qualified) {
    const std::size_t at = qualified.rfind("::");
    return at == std::string::npos ? qualified : qualified.substr(at + 2);
}

// The text of a raw comment as a docstring: signs removed, paragraph lines joined by a space.
std::string clean(const std::string &raw) {
    std::vector<std::string> rows;
    for (std::string row : split_lines(strip(raw))) {
        std::size_t a = 0;
        while (a < row.size() && std::isspace(static_cast<unsigned char>(row[a]))) {
            ++a;
        }
        // strip the comment sign and one space
        for (const char *sign : {"///<", "//!<", "///", "//!", "//", "/**<", "/**", "*/", "*"}) {
            if (row.compare(a, std::char_traits<char>::length(sign), sign) == 0) {
                a += std::char_traits<char>::length(sign);
                if (a < row.size() && std::isspace(static_cast<unsigned char>(row[a]))) {
                    ++a;
                }
                break;
            }
        }
        // strip the trailing white space; a NOLINT line is dropped
        row = row.substr(std::min(a, row.size()));
        while (!row.empty() && std::isspace(static_cast<unsigned char>(row.back()))) {
            row.pop_back();
        }
        if (!starts_with(row, "NOLINT")) {
            rows.push_back(row);
        }
    }
    // join the lines of a paragraph by a space
    std::vector<std::string> paragraphs;
    std::string current;
    for (const std::string &row : rows) {
        if (!strip(row).empty()) {
            current += (current.empty() ? "" : " ") + strip(row);
        } else if (!current.empty()) {
            paragraphs.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) {
        paragraphs.push_back(current);
    }
    std::string out;
    for (const std::string &p : paragraphs) {
        out += (out.empty() ? "" : "\n\n") + p;
    }
    return out;
}

// A parameter type as the help shows it: without const and without cora:: prefixes.
std::string simple_type(const std::string &type) {
    static const std::regex noise(R"(\bconst\s+|\bcora::(\w+::)*)");
    static const std::regex trailing_ref(R"(\s*&$)");
    return strip(std::regex_replace(std::regex_replace(type, noise, ""), trailing_ref, ""));
}

// The parameter types of a key: without const, & and namespaces, joined by _ ("none" if empty).
std::string signature_key(const std::vector<std::string> &params) {
    static const std::regex namespaces(R"(\b\w+::)");
    static const std::regex separators(R"([^A-Za-z0-9]+)");
    std::vector<std::string> parts;
    for (const std::string &p : params) {
        const std::string t = std::regex_replace(simple_type(p), namespaces, "");
        parts.push_back(replace_all(strip(std::regex_replace(t, separators, " ")), " ", ""));
    }
    return parts.empty() ? "none" : join(parts, "_");
}

// The key of a declaration: Zonotope_plus, Zonotope_plus_Zonotope if overloaded, _const for a twin.
std::string key_of(const std::string &name, const Decl &d, const std::vector<Decl> &group) {
    const std::string base = replace_all(name, "::", "_");
    if (group.size() < 2) {
        return base;
    }
    const std::string sig = signature_key(d.params);
    const bool twin = std::any_of(group.begin(), group.end(), [&](const Decl &other) {
        return !other.is_const && signature_key(other.params) == sig;
    });
    return base + "_" + sig + (d.is_const && twin ? "_const" : "");
}

// ---------------------------------------- the records ----------------------------------------

struct Module {
    const char *prefix;
    const char *module;
};
// the module of a file by the prefix of its path
const Module kModules[] = {{"sets/", "sets"},
                           {"matrix_set/", "sets"},
                           {"dynamics/", "dynamics"},
                           {"nn/rl/", "nn.rl"},
                           {"nn/", "nn"},
                           {"specification/", "specification"},
                           {"global/plot/", "plotting"},
                           {"global/expr/", "tensor"},
                           {"global/oracle/", "lean"},
                           {"global/mcp", "mcp"},
                           {"", "cora"}};
// the group of an operation by the prefix of its path
const Module kGroups[] = {
    {"dynamics/linear_sys_dt", "discrete time"}, {"dynamics/nonlinear_sys_dt", "discrete time"},
    {"dynamics/linear_arx", "discrete time"},    {"dynamics/nonlinear_arx", "discrete time"},
    {"dynamics/hybrid_automaton", "hybrid"},     {"dynamics/neur_net_contr_sys", "controlled"},
    {"dynamics/linear_sys/", "continuous"},      {"dynamics/nonlinear_sys/", "continuous"},
    {"dynamics/lin_param_sys", "continuous"},    {"dynamics/nonlin_das_sys", "continuous"}};

// The record kind of a declaration kind, "" for a kind the help does not show.
std::string record_kind(const std::string &kind) {
    // the record kind of a declaration kind
    if (kind == "CLASS_DECL" || kind == "STRUCT_DECL" || kind == "CLASS_TEMPLATE" ||
        kind == "ENUM_DECL") {
        return "class";
    }
    if (kind == "CONSTRUCTOR") {
        return "constructor";
    }
    if (kind == "CXX_METHOD" || kind == "FUNCTION_TEMPLATE") {
        return "method";
    }
    if (kind == "FIELD_DECL") {
        return "property";
    }
    if (kind == "FUNCTION_DECL") {
        return "function";
    }
    return "";
}

// The pieces of a string between the separators.
std::vector<std::string> split_on(const std::string &s, const std::string &sep) {
    std::vector<std::string> out;
    std::size_t from = 0;
    for (std::size_t at = s.find(sep); at != std::string::npos; at = s.find(sep, from)) {
        out.push_back(s.substr(from, at - from));
        from = at + sep.size();
    }
    out.push_back(s.substr(from));
    return out;
}


// ------------------------------------ the records as data ------------------------------------

// A string as a JSON string literal: ", \ and the control characters escaped, UTF-8 as it is.
std::string json_string(const std::string &s) {
    std::string out = "\"";
    for (const char c : s) {
        const auto u = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') {
            out += std::string("\\") + c;
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\t') {
            out += "\\t";
        } else if (u < 0x20) {
            char buffer[8];
            std::snprintf(buffer, sizeof buffer, "\\u%04x", static_cast<unsigned>(u));
            out += buffer;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

// The strings as a JSON array.
std::string json_strings(const std::vector<std::string> &items) {
    std::vector<std::string> quoted;
    quoted.reserve(items.size());
    for (const std::string &item : items) {
        quoted.push_back(json_string(item));
    }
    return "[" + join(quoted, ",") + "]";
}

// The members "key":value as a JSON object, those whose value is "" left out.
std::string json_object(const std::vector<std::pair<std::string, std::string>> &members) {
    std::vector<std::string> parts;
    for (const auto &[key, value] : members) {
        if (!value.empty()) {
            parts.push_back(json_string(key) + ":" + value);
        }
    }
    return "{" + join(parts, ",") + "}";
}

// The number of spaces a line starts with.
std::size_t indent_of(const std::string &line) {
    const std::size_t at = line.find_first_not_of(' ');
    return at == std::string::npos ? line.size() : at;
}

// The label of a section line ("Syntax", "See also": capital, letters and spaces, colon), or "".
std::string label_of(const std::string &line) {
    const std::size_t colon = line.find(':');
    if (line.empty() || !std::isupper(static_cast<unsigned char>(line[0])) ||
        colon == std::string::npos) {
        return "";
    }
    const std::string head = line.substr(0, colon);
    const bool words =
        head.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ") ==
        std::string::npos;
    return words ? head : "";
}

// The sections of a block: the label, then the lines up to the next label or the end.
std::vector<std::pair<std::string, std::vector<std::string>>>
block_sections(const std::vector<std::string> &lines) {
    static const std::set<std::string> known = {"Syntax",   "Inputs",    "Outputs",
                                                "See also", "Guarantee", "References"};
    std::vector<std::pair<std::string, std::vector<std::string>>> out;
    for (std::size_t k = 1; k < lines.size(); ++k) {
        const std::string label = label_of(lines[k]);
        if (known.count(label) != 0) {
            out.push_back({label, {strip(lines[k].substr(lines[k].find(':') + 1))}});
        } else if (!out.empty()) {
            out.back().second.push_back(lines[k]);
        }
    }
    return out;
}

// One value of an input: the value, whether it is the default, what it does.
struct Value {
    std::string value, text;
    bool is_default = false;
};

// One entry of Inputs or Outputs, or a field of one: its name, its text, its values and fields.
struct Entry {
    std::string name, text;
    std::vector<Value> values;
    std::vector<Entry> fields;
};

// The values of a value line (`"a", "b" (default)   text`, `alg::Standard   text`), or none.
std::vector<Value> value_line(const std::string &text) {
    std::vector<std::string> names;
    std::size_t at = 0;
    if (text[0] == '"') {
        // the quoted values, separated by commas
        while (at < text.size() && text[at] == '"') {
            const std::size_t close = text.find('"', at + 1);
            if (close == std::string::npos) {
                break;
            }
            names.push_back(text.substr(at + 1, close - at - 1));
            at = text.find_first_not_of(", ", close + 1);
            at = at == std::string::npos ? text.size() : at;
        }
    } else {
        // one word, then (default) or two spaces
        const std::size_t end = text.find(' ');
        const bool marked = end != std::string::npos && text.compare(end, 10, " (default)") == 0;
        const std::size_t after = marked ? end + 10 : end;
        if (end == std::string::npos || text.compare(after, 2, "  ") != 0) {
            return {};
        }
        names.push_back(text.substr(0, end));
        at = end;
    }
    std::string rest = strip(text.substr(at));
    const bool is_default = starts_with(rest, "(default)");
    rest = strip(is_default ? rest.substr(9) : rest);
    std::vector<Value> out;
    out.reserve(names.size());
    for (const std::string &name : names) {
        out.push_back({name, rest, is_default});
    }
    return out;
}

// An entry as JSON.
std::string entry_json(const Entry &e) {
    std::vector<std::string> values, fields;
    for (const Value &v : e.values) {
        values.push_back(json_object({{"value", json_string(v.value)},
                                      {"default", v.is_default ? "true" : ""},
                                      {"text", v.text.empty() ? "" : json_string(v.text)}}));
    }
    for (const Entry &f : e.fields) {
        fields.push_back(entry_json(f));
    }
    const bool optional = e.text.find("optional") != std::string::npos;
    return json_object({{"name", json_string(e.name)},
                        {"text", json_string(e.text)},
                        {"optional", optional ? "true" : ""},
                        {"values", values.empty() ? "" : "[" + join(values, ",") + "]"},
                        {"fields", fields.empty() ? "" : "[" + join(fields, ",") + "]"}});
}

// The entries `name - text` of Inputs or Outputs, with the deeper lines: text, values, fields.
std::string entries_json(const std::vector<std::string> &lines) {
    std::vector<Entry> entries;
    std::size_t base = std::string::npos;
    for (const std::string &line : lines) {
        if (!strip(line).empty()) {
            base = std::min(base, indent_of(line));
        }
    }
    static const std::regex field(R"(^[A-Za-z_]\w* - \S.*$)");
    std::string *last = nullptr; // the text that a continuation line extends
    std::size_t last_values = 0; // the values the last value line added
    for (const std::string &line : lines) {
        const std::string text = strip(line);
        if (text.empty()) {
            continue;
        }
        const std::size_t dash = text.find(" - ");
        if (indent_of(line) == base || entries.empty()) {
            // a new entry
            entries.push_back({dash == std::string::npos ? text : text.substr(0, dash),
                               dash == std::string::npos ? "" : text.substr(dash + 3),
                               {},
                               {}});
            last = &entries.back().text;
            last_values = 0;
            continue;
        }
        Entry &e = entries.back();
        std::vector<Value> values = value_line(text);
        if (!values.empty()) {
            // a value line: one or more values that share their text
            last_values = values.size();
            e.values.insert(e.values.end(), values.begin(), values.end());
            last = nullptr;
        } else if (std::regex_match(text, field)) {
            e.fields.push_back({text.substr(0, dash), text.substr(dash + 3), {}, {}});
            last = &e.fields.back().text;
            last_values = 0;
        } else if (last_values > 0) {
            // the text of the last value line goes on
            for (std::size_t k = e.values.size() - last_values; k < e.values.size(); ++k) {
                e.values[k].text += " " + text;
            }
        } else if (last != nullptr) {
            *last += " " + text;
        }
    }
    std::vector<std::string> out;
    out.reserve(entries.size());
    for (const Entry &e : entries) {
        out.push_back(entry_json(e));
    }
    return "[" + join(out, ",") + "]";
}

// The calls of Syntax, a call continued on deeper lines joined into one.
std::vector<std::string> syntax_calls(const std::vector<std::string> &lines) {
    std::vector<std::string> out;
    std::size_t base = std::string::npos;
    for (const std::string &line : lines) {
        if (!strip(line).empty()) {
            base = std::min(base, indent_of(line));
        }
    }
    for (const std::string &line : lines) {
        if (strip(line).empty()) {
            continue;
        }
        if (indent_of(line) > base && !out.empty()) {
            out.back() += " " + strip(line);
        } else {
            out.push_back(strip(line));
        }
    }
    return out;
}

// The numbered entries of References, each with its continuation lines.
std::vector<std::string> reference_entries(const std::vector<std::string> &lines) {
    std::vector<std::string> out;
    for (const std::string &line : lines) {
        const std::string text = strip(line);
        if (text.empty()) {
            continue;
        }
        if (text[0] == '[' || out.empty()) {
            out.push_back(text);
        } else {
            out.back() += " " + text;
        }
    }
    return out;
}

// The paragraphs of the description: the lines between the first line and the first section.
std::string description_of(const std::vector<std::string> &lines) {
    std::vector<std::string> paragraphs;
    std::string current;
    for (std::size_t k = 1; k < lines.size() && label_of(lines[k]).empty(); ++k) {
        const std::string text = strip(lines[k]);
        if (!text.empty()) {
            current += (current.empty() ? "" : " ") + text;
        } else if (!current.empty()) {
            paragraphs.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) {
        paragraphs.push_back(current);
    }
    return join(paragraphs, "\n\n");
}

// The CORA block of a file: the CORA files it ports, the CORALean files, the reason it has none.
struct Tags {
    std::vector<std::string> cora, coralean;
    std::string only;
};

// The tags of the comment lines of a file above its code.
Tags file_tags(const std::string &text) {
    Tags tags;
    for (const std::string &line : split_lines(text)) {
        if (starts_with(line, "// ---") || starts_with(line, "#include")) {
            break;
        }
        if (starts_with(line, "// CORA: ")) {
            tags.cora.push_back(strip(line.substr(9)));
        } else if (starts_with(line, "// CORALean: ")) {
            tags.coralean.push_back(strip(line.substr(13)));
        } else if (starts_with(line, "// CORA.cpp only: ")) {
            tags.only = strip(line.substr(18));
        }
    }
    return tags;
}

// The record of a block as JSON: its sections, the CORA tags and the examples that use it.
std::string record_json(const std::string &block, const Tags &tags,
                        const std::vector<std::string> &cpp_examples,
                        const std::vector<std::string> &python_examples) {
    std::vector<std::pair<std::string, std::string>> members;
    if (!block.empty()) {
        // the first line: "name - summary"
        const std::vector<std::string> lines = split_lines(block);
        const std::size_t dash = lines[0].find(" - ");
        members = {{"summary",
                    json_string(dash == std::string::npos ? lines[0] : lines[0].substr(dash + 3))},
                   {"description", json_string(description_of(lines))}};
        for (const auto &[label, body] : block_sections(lines)) {
            const std::vector<std::string> rest(body.begin() + 1, body.end());
            if (label == "Syntax") {
                members.emplace_back("syntax", json_strings(syntax_calls(rest)));
            } else if (label == "Inputs" || label == "Outputs") {
                const std::string key = label == "Inputs" ? "inputs" : "outputs";
                members.emplace_back(key, entries_json(rest));
            } else if (label == "Guarantee") {
                members.emplace_back("guarantee", json_string(body[0]));
                // the names of See also, over its lines; the references, one per entry
            } else if (label == "See also") {
                std::string all = body[0];
                for (const std::string &line : rest) {
                    all += " " + strip(line);
                }
                std::vector<std::string> names;
                for (const std::string &n : split_on(all, ",")) {
                    if (!strip(n).empty()) {
                        names.push_back(strip(n));
                    }
                }
                members.emplace_back("see_also", json_strings(names));
            } else if (label == "References") {
                std::vector<std::string> refs = reference_entries(rest);
                if (refs.empty() && !body[0].empty()) {
                    refs.push_back(body[0]);
                }
                members.emplace_back("references", json_strings(refs));
            }
        }
    }
    // the CORA tags of its file, and the examples that use it
    members.emplace_back("cora", tags.cora.empty() ? "" : json_strings(tags.cora));
    members.emplace_back("cora_only", tags.only.empty() ? "" : json_string(tags.only));
    members.emplace_back("coralean", tags.coralean.empty() ? "" : json_strings(tags.coralean));
    members.emplace_back("examples_cpp", cpp_examples.empty() ? "" : json_strings(cpp_examples));
    members.emplace_back("examples_python",
                         python_examples.empty() ? "" : json_strings(python_examples));
    return json_object(members);
}

// One example file: its path from the repository and its code.
struct Example {
    std::string path, code;
};

// The examples that use a name (the class and ".member(" or "::member(", or the call); at most 5.
std::vector<std::string> examples_using(const std::vector<Example> &examples,
                                        const std::string &parent, const std::string &member,
                                        const std::string &kind) {
    std::vector<std::string> out;
    for (const Example &e : examples) {
        // a class by any use of its name, a method by a call in a file that names its class
        bool uses = false;
        if (kind == "class") {
            uses = e.code.find(member + "(") != std::string::npos ||
                   e.code.find(member + "::") != std::string::npos ||
                   e.code.find(member + ".") != std::string::npos;
        } else if (kind == "method") {
            uses = e.code.find(parent) != std::string::npos &&
                   (e.code.find("." + member + "(") != std::string::npos ||
                    e.code.find("::" + member + "(") != std::string::npos);
        } else if (kind == "function") {
            uses = e.code.find(member + "(") != std::string::npos;
        }
        if (uses && out.size() < 5) {
            out.push_back(e.path);
        }
    }
    return out;
}


class Generator {
  public:
    Generator(fs::path root, fs::path out) : root_(std::move(root)), out_(std::move(out)) {}

    // Reads everything and writes the files; the exit code of the program.
    int run() {
        read_headers();
        read_bindings();
        if (!failures_.empty()) {
            for (const std::string &f : failures_) {
                std::cerr << "gen_docs: " << f << "\n";
            }
            return 1;
        }
        write_if_changed(out_ / "global" / "python" / "docstrings.h", docstrings_header());
        write_if_changed(out_ / "global" / "python" / "docstrings.cpp", docstrings_source());
        write_if_changed(out_ / "global" / "doc_records.cpp", records_source());
        write_if_changed(out_ / "documented_names.txt", documented_names());
        return 0;
    }

  private:
    fs::path root_, out_;
    Table table_;
    std::map<std::string, std::string> used_;      // the keys the bindings use, with their text
    std::map<std::string, std::string> operation_; // key -> the name of its operation
    std::set<std::string> bound_;                  // the qualified names the Python package binds
    std::vector<std::string> failures_;

    // The headers of include/, sorted, and the declarations of each.
    void read_headers() {
        std::vector<std::string> headers;
        // the headers of include/ in sorted order, without cora/cora.h
        for (const auto &entry : fs::recursive_directory_iterator(root_ / "include")) {
            if (entry.path().extension() == ".h") {
                const std::string rel = fs::relative(entry.path(), root_).generic_string();
                if (!(rel.size() >= 11 && rel.compare(rel.size() - 11, 11, "cora/cora.h") == 0)) {
                    headers.push_back(rel);
                }
            }
        }
        // the braces of each header must match for the scanner to read it
        std::sort(headers.begin(), headers.end());
        for (const std::string &rel : headers) {
            const Source src = lex(rel, read_file(root_ / rel));
            const auto opened =
                std::count_if(src.tokens.begin(), src.tokens.end(),
                              [](const Token &t) { return t.kind == 'p' && t.text == "{"; });
            const auto closed =
                std::count_if(src.tokens.begin(), src.tokens.end(),
                              [](const Token &t) { return t.kind == 'p' && t.text == "}"; });
            if (opened != closed) {
                failures_.push_back(
                    rel + ": the braces do not match, so the scanner cannot read the header");
            }
            std::vector<Decl> decls;
            Scanner(src, decls).run();
            for (Decl &d : decls) {
                if (starts_with(last_part(d.name), "~")) {
                    continue;
                }
                if (table_.names.find(d.name) == table_.names.end()) {
                    table_.order.push_back(d.name);
                }
                table_.names[d.name].push_back(std::move(d));
            }
        }
    }

    // The keys the bindings use (docs::<key>), each with the text of its declaration.
    void read_bindings() {
        std::vector<fs::path> files;
        for (const auto &entry :
             fs::directory_iterator(root_ / "src" / "global" / "python" / "bindings")) {
            const std::string name = entry.path().filename().string();
            const bool binder = starts_with(name, "bind_") && entry.path().extension() == ".cpp";
            if (binder || name == "bindings.h") {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
        // key -> its declaration: the first one in the order of the table that has the key
        std::unordered_map<std::string, const Decl *> by_key;
        std::set<std::string> ambiguous; // keys of two declarations with the same parameter types
        for (const std::string &name : table_.order) {
            const auto &found = table_.names[name];
            for (std::size_t k = 0; k < found.size(); ++k) {
                if (found[k].has_comment) {
                    const std::string key = key_of(name, found[k], found);
                    if (!by_key.emplace(key, &found[k]).second) {
                        ambiguous.insert(key);
                    }
                }
            }
        }
        static const std::regex use(R"(\bdocs::\s*(\w+))");
        for (const fs::path &file : files) {
            const std::string text = read_file(file);
            for (std::sregex_iterator it(text.begin(), text.end(), use), end; it != end; ++it) {
                // a key must name one declaration with a comment
                const std::string key = (*it)[1];
                const auto found = by_key.find(key);
                if (found == by_key.end()) {
                    failures_.push_back(file.filename().string() + ": docs::" + key +
                                        " has no declaration with a comment in include/");
                    continue;
                }
                if (ambiguous.count(key) != 0) {
                    failures_.push_back(file.filename().string() + ": docs::" + key +
                                        " names two declarations with the same parameter types");
                    continue;
                }
                // the text of the declaration and its operation, for the line about the algorithms
                used_[key] = clean(found->second->raw);
                const Decl &d = *found->second;
                operation_[key] = last_part(d.name);
                // the Python package binds a name that is not a constructor or hidden
                if (d.kind != "CONSTRUCTOR" && !starts_with(last_part(d.name), "_")) {
                    bound_.insert(dotted_namespaces(d.name));
                }
            }
            check_signatures(file, text, by_key);
        }
    }

    // The template arguments of a list "A, std::vector<B>, C", split at the commas outside <>.
    static std::vector<std::string> template_arguments(const std::string &list) {
        std::vector<std::string> types;
        std::string current;
        int depth = 0;
        for (const char c : list + ",") {
            depth += c == '<' ? 1 : c == '>' ? -1 : 0;
            if (c != ',' || depth != 0) {
                current += c;
                continue;
            }
            if (!strip(current).empty()) {
                types.push_back(strip(current));
            }
            current.clear();
        }
        return types;
    }

    // A py::init<A> or py::overload_cast<A> must use the docstring of the overload of these types.
    void check_signatures(const fs::path &file, const std::string &text,
                          const std::unordered_map<std::string, const Decl *> &by_key) {
        // the spelled types (one level of <> inside), then the next docs:: of the same statement
        static const std::regex spelled(
            R"(py::(init|overload_cast)<((?:[^<>]|<[^<>]*>)*)>(?:\(\)|\(&\w+::\w+)(?:(?!\.def|py::init|py::overload_cast)[^;])*?\bdocs::\s*(\w+))");
        for (std::sregex_iterator it(text.begin(), text.end(), spelled), end; it != end; ++it) {
            const auto found = by_key.find((*it)[3]);
            if (found == by_key.end()) {
                continue;
            }
            const std::string rest = (*it)[2];
            if (signature_key(template_arguments(rest)) != signature_key(found->second->params)) {
                failures_.push_back(file.filename().string() + ": py::" + std::string((*it)[1]) +
                                    "<" + rest + "> uses docs::" + std::string((*it)[3]) +
                                    ", the declaration of (" + join(found->second->params, ", ") +
                                    ")");
            }
        }
    }

    // ---------------------------------------- the files ----------------------------------------

    // The text as adjacent string literals of at most 100 bytes, one per line.
    static std::string literal(const std::string &text) {
        std::string out;
        std::string line = "    \"";
        std::size_t width = 0;
        // every byte is escaped for a C++ string literal
        for (const char c : text) {
            std::string piece;
            const unsigned char u = static_cast<unsigned char>(c);
            if (c == '\\') {
                piece = "\\\\";
            } else if (c == '"') {
                piece = "\\\"";
            } else if (c == '\n') {
                piece = "\\n";
                // bytes outside printable ASCII become octal escapes
            } else if (u < 0x20 || u >= 0x7f) {
                char buffer[8];
                std::snprintf(buffer, sizeof buffer, "\\%03o", static_cast<unsigned>(u));
                piece = buffer;
            } else {
                piece = std::string(1, c);
            }
            if (width + piece.size() > 100) {
                out += line + "\"\n";
                line = "    \"";
                width = 0;
            }
            line += piece;
            width += piece.size();
        }
        return out + line + "\"";
    }

    static std::string banner(const std::string &name, const std::string &what) {
        return "// " + name + " - " + what +
               "\n//\n// Written by scripts/gen_docs.cpp from the comments of include/ during the "
               "build; "
               "never edit it.\n\n";
    }

    // The constants of the bindings: the declaration of each.
    std::string docstrings_header() const {
        std::string out =
            banner("docstrings.h", "the docstrings of the Python bindings, declared (generated)");
        out += "#pragma once\n\nnamespace cora::docs {\n\n";
        for (const auto &entry : used_) {
            out += "extern const char *const " + entry.first + ";\n";
        }
        return out + "\n} // namespace cora::docs\n";
    }

    // The text of a key; an operation that takes alg ends with the call of help listing them.
    std::string with_help(const std::string &key, const std::string &text) const {
        // the class of a key stands before its first underscore
        const std::size_t us = key.find('_');
        if (us == std::string::npos || us == 0) {
            return text;
        }
        const std::string cls = key.substr(0, us);
        const std::string op = operation_.at(key);
        // only an operation that takes alg gets the line about the algorithms
        if (algorithm_operations().count({cls, op}) == 0) {
            return text;
        }
        return text + "\n\nThe algorithms (alg) and their options: cora.help(" + cls + "." + op +
               ", \"alg\").";
    }

    // The (class, operation) pairs that register_algorithm.h lists, read once.
    const std::set<std::pair<std::string, std::string>> &algorithm_operations() const {
        static std::set<std::pair<std::string, std::string>> found;
        if (found.empty()) {
            const std::string text =
                read_file(root_ / "include/cora/dynamics/dynamics/algorithms/register_algorithm.h");
            static const std::regex op(R"(Operation<(\w+),\s*\w+,\s*(\w+),)");
            for (std::sregex_iterator it(text.begin(), text.end(), op), end; it != end; ++it) {
                found.insert({(*it)[1], (*it)[2]});
            }
        }
        return found;
    }

    // The source of docstrings.cpp: one constant per used key.
    std::string docstrings_source() const {
        std::string out =
            banner("docstrings.cpp", "the docstrings of the Python bindings (generated)");
        out += "#include \"global/python/docstrings.h\"\n\nnamespace cora::docs {\n\n";
        for (const auto &entry : used_) {
            out += "// " + entry.first + "\nconst char *const " + entry.first + " =\n" +
                   literal(with_help(entry.first, entry.second)) + ";\n\n";
        }
        return out + "} // namespace cora::docs\n";
    }

    // The file src/<folder>/<member>.cpp of an operation (of a class: its header's name), or "".
    std::string source_file(const std::string &rel, const std::string &member,
                            const std::string &kind) const {
        const std::string folder = fs::path(rel).parent_path().generic_string();
        std::string stem = member;
        if (kind == "constructor" || kind == "class") {
            stem = fs::path(rel).stem().string();
        }
        const fs::path path = root_ / "src" / folder / (stem + ".cpp");
        const std::string base = path.filename().string();
        if (!fs::exists(path) || base == "basic.cpp" || base == "operators.cpp" ||
            base == "conversions.cpp") {
            return "";
        }
        return path.string();
    }

    // The files of src/ that implement an operation: its own file, else those that define it.
    std::vector<std::string> implementation_files(const std::string &rel, const std::string &parent,
                                                  const std::string &member,
                                                  const std::string &kind) const {
        if (kind != "method" && kind != "function" && kind != "constructor" && kind != "operator") {
            return {};
        }
        // the folders: that of the header, and the one of the header's name in it
        const fs::path folder = fs::path(rel).parent_path();
        const std::string stem = kind == "constructor" ? fs::path(rel).stem().string() : member;
        const std::vector<fs::path> folders = {fs::path("src") / folder,
                                               fs::path("src") / folder / fs::path(rel).stem()};
        // a file of its own
        for (const fs::path &f : folders) {
            if (fs::is_regular_file(root_ / f / (stem + ".cpp"))) {
                return {(f / (stem + ".cpp")).generic_string()};
            }
        }
        // else the files that define it: Class::member( for a member, member( for the rest
        const std::string cls = last_part(replace_all(parent, ".", "::"));
        std::vector<std::string> found;
        for (const fs::path &f : folders) {
            for (const auto &[path, lines] : sources_in(f)) {
                for (const std::string &line : lines) {
                    if (defines(line, cls, member, kind)) {
                        found.push_back(path);
                        break;
                    }
                }
            }
        }
        return found;
    }

    // Whether a line starts the definition: Class::member( or member( at the start, no ';'.
    static bool defines(const std::string &line, const std::string &cls, const std::string &member,
                        const std::string &kind) {
        if (line.empty() || std::isspace(static_cast<unsigned char>(line[0])) || line[0] == '/' ||
            line[0] == '#' || line.back() == ';') {
            return false;
        }
        std::vector<std::string> patterns;
        if (kind != "function" && !cls.empty()) {
            patterns.push_back(cls + "::" + member + "(");
        }
        if (kind == "function" || kind == "operator") {
            patterns.push_back(member + "(");
        }
        for (const std::string &pattern : patterns) {
            for (std::size_t at = line.find(pattern); at != std::string::npos;
                 at = line.find(pattern, at + 1)) {
                const char before = at == 0 ? ' ' : line[at - 1];
                const bool qualified = pattern.find("::") != std::string::npos;
                if (qualified ? !is_ident_char(before)
                              : (before == ' ' || before == '*' || before == '&' || at == 0)) {
                    return true;
                }
            }
        }
        return false;
    }

    // The .cpp files of a folder of the repository, sorted, each with its lines; read once.
    const std::vector<std::pair<std::string, std::vector<std::string>>> &
    sources_in(const fs::path &folder) const {
        static std::map<std::string, std::vector<std::pair<std::string, std::vector<std::string>>>>
            read;
        const auto known = read.find(folder.generic_string());
        if (known != read.end()) {
            return known->second;
        }
        auto &list = read[folder.generic_string()];
        if (fs::is_directory(root_ / folder)) {
            for (const auto &entry : fs::directory_iterator(root_ / folder)) {
                if (entry.path().extension() == ".cpp") {
                    list.emplace_back((folder / entry.path().filename()).generic_string(),
                                      split_lines(read_file(entry.path())));
                }
            }
            std::sort(list.begin(), list.end());
        }
        return list;
    }

    // The first block of // lines of a source file without the signs; "" if the file is missing.
    std::string file_block(const std::string &rel, const std::string &member,
                           const std::string &kind) const {
        const std::string path = source_file(rel, member, kind);
        if (path.empty()) {
            return "";
        }
        // the first block of // lines of that file
        std::vector<std::string> lines;
        for (const std::string &line : split_lines(read_file(path))) {
            if (!starts_with(line, "//")) {
                break;
            }
            lines.push_back(line.size() > 2 && line[2] == ' ' ? line.substr(3) : line.substr(2));
        }
        std::string out = join(lines, "\n");
        while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) {
            out.pop_back();
        }
        return out;
    }

    // The looks of a block's parts per line, "k|b|d<from>-<to>" (doc_index.h), from its layout.
    static std::string block_marks(const std::string &block) {
        std::vector<std::string> out;
        std::string section;
        const std::vector<std::string> lines = split_lines(block);
        for (std::size_t i = 0; i < lines.size(); ++i) {
            const std::string &l = lines[i];
            std::string m;
            auto span = [&m](char look, std::size_t from, std::size_t to) {
                if (to > from) {
                    m += (m.empty() ? "" : ",") + std::string(1, look) + std::to_string(from) +
                         "-" + std::to_string(to);
                }
            };
            const std::size_t colon = l.find(':');
            const bool label =
                !l.empty() && std::isupper(static_cast<unsigned char>(l[0])) &&
                colon != std::string::npos &&
                l.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ") ==
                    colon;
            if (i == 0) {
                // the name in front of " - "
                const std::size_t dash = l.find(" - ");
                span('k', 0, dash == std::string::npos ? l.size() : dash);
            } else if (label) {
                // a section's label
                section = l.substr(0, colon);
                span('b', 0, colon + 1);
            } else if (l.size() > 10 && l.compare(0, 10, std::string(10, ' ')) == 0) {
                if (section == "Syntax") {
                    span('k', 10, l.size());
                } else if (section == "Inputs" || section == "Outputs") {
                    // an entry's name, and its notes
                    const std::size_t dash = l.find(" - ", 10);
                    if (l[10] != ' ' && dash != std::string::npos) {
                        span('b', 10, dash);
                    }
                    std::size_t note = std::string::npos;
                    for (const char *word : {"(default)", "(required)", "optional"}) {
                        note = std::min(note, l.find(word, 10));
                    }
                    if (note != std::string::npos) {
                        const bool paren = l[note] == '(';
                        span('d', note, paren ? l.find(')', note) + 1 : l.size());
                    }
                }
            }
            out.push_back(m);
        }
        return join(out, "\n");
    }

    // The record of one declaration; kind "" if the help does not show it.
    Record record_of(const std::string &qualified, const Decl &d,
                     const std::map<std::string, std::string> &primary) const {
        Record r;
        std::string kind = record_kind(d.kind);
        if (kind.empty() || !d.has_comment) {
            return r;
        }
        // the dotted name: the parts of the qualified name, the module of the parent, the kind
        const std::string dotted = dotted_namespaces(qualified);
        const std::vector<std::string> parts = split_on(dotted, "::");
        std::string member = parts.back();
        std::string parent = join(std::vector<std::string>(parts.begin(), parts.end() - 1), ".");
        // an operator outside a class belongs to the class of its header
        if (kind == "method" || kind == "function") {
            if (parent.empty() && starts_with(member, "operator")) {
                const auto found = primary.find(d.header);
                parent = found == primary.end() ? "" : dotted_namespaces(found->second);
            }
            kind = !parent.empty() ? (starts_with(member, "operator") ? "operator" : "method")
                                   : "function";
        }
        if (kind == "class") {
            parent.clear();
            member = join(parts, ".");
        }
        // the header below include/cora/ gives the module and the group
        const std::string rel = d.header.substr(d.header.find("include/cora/") + 13);
        r.qualified = dotted;
        r.name = kind == "class" ? member : (!parent.empty() ? parent + "." + member : member);
        r.parent = parent;
        r.kind = kind;
        // the first matching prefix gives the module
        for (const Module &m : kModules) {
            if (starts_with(rel, m.prefix)) {
                r.module = m.module;
                break;
            }
        }
        // an algorithms/ folder of a class adds alg: dynamics/<class>/algorithms/ is dynamics.alg
        const bool algorithm =
            r.module == "dynamics" && rel.find("/algorithms/") != std::string::npos;
        if (algorithm) {
            r.module = "dynamics.alg";
            r.group = "algorithms";
        }
        // the first matching prefix gives the group
        for (const Module &g : kGroups) {
            if (!algorithm && starts_with(rel, g.prefix)) {
                r.group = g.module;
                break;
            }
        }
        if (r.module == "cora") {
            r.group = fs::path(rel).stem().string();
        }
        r.bases = kind == "class" ? d.bases : "";
        r.comment = clean(d.raw);
        if (kind == "method" || kind == "function" || kind == "constructor" || kind == "class") {
            r.block = file_block(rel, member, kind);
            r.marks = block_marks(r.block);
        }
        // the record as data: the block's parts, the CORA tags of its file, the examples using it
        const std::string source = kind == "property" ? "" : source_file(rel, member, kind);
        const std::string example_kind = kind == "constructor" ? "class" : kind;
        r.json = record_json(r.block, source.empty() ? Tags{} : file_tags(read_file(source)),
                             examples_using(examples("cpp"), parent, member, example_kind),
                             examples_using(examples("python"), parent, member, example_kind));
        // where it is declared and implemented: the header below include/, its lines, the sources
        r.header = d.header.substr(d.header.find("include/") + 8);
        r.first = d.first;
        r.last = d.last;
        r.sources = join(implementation_files(rel, parent, member, kind), "\n");
        if (kind == "method" || kind == "function" || kind == "constructor" || kind == "operator") {
            std::vector<std::string> types;
            types.reserve(d.params.size());
            for (const std::string &p : d.params) {
                types.push_back(simple_type(p));
            }
            r.signature = "(" + join(types, ", ") + ")";
        }
        return r;
    }

    // The example files of a language (examples/cpp/*.cpp, examples/python/*.py), read once.
    const std::vector<Example> &examples(const std::string &language) const {
        static std::map<std::string, std::vector<Example>> found;
        auto &list = found[language];
        const fs::path folder = root_ / "examples" / language;
        if (list.empty() && fs::is_directory(folder)) {
            const std::string extension = language == "cpp" ? ".cpp" : ".py";
            for (const auto &entry : fs::directory_iterator(folder)) {
                const std::string name = entry.path().filename().string();
                if (starts_with(name, "example_") && entry.path().extension() == extension) {
                    list.push_back({"examples/" + language + "/" + name, read_file(entry.path())});
                }
            }
            std::sort(list.begin(), list.end(),
                      [](const Example &a, const Example &b) { return a.path < b.path; });
        }
        return list;
    }

    std::string records_source() const {
        // the first top-level class of each header: the owner of its free operators
        std::map<std::string, std::string> primary;
        for (const std::string &name : table_.order) {
            for (const Decl &d : table_.names.at(name)) {
                const bool top = dotted_namespaces(name).find("::") == std::string::npos;
                if ((d.kind == "CLASS_DECL" || d.kind == "STRUCT_DECL" ||
                     d.kind == "CLASS_TEMPLATE") &&
                    top) {
                    primary.emplace(d.header, name);
                }
            }
        }
        // the records of every documented declaration, in the order of the table of names
        std::vector<Record> records;
        for (const std::string &name : table_.order) {
            for (const Decl &d : table_.names.at(name)) {
                Record r = record_of(name, d, primary);
                if (!r.kind.empty()) {
                    r.order = records.size();
                    records.push_back(std::move(r));
                }
            }
        }
        // sorted by name, then kind, then the order of the headers
        std::sort(records.begin(), records.end(), [](const Record &a, const Record &b) {
            return std::tie(a.name, a.kind, a.order) < std::tie(b.name, b.kind, b.order);
        });
        // the block of a file once per name: the overloads share their file
        std::set<std::pair<std::string, std::string>> shown;
        for (Record &r : records) {
            if (!shown.insert({r.name, r.block}).second) {
                r.block.clear();
                r.marks.clear();
                r.json.clear();
            }
        }
        // the file: one initializer per record, its fields in the order of DocRecord
        std::string out = banner("doc_records.cpp",
                                 "the records of help, one per documented declaration (generated)");
        out +=
            "#include \"global/doc_index.h\"\n\n#include <cstddef>\n\nnamespace cora::detail {\n\n";
        out += "// the records, sorted by name\nconst DocRecord doc_records[] = {\n";
        for (const Record &r : records) {
            out += "    // " + r.name + " (" + r.kind + ")\n    {\n";
            for (const std::string *field :
                 {&r.name, &r.parent, &r.kind, &r.module, &r.group, &r.bases, &r.comment, &r.block,
                  &r.marks, &r.signature, &r.json, &r.header, &r.sources}) {
                out += (field->empty() ? "    \"\"" : literal(*field)) + ",\n";
            }
            out += "    " + std::to_string(r.first) + ",\n    " + std::to_string(r.last) + ",\n";
            out +=
                std::string("    ") + (bound_.count(r.qualified) != 0 ? "true" : "false") + "},\n";
        }
        out += "};\n\n// the number of records\nconst std::size_t doc_record_count = " +
               std::to_string(records.size()) + ";\n\n";
        return out + "} // namespace cora::detail\n";
    }

    // The qualified names that have a comment, one per line (test_docstrings.py reads them).
    std::string documented_names() const {
        std::set<std::string> names;
        for (const std::string &name : table_.order) {
            for (const Decl &d : table_.names.at(name)) {
                if (d.has_comment) {
                    names.insert(dotted_namespaces(name));
                }
            }
        }
        std::string out;
        for (const std::string &name : names) {
            out += name + "\n";
        }
        return out;
    }

    // Writes the file unless it already has this text, so that the build does not recompile it.
    static void write_if_changed(const fs::path &path, const std::string &text) {
        if (fs::exists(path) && read_file(path) == text) {
            return;
        }
        fs::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary);
        out << text;
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: gen_docs <repository> <output directory>\n";
        return 2;
    }
    return Generator(argv[1], argv[2]).run();
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
