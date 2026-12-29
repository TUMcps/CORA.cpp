// parse_vnnlib - a VNN-LIB 1.0 or 2.0 property as input intervals and unions of output polytopes
//
// The statements are read one after the other, each comparison as a linear form lhs - rhs, each
// assertion in disjunctive normal form; the conjunction of the assertions is multiplied out and
// every conjunct split into its interval of inputs, its relations and its output polytope. Cases of
// the same interval and relations are one case with several polytopes.
//
// Syntax:
//           VnnLibProperty P = parse_vnnlib(text);
//           VnnLibProperty P = parse_vnnlib(text, num_inputs);
//           VnnLibProperty P = parse_vnnlib(text, num_inputs, num_outputs);
//
// Inputs:
//           text - the text of a VNN-LIB file
//           num_inputs - the number of inputs of the network; optional, default: as declared
//           num_outputs - the number of outputs of the network; optional, default: as declared
//
// Outputs:
//           P - the property
//
// See also: cora/nn/vnnlib.h
//
// References: none (the VNN-LIB standard, www.vnnlib.org)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: converter/neuralnetwork2cora/vnnlib2cora.m
// CORA: converter/neuralnetwork2cora/private/priv_vnnlib2cora_v1.m
// CORA: converter/neuralnetwork2cora/private/priv_vnnlib2cora_v2.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/vnnlib/vnnlib.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Statements ----------------------------------------------------------------------------------

/// A list or an atom of a statement; the children of a list are a chain of siblings.
struct Node {
    std::string_view atom;
    int first = -1, next = -1;
};

/// Reads the statements of a text one after the other into one arena of nodes.
class Reader {
  public:
    explicit Reader(std::string_view text) : text_(text) {}

    /// The nodes of the statement last read, its root first.
    const std::vector<Node> &nodes() const { return nodes_; }

    /// Reads the next statement; false at the end of the text.
    bool next() {
        nodes_.clear();
        skip();
        if (at_ >= text_.size()) {
            return false;
        }
        read(0);
        return true;
    }

  private:
    void skip() {
        while (at_ < text_.size()) {
            const char c = text_[at_];
            if (c == ';') {
                at_ = std::min(text_.find('\n', at_), text_.size());
            } else if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
                ++at_;
            } else {
                return;
            }
        }
    }

    /// An atom: up to a space or a parenthesis, the spaces inside brackets kept.
    std::string_view atom() {
        const std::size_t begin = at_;
        for (int depth = 0; at_ < text_.size(); ++at_) {
            const char c = text_[at_];
            depth += c == '[' ? 1 : c == ']' ? -1 : 0;
            if (depth == 0 && (c == '(' || c == ')' || c == ';' || c == ' ' || c == '\n' ||
                               c == '\r' || c == '\t')) {
                break;
            }
        }
        return text_.substr(begin, at_ - begin);
    }

    int read(int level) {
        const int index = int(nodes_.size());
        nodes_.push_back({});
        // an atom
        if (text_[at_] != '(') {
            if (text_[at_] == ')') {
                CORA_FAIL(Error::wrong_value, std::string("mismatched parentheses"));
            }
            nodes_[std::size_t(index)].atom = atom();
            return index;
        }
        if (level > kDepth) {
            CORA_FAIL(Error::not_supported, std::string("nesting deeper than 1000"));
        }
        // a list: its children one after the other
        ++at_;
        int last = -1;
        for (skip(); at_ < text_.size() && text_[at_] != ')'; skip()) {
            const int child = read(level + 1);
            int &link =
                last < 0 ? nodes_[std::size_t(index)].first : nodes_[std::size_t(last)].next;
            link = child;
            last = child;
        }
        if (at_ >= text_.size()) {
            CORA_FAIL(Error::wrong_value, std::string("mismatched parentheses"));
        }
        ++at_;
        return index;
    }

    static constexpr int kDepth = 1000;
    std::string_view text_;
    std::size_t at_ = 0;
    std::vector<Node> nodes_;
};

/// The children of a list.
std::vector<int> aux_children(const std::vector<Node> &nodes, int list) {
    std::vector<int> out;
    for (int c = nodes[std::size_t(list)].first; c >= 0; c = nodes[std::size_t(c)].next) {
        out.push_back(c);
    }
    return out;
}

/// The atom of a node, "" for a list.
std::string_view aux_atom(const std::vector<Node> &nodes, int node) {
    return nodes[std::size_t(node)].atom;
}


// The Declarations --------------------------------------------------------------------------------

/// Where a declared name starts in the stacked inputs or outputs, and its shape.
struct Declared {
    bool input = true;
    int64_t offset = 0;
    std::vector<int64_t> shape;
};

/// What the text has declared so far.
struct Declarations {
    int version = 1;
    int64_t inputs = 0, outputs = 0;
    std::unordered_map<std::string_view, Declared> names;
    std::vector<VnnLibNetwork> networks;
};

/// The integers of "[1, 5]" or "0,3".
std::vector<int64_t> aux_integers(std::string_view text) {
    std::vector<int64_t> out;
    const char *at = text.data(), *end = text.data() + text.size();
    while (at < end) {
        int64_t value = 0;
        if (*at == '[' || *at == ']' || *at == ',' || *at == ' ') {
            ++at;
            continue;
        }
        const auto read = std::from_chars(at, end, value);
        if (read.ec != std::errc() || value < 0) {
            CORA_FAIL(Error::wrong_value, "no index or shape: " + std::string(text));
        }
        out.push_back(value);
        at = read.ptr;
    }
    return out;
}

/// The product of the dimensions.
int64_t aux_size(const std::vector<int64_t> &shape) {
    int64_t size = 1;
    for (const int64_t d : shape) {
        size *= d;
    }
    return size;
}

/// (declare-input name type shape) or its output, into the network and the names.
void aux_declare_variable(const std::vector<Node> &nodes, int form, Declarations &d,
                          VnnLibNetwork &net) {
    const std::vector<int> parts = aux_children(nodes, form);
    const std::string_view head = parts.empty() ? "" : aux_atom(nodes, parts[0]);
    if (head == "declare-hidden") {
        CORA_FAIL(Error::not_supported,
                  std::string("networks with hidden variables are not supported"));
    }
    if (parts.size() < 3 || (head != "declare-input" && head != "declare-output")) {
        CORA_FAIL(Error::wrong_value, std::string("cannot read a declaration"));
    }
    const bool input = head == "declare-input";
    const std::string_view name = aux_atom(nodes, parts[1]);
    const std::vector<int64_t> shape =
        parts.size() > 3 ? aux_integers(aux_atom(nodes, parts[3])) : std::vector<int64_t>{};
    int64_t &at = input ? d.inputs : d.outputs;
    d.names[name] = {input, at, shape};
    (input ? net.inputs : net.outputs).push_back({std::string(name), shape, at});
    at += aux_size(shape);
}

/// (declare-network name ...) of a 2.0 query.
void aux_declare_network(const std::vector<Node> &nodes, const std::vector<int> &parts,
                         Declarations &d) {
    VnnLibNetwork net;
    net.name = parts.size() > 1 ? std::string(aux_atom(nodes, parts[1])) : "";
    for (std::size_t k = 2; k < parts.size(); ++k) {
        const std::vector<int> inner = aux_children(nodes, parts[k]);
        const std::string_view head = inner.empty() ? "" : aux_atom(nodes, inner[0]);
        if (head == "equal-to" && inner.size() > 1) {
            net.equal_to = std::string(aux_atom(nodes, inner[1]));
        } else if ((head == "isometric-to" || head == "isomorphic-to") && inner.size() > 1) {
            net.isomorphic_to = std::string(aux_atom(nodes, inner[1]));
        } else {
            aux_declare_variable(nodes, parts[k], d, net);
        }
    }
    d.networks.push_back(std::move(net));
}


// The Linear Forms --------------------------------------------------------------------------------

/// sum of coefficient * variable + constant; a variable is (output, number).
struct Linear {
    std::vector<std::pair<std::pair<bool, int64_t>, double>> terms;
    double constant = 0;
};

/// The number of an atom, none if it is no decimal number of the range of a double.
std::optional<double> aux_number(std::string_view atom) {
    // a copy that ends: strtod reads up to a zero
    std::array<char, 64> buffer{};
    if (atom.empty() || atom.size() >= buffer.size() ||
        atom.find_first_not_of("0123456789+-.eE") != std::string_view::npos) {
        return std::nullopt;
    }
    atom.copy(buffer.data(), atom.size());
    char *end = nullptr;
    const double value = std::strtod(buffer.data(), &end);
    if (end != buffer.data() + atom.size() || !std::isfinite(value)) {
        return std::nullopt;
    }
    return value;
}

/// The variable of an atom: X_3 and Y_0 of 1.0, a declared name[i,j] of 2.0.
std::pair<bool, int64_t> aux_variable(std::string_view atom, const Declarations &d) {
    if (d.version == 1) {
        const bool known = atom.size() > 2 && (atom[0] == 'X' || atom[0] == 'Y') && atom[1] == '_';
        if (known) {
            const std::vector<int64_t> index = aux_integers(atom.substr(2));
            if (index.size() == 1) {
                return {atom[0] == 'Y', index[0]};
            }
        }
    } else {
        // the flat number of the element, in C order of the shape
        const std::size_t open = std::min(atom.find('['), atom.size());
        const auto found = d.names.find(atom.substr(0, open));
        if (found != d.names.end()) {
            const Declared &v = found->second;
            const std::vector<int64_t> index = aux_integers(atom.substr(open));
            int64_t flat = 0;
            bool inside = index.size() == v.shape.size();
            for (std::size_t k = 0; inside && k < index.size(); ++k) {
                inside = index[k] < v.shape[k];
                flat = flat * v.shape[k] + index[k];
            }
            if (inside) {
                return {!v.input, v.offset + flat};
            }
        }
    }
    CORA_FAIL(Error::wrong_value, "no declared variable: " + std::string(atom));
}

/// The product of the factors: the constants times the one that is none, added factor-fold to out.
void aux_product(std::vector<Linear> &factors, double factor, Linear &out) {
    Linear variable;
    bool found = false;
    for (Linear &part : factors) {
        if (part.terms.empty()) {
            factor *= part.constant;
        } else if (found) {
            CORA_FAIL(Error::not_supported,
                      std::string("a nonlinear constraint (a product of variables)"));
        } else {
            variable = std::move(part);
            found = true;
        }
    }
    if (!found) {
        out.constant += factor;
        return;
    }
    for (const auto &[v, a] : variable.terms) {
        out.terms.emplace_back(v, factor * a);
    }
    out.constant += factor * variable.constant;
}

/// Adds factor * (the expression at node) to out.
void aux_linear(const std::vector<Node> &nodes, int node, const Declarations &d, double factor,
                Linear &out) {
    const std::string_view atom = aux_atom(nodes, node);
    if (!atom.empty()) {
        if (const std::optional<double> value = aux_number(atom)) {
            out.constant += factor * *value;
        } else {
            out.terms.emplace_back(aux_variable(atom, d), factor);
        }
        return;
    }
    const std::vector<int> parts = aux_children(nodes, node);
    const std::string_view op = parts.empty() ? "" : aux_atom(nodes, parts[0]);
    // (* a b ...): every factor by itself
    if (op == "*") {
        std::vector<Linear> factors(parts.size() - 1);
        for (std::size_t k = 1; k < parts.size(); ++k) {
            aux_linear(nodes, parts[k], d, 1.0, factors[k - 1]);
        }
        aux_product(factors, factor, out);
        return;
    }
    if ((op != "+" && op != "-") || parts.size() < 2) {
        CORA_FAIL(Error::not_supported,
                  "a nonlinear constraint (the operator " + std::string(op) + ")");
    }
    // (- a) negates, (- a b ...) subtracts all after the first
    for (std::size_t k = 1; k < parts.size(); ++k) {
        const bool minus = op == "-" && (k > 1 || parts.size() == 2);
        aux_linear(nodes, parts[k], d, minus ? -factor : factor, out);
    }
}


// The Atoms ---------------------------------------------------------------------------------------

/// row . v + constant <= 0, over the inputs or the outputs; the row by its nonzero entries.
struct Atom {
    bool output = false;
    std::vector<std::pair<int64_t, double>> row;
    double constant = 0;
};

/// The atom of lhs - rhs <= 0.
Atom aux_form(Linear &&form) {
    // stable: equal variables are added in the order of the text
    std::stable_sort(form.terms.begin(), form.terms.end(),
                     [](const auto &a, const auto &b) { return a.first < b.first; });
    if (form.terms.empty() || form.terms.front().first.first != form.terms.back().first.first) {
        CORA_FAIL(Error::not_supported, std::string("a constraint that mixes inputs and outputs"));
    }
    Atom atom{form.terms.front().first.first, {}, form.constant};
    for (const auto &[v, a] : form.terms) {
        if (!atom.row.empty() && atom.row.back().first == v.second) {
            atom.row.back().second += a;
        } else {
            atom.row.emplace_back(v.second, a);
        }
    }
    std::erase_if(atom.row, [](const auto &entry) { return entry.second == 0; });
    if (!std::isfinite(atom.constant) ||
        !std::all_of(atom.row.begin(), atom.row.end(),
                     [](const auto &entry) { return std::isfinite(entry.second); })) {
        CORA_FAIL(Error::not_supported, std::string("a constraint beyond the range of a double"));
    }
    return atom;
}

/// Adds the atoms of a comparison to `atoms` and returns their numbers.
std::vector<int32_t> aux_comparison(const std::vector<Node> &nodes, const std::vector<int> &parts,
                                    const Declarations &d, std::vector<Atom> &atoms) {
    const std::string_view op = aux_atom(nodes, parts[0]);
    const bool less = op == "<=" || op == "<", more = op == ">=" || op == ">";
    if (!(less || more || op == "==") || parts.size() != 3) {
        CORA_FAIL(Error::not_supported, "cannot take the comparison " + std::string(op));
    }
    std::vector<int32_t> out;
    for (const double sign : {1.0, -1.0}) {
        if ((sign > 0 && more) || (sign < 0 && less)) {
            continue;
        }
        Linear form;
        aux_linear(nodes, parts[1], d, sign, form);
        aux_linear(nodes, parts[2], d, -sign, form);
        out.push_back(int32_t(atoms.size()));
        atoms.push_back(aux_form(std::move(form)));
    }
    return out;
}


// The Formulas ------------------------------------------------------------------------------------

/// A union of intersections of atoms.
using Union = std::vector<std::vector<int32_t>>;

/// The most conjuncts that the multiplying out may give.
constexpr std::size_t kConjuncts = 1000000;

/// a and b: every intersection of a with every one of b, those of a outermost. A single one of b is
/// appended in place (one bound of an interval after the other).
void aux_and(Union &a, const Union &b) {
    if (b.size() == 1) {
        for (auto &c : a) {
            c.insert(c.end(), b[0].begin(), b[0].end());
        }
        return;
    }
    if (a.size() * b.size() > kConjuncts) {
        CORA_FAIL(Error::not_supported, std::string("more than 10^6 cases after multiplying out"));
    }
    Union out;
    out.reserve(a.size() * b.size());
    for (const auto &c : a) {
        for (const auto &e : b) {
            out.push_back(c);
            out.back().insert(out.back().end(), e.begin(), e.end());
        }
    }
    a = std::move(out);
}

/// The disjunctive normal form of the formula at node.
Union aux_formula(const std::vector<Node> &nodes, int node, const Declarations &d,
                  std::vector<Atom> &atoms) {
    const std::vector<int> parts = aux_children(nodes, node);
    const std::string_view op = parts.empty() ? "" : aux_atom(nodes, parts[0]);
    if (op != "and" && op != "or") {
        if (parts.empty()) {
            CORA_FAIL(Error::wrong_value, std::string("cannot read an assertion"));
        }
        return {aux_comparison(nodes, parts, d, atoms)};
    }
    Union out = op == "and" ? Union{{}} : Union{};
    for (std::size_t k = 1; k < parts.size(); ++k) {
        Union part = aux_formula(nodes, parts[k], d, atoms);
        if (op == "and") {
            aux_and(out, part);
        } else {
            out.insert(out.end(), part.begin(), part.end());
        }
    }
    return out;
}


// The Cases ---------------------------------------------------------------------------------------

/// A case while it is filled: the bounds, the relations and the rows of A y <= b.
struct Draft {
    std::vector<double> lo, hi, A, b;
    std::vector<std::pair<std::vector<std::pair<int64_t, double>>, double>> relations;
};

/// The atom as a row of the outputs, a bound of one input or a relation of inputs.
void aux_add(Draft &draft, const Atom &atom, int64_t n, int64_t m) {
    for (const auto &[i, a] : atom.row) {
        if (i >= (atom.output ? m : n)) {
            CORA_FAIL(Error::wrong_value, "the network has " + std::to_string(n) + " inputs and " +
                                              std::to_string(m) +
                                              " outputs, the property names more");
        }
    }
    // a row of A y <= b, a relation, or a bound of one input
    if (atom.output) {
        const std::size_t row = draft.A.size();
        draft.A.resize(row + std::size_t(m), 0.0);
        for (const auto &[i, a] : atom.row) {
            draft.A[row + std::size_t(i)] = a;
        }
        draft.b.push_back(0.0 - atom.constant);
    } else if (atom.row.size() != 1) {
        draft.relations.emplace_back(atom.row, atom.constant);
    } else {
        const auto [i, a] = atom.row.front();
        const double bound = 0.0 - atom.constant / a;
        if (!std::isfinite(bound)) {
            CORA_FAIL(Error::not_supported, std::string("a bound beyond the range of a double"));
        }
        double &at = a > 0 ? draft.hi[std::size_t(i)] : draft.lo[std::size_t(i)];
        at = a > 0 ? std::min(at, bound) : std::max(at, bound);
        if (draft.lo[std::size_t(i)] > draft.hi[std::size_t(i)]) {
            CORA_FAIL(Error::wrong_value, "the range of input " + std::to_string(i) + " is empty");
        }
    }
}

/// The tensor of the numbers.
CORA_FROM_NUMBERS Tensor aux_tensor(const std::vector<double> &v, const Shape &shape) {
    return Tensor::from_data(v, shape);
}

/// A case of the draft, without a polytope.
VnnLibCase aux_case(const Draft &draft) {
    const Shape n{int64_t(draft.lo.size())};
    VnnLibCase out{aux_tensor(draft.lo, n), aux_tensor(draft.hi, n), {}, {}};
    for (const auto &[a, c] : draft.relations) {
        out.relations.push_back({a, c});
    }
    return out;
}

/// The cases of the conjuncts, those of one interval and the same relations merged.
std::vector<VnnLibCase> aux_cases(const Union &conjuncts, const std::vector<Atom> &atoms, int64_t n,
                                  int64_t m, int version) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<VnnLibCase> cases;
    std::map<std::tuple<std::vector<double>, std::vector<double>, decltype(Draft::relations)>,
             std::size_t>
        known;
    // every conjunct by itself; equal intervals and relations share a case
    for (const std::vector<int32_t> &conjunct : conjuncts) {
        Draft draft{std::vector<double>(std::size_t(n), -inf),
                    std::vector<double>(std::size_t(n), inf),
                    {},
                    {},
                    {}};
        for (const int32_t k : conjunct) {
            aux_add(draft, atoms[std::size_t(k)], n, m);
        }
        const auto finite = [](double x) { return std::isfinite(x); };
        const bool bounded = std::all_of(draft.lo.begin(), draft.lo.end(), finite) &&
                             std::all_of(draft.hi.begin(), draft.hi.end(), finite);
        if (version == 1 && !draft.relations.empty()) {
            CORA_FAIL(Error::wrong_value,
                      std::string("input constraints of 1.0 must be intervals"));
        }
        // an input bounded only through a relation (X_g[0] <= X_f[0]) is allowed
        if (!bounded && draft.relations.empty()) {
            CORA_FAIL(Error::wrong_value, std::string("an input is unbounded"));
        }
        const auto [at, is_new] =
            known.try_emplace({draft.lo, draft.hi, draft.relations}, cases.size());
        if (is_new) {
            cases.push_back(aux_case(draft));
        }
        const int64_t rows = int64_t(draft.b.size());
        cases[at->second].polytopes.push_back(
            {aux_tensor(draft.A, {rows, m}), aux_tensor(draft.b, {rows})});
    }
    return cases;
}


// The Text ----------------------------------------------------------------------------------------

/// What the statements of a text say: the declarations and the conjunction of the assertions.
struct Formula {
    Declarations declared;
    std::vector<Atom> atoms;
    Union conjuncts{{}};
};

/// The statements of the text, one after the other.
Formula aux_read(std::string_view text) {
    Reader reader(text);
    Formula f;
    Declarations &d = f.declared;
    // one statement after the other
    while (reader.next()) {
        const std::vector<Node> &nodes = reader.nodes();
        const std::vector<int> parts = aux_children(nodes, 0);
        const std::string_view head = parts.empty() ? "" : aux_atom(nodes, parts[0]);
        if (head == "vnnlib-version" && parts.size() > 1) {
            d.version = aux_atom(nodes, parts[1]) == "<2.0>" ? 2 : 1;
        } else if (head == "declare-network") {
            aux_declare_network(nodes, parts, d);
        } else if (head == "declare-const" && parts.size() > 1) {
            const auto [output, i] = aux_variable(aux_atom(nodes, parts[1]), d);
            int64_t &count = output ? d.outputs : d.inputs;
            count = std::max(count, i + 1);
        } else if (head == "assert" && parts.size() == 2) {
            aux_and(f.conjuncts, aux_formula(nodes, parts[1], d, f.atoms));
        } else {
            CORA_FAIL(Error::wrong_value,
                      "cannot parse the statement (" + std::string(head) + " ...)");
        }
    }
    return f;
}

/// The property without its cases, with the sizes given or else those declared; a 2.0 query
/// declares its own, so others are refused. The networks are moved out of the declarations.
VnnLibProperty aux_property(Declarations &d, std::optional<int64_t> n, std::optional<int64_t> m) {
    if (d.version == 2 && ((n && *n != d.inputs) || (m && *m != d.outputs))) {
        CORA_FAIL(Error::wrong_value, std::to_string(d.inputs) + " inputs and " +
                                          std::to_string(d.outputs) +
                                          " outputs, not those of the network");
    }
    return {d.version, n.value_or(d.inputs), m.value_or(d.outputs), {}, std::move(d.networks)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

VnnLibProperty parse_vnnlib(std::string_view text, std::optional<int64_t> num_inputs,
                            std::optional<int64_t> num_outputs) {
    // check inputs
    InputChecks checks;

    // 1. the statements
    Formula f = aux_read(text);
    // 2. the property with its sizes
    VnnLibProperty P = aux_property(f.declared, num_inputs, num_outputs);
    // 3. the cases
    P.cases = aux_cases(f.conjuncts, f.atoms, P.num_inputs, P.num_outputs, P.version);
    return P;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
