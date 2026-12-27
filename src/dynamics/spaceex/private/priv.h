// priv - what the steps of the SpaceEx converter pass to each other
//
// XmlNode is an element of the file; Template a component as written, its formulas still texts
// with their lines; Instance a component whose variables are bound, its formulas expressions of
// the global variables (Names); Component an instance whose variables are sorted into states,
// inputs and outputs.
//
// See also: cora/dynamics/spaceex/spaceex.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA passes structs between its steps

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {
// The file ----------------------------------------------------------------------------------------

/// A line of a file.
struct Place {
    std::string file;
    int line = 1;
};

/// Raises the error `id` about a place, "file:line: message".
[[noreturn]] void priv_fail(Error::Id id, const Place &place, const std::string &message);

/// Warns about a place, "file:line: message".
void priv_warn(Warning::Id id, const Place &place, const std::string &message);

/// The whole text of a file.
std::string priv_read_file(const std::string &file);

/// A text of the file and the line on which it starts.
struct Text {
    std::string text;
    Place place;
};

/// An element of an XML file: its attributes, its elements and its text.
struct XmlNode {
    std::string name;
    Place place;
    std::vector<std::pair<std::string, std::string>> attributes;
    std::vector<XmlNode> children;
    Text text;

    /// The attribute, or nullptr.
    const std::string *find(const std::string &attribute) const;
    /// The attribute; a missing one is an error.
    const std::string &at(const std::string &attribute) const;
    /// The text of the first element `child`; empty without one.
    Text text_of(const std::string &child) const;
};

/// The root element of an XML file.
XmlNode priv_read_xml(const std::string &file);


// Formulas ----------------------------------------------------------------------------------------

/// How the two sides of a relation compare; `always` and `never` are the words true and false.
enum class Compare { le, lt, ge, gt, eq, always, never };

/// One side of a relation: its value and, if it is a bare name, its variable and its prime.
struct Side {
    tensor::Expr value = 0.0;
    int variable = -1;
    bool primed = false;
};

/// A relation lhs ~ rhs, or loc(component) == location.
struct Relation {
    Side lhs, rhs;
    Compare compare = Compare::eq;
    bool is_location = false;
    std::string component, location;
    Text source;
};

/// The relations that hold together.
using Conjunction = std::vector<Relation>;

/// The value of a name at a place; it raises an error for an unknown one.
using Lookup = std::function<tensor::Expr(const std::string &name, const Place &place)>;

/// The alternatives (separated by |) of a formula, each a conjunction (separated by &).
std::vector<Conjunction> priv_parse_formula(const Text &text, const Lookup &lookup);

/// The value of an arithmetic expression.
tensor::Expr priv_parse_expression(const Text &text, const Lookup &lookup);

/// The coefficients of an affine expression, per variable, and its constant.
struct Affine {
    std::map<int, double> a;
    double c = 0.0;
};

/// The coefficients of an expression, if it is affine as written.
std::optional<Affine> priv_affine(const tensor::Expr &e);

/// Whether two expressions are written the same.
bool priv_same(const tensor::Expr &a, const tensor::Expr &b);

/// The variables of an expression.
std::set<int> priv_variables(const tensor::Expr &e);

/// The names of the global variables; the index of a name is its variable in the expressions.
struct Names {
    std::vector<std::string> names;

    /// The index of a name, or -1.
    int find(const std::string &name) const;
    /// The index of a new variable: the name if it is free, else name + "_2", ...
    int add(const std::string &name);
};


// Components as written ---------------------------------------------------------------------------

/// A parameter of a component: a variable (an input if the file says that the component does not
/// control it), a constant or a label.
struct Parameter {
    std::string name;
    bool is_label = false;
    bool is_input = false;
};

/// A location as written.
struct LocationText {
    std::string id, name;
    Text flow, invariant;
};

/// A transition as written; source and target are positions in the list of locations.
struct TransitionText {
    int64_t source = 0, target = 0;
    Text label, guard, assignment;
};

/// A component inside a network: which one, its name there and the values of its parameters.
struct Bind {
    std::string component, as;
    std::vector<std::pair<std::string, Text>> map;
    Place place;
};

/// A component as written: a base component has locations, a network component binds.
struct Template {
    std::string id;
    Place place;
    std::vector<Parameter> parameters;
    std::vector<LocationText> locations;
    std::vector<TransitionText> transitions;
    std::vector<Bind> binds;
    bool hybrid =
        false; // whether its note says that it is a hybrid automaton, as cora2spaceex does
};

/// The components of a model, in the order of the file.
std::vector<Template> priv_templates(const XmlNode &root);


// Bound components --------------------------------------------------------------------------------

/// The assignment variable' = value.
struct Assignment {
    int variable;
    tensor::Expr value;
    Place place;
};

/// The condition f ~ 0, where ~ is <=, < (strict) or ==; `bare` is the variable that the condition
/// has alone on one side of ==, else -1.
struct Condition {
    tensor::Expr f;
    bool equality = false, strict = false;
    int bare = -1;
    Text source;
};

/// A transition of a bound component.
struct Jump {
    int64_t target;
    std::string label;
    std::vector<Condition> guard;
    std::vector<Assignment> reset;
    Place place;
};

/// A location of a bound component; `tuple` holds the locations of the components it is made of.
struct Mode {
    std::string name;
    std::vector<int64_t> tuple;
    std::vector<Assignment> flow;
    std::vector<Condition> invariant;
    std::vector<Jump> jumps;
    Place place;
};

/// A component with its variables bound to global ones; a product has several `parts`.
struct Instance {
    std::string name;
    std::vector<std::string> parts;
    std::vector<std::vector<std::string>> part_locations;
    std::vector<int> variables;
    std::vector<Mode> modes;
    std::set<int> declared_inputs; // inputs by declaration, whether a formula reads them or not
    bool hybrid = false;           // a hybrid automaton, also with one location and no jumps
};

/// The note of a component that cora2spaceex writes for an automaton of one location.
inline const std::string kHybridNote = "hybrid automaton";

/// The base components of the network `root`, their variables bound; `names` gets the variables,
/// those of the root first.
std::vector<Instance> priv_instantiate(const std::vector<Template> &templates, std::size_t root,
                                       Names &names);

/// The one automaton of all instances: a location per tuple of locations, shared labels jump
/// together. Its variables are ordered by their index, those of the root first.
Instance priv_product(const std::vector<Instance> &instances);


// Sorted components -------------------------------------------------------------------------------

/// A bound component with its variables sorted; output[l] holds the values of the outputs in
/// location l (none where it gives no value), free of outputs of its own.
struct Component {
    Instance automaton;
    std::vector<int> states, inputs, outputs;
    std::vector<std::vector<std::optional<tensor::Expr>>> output;
};

/// The components with their variables sorted and their own outputs substituted.
std::vector<Component> priv_classify(std::vector<Instance> instances, const Names &names);

/// The system of the components, with its names.
SpaceExModel priv_formalize(const std::vector<Component> &components, const Names &names,
                            const std::string &name, bool urgent);


// The cfg file ------------------------------------------------------------------------------------

/// The entries of a cfg file that CORA.cpp uses; empty where the file has none.
struct Config {
    Text system, initially, forbidden, time_horizon, sampling_time;
};

/// The entries of a cfg file.
Config priv_read_config(const std::string &file);

/// Puts the initial states, the inputs, the forbidden states and the times into the model.
void priv_apply_config(const Config &config, const std::vector<Component> &components,
                       const Names &names, SpaceExModel &model);

/// The set of the conditions over the n variables of `index`: a polytope, or a level set if one is
/// not affine.
Region priv_region(const std::vector<Condition> &conditions, const std::vector<int> &index,
                   int64_t n);

/// Whether f and g are written a - b and b - a.
bool priv_opposite(const tensor::Expr &f, const tensor::Expr &g);

/// The condition of a relation.
Condition priv_condition(const Relation &relation);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
