// test_spaceex_spaceex2cora_config - the sets, locations and times of a cfg file
//
// Random intervals come back exactly. The cases of CORA's tests parseConfig, parseInitial and
// parseForbidden, the last line of a file, values over several lines, locations of a flat, a
// parallel and a product automaton, and faults.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Maximilian Perschl
// CORA: converter/spaceex2cora/phase3/parseSpaceExConfig.m
// CORA: converter/spaceex2cora/phase3/auxiliary/parseInitial.m
// CORA: converter/spaceex2cora/phase3/auxiliary/parseForbidden.m
// PROPERTY: converter/spaceex2cora/phase3/parseSpaceExConfig.m
// PROPERTY: converter/spaceex2cora/phase3/auxiliary/parseInitial.m
// PROPERTY: converter/spaceex2cora/phase3/auxiliary/parseForbidden.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/specification.h"
#include "spaceex_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::specification::SpecType;
using test::check;
using test::close;
using test::raises;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The states x and v with an input u, and two locations.
const char *const kModel =
    "<sspaceex><component id=\"comp1\"><param name=\"x\" type=\"real\" local=\"false\"/>"
    "<param name=\"v\" type=\"real\" local=\"false\"/><param name=\"u\" type=\"real\" "
    "local=\"false\"/><location id=\"1\" name=\"loc1\"><flow>x' == v &amp; v' == u</flow>"
    "</location><location id=\"2\" name=\"loc2\"><flow>x' == v &amp; v' == u</flow></location>"
    "<transition source=\"1\" target=\"2\"><guard>x >= "
    "1</guard></transition></component></sspaceex>";

/// The model with the text of a cfg file.
SpaceExModel with_config(const std::string &text) {
    const test::TempFile xml("config.xml", kModel), cfg("config.cfg", text);
    return spaceex2cora(xml.path(), true, "", cfg.path());
}

/// Whether the text of a cfg file is refused with the message.
bool refused(const std::string &text, Error::Id id, const std::string &message) {
    return raises([&] { with_config(text); }, id, message);
}

/// CORA's parseConfig: the bouncing ball with its cfg file.
void cora_parse_config() {
    const SpaceExModel m =
        spaceex2cora(test::data_file("hybrid_bball.xml"), true, "", test::data_file("bball.cfg"));
    check(m.t_final == 40.0 && m.sampling_time == 0.1, "the times");
    check(m.initial_set && close(m.initial_set->inf(), {10, 0}) &&
              close(m.initial_set->sup(), {10.2, 0}) && !m.input_set,
          "the initial set");
    check(m.specs.size() == 1 && m.specs[0].locations.empty() && m.start_locations.empty() &&
              m.specs[0].spec.type() == SpecType::unsafe_set,
          "one unsafe set everywhere");
    const auto &unsafe = dynamic_cast<const Polytope &>(*m.specs[0].spec.set());
    check(test::same_polytope(unsafe, Polytope(Tensor::from_data({-1, 0}, {1, 2}), vec({-100}))),
          "x1 >= 100");
}

/// CORA's parseInitial, its strict bounds and conditions on two variables.
void initial_sets() {
    const SpaceExModel m =
        with_config("initially = \"10<=x<=10.2 & \n v==0 & u == 2*5 & loc(comp1)==loc2\"");
    check(close(m.initial_set->inf(), {10, 0}) && close(m.initial_set->sup(), {10.2, 0}),
          "a value over two lines");
    check(m.input_set && close(m.input_set->inf(), {10.0}), "the input");
    check(m.start_locations == std::vector<int64_t>{1}, "the initial location");
    const SpaceExModel n =
        with_config("initially = \"x > 1 & 3 >= x & -2*v <= 4 & comp1.v < 1 & u==0 & x < v\"");
    check(close(n.initial_set->inf(), {1, -2}) && close(n.initial_set->sup(), {3, 1}),
          "bounds in several terms, x < v ignored");
    // sets that are empty, unbounded or no interval
    const Error::Id issue = Error::converter_issue;
    check(refused("initially = \"10<=x<=10.2 & u==0\"", issue, "gives no bounds for 'v'"),
          "a state without bounds");
    check(refused("\ninitially = \"x==1 & x==2 & v==0 & u==0\"", issue,
                  "config.cfg:2: the bounds of 'x' contradict"),
          "contradicting bounds");
    check(refused("initially = \"y==1\"", issue, "no variable 'y'"), "an unknown variable");
    check(refused("initially = \"1==2\"", issue, "holds nowhere"), "an empty set");
    check(refused("initially = \"x==1 | x==2\"", Error::not_supported, "alternatives"),
          "a union of initial sets");
    check(refused("initially = \"x==1 & v==0 & u==0 & loc(comp1)==loc1 & loc(comp1)==loc2\"", issue,
                  "two locations"),
          "two initial locations");
}

/// Property: a random interval comes back exactly as the initial and as the forbidden set.
void random_intervals() {
    Rng rng(4);
    const auto text = [](double a) { return test::digits(a); };
    for (int k = 0; k < 20; ++k) {
        const double a = rng.uniform(-5, 0), b = rng.uniform(0, 5), t = rng.uniform(1, 9);
        const std::string box = text(a) + " <= x & x <= " + text(b) + " & v == " + text(t);
        const SpaceExModel m = with_config("initially = \"" + box + " & u == 0\"\nforbidden = \"" +
                                           box + "\"\ntime-horizon = " + text(t));
        check(m.initial_set->inf().data() == std::vector<double>({a, t}) &&
                  m.initial_set->sup().data() == std::vector<double>({b, t}) && m.t_final == t,
              "the interval");
        const ContSet &unsafe = *m.specs[0].spec.set();
        check(unsafe.contains(vec({a, t})).all() && unsafe.contains(vec({b, t})).all() &&
                  !unsafe.contains(vec({b + 0.01, t})).all() &&
                  !unsafe.contains(vec({a, t + 0.01})).all(),
              "the forbidden set");
    }
}

/// CORA's parseForbidden with its locations; CORA refuses the nonlinear case.
void forbidden_states() {
    const auto set = [](const SpaceExModel &m, std::size_t i) -> const ContSet & {
        return *m.specs.at(i).spec.set();
    };
    const auto inside = [&](const SpaceExModel &m, std::size_t i, const std::vector<double> &x) {
        return set(m, i).contains(vec(x)).all();
    };
    const SpaceExModel a = with_config("forbidden = \"x>=10&v==30\"");
    check(inside(a, 0, {11, 30}) && !inside(a, 0, {9, 30}) && !inside(a, 0, {11, 31}),
          "an inequality and an equality");
    const SpaceExModel b =
        with_config("forbidden = \"x>=10&loc(comp1)=loc1|x==30&loc(comp1)=loc2 | loc()==loc2\"");
    check(b.specs.size() == 3 && b.specs[0].locations == std::vector<int64_t>{0} &&
              b.specs[1].locations == std::vector<int64_t>{1},
          "a set per alternative, each in its location");
    check(inside(b, 1, {30, 5}) && !inside(b, 1, {29, 5}), "x == 30");
    check(b.specs[2].locations == std::vector<int64_t>{1} && inside(b, 2, {-7, 3}),
          "a location alone is forbidden as a whole");
    // a nonlinear condition and one with parentheses
    const SpaceExModel c = with_config("forbidden = \"x^2>=10\"");
    check(dynamic_cast<const LevelSet *>(&set(c, 0)) != nullptr && inside(c, 0, {4, 0}) &&
              !inside(c, 0, {3, 0}),
          "a nonlinear set");
    const SpaceExModel d = with_config("forbidden = \"(x >= 1 | v >= 1) & x <= 5\"");
    check(d.specs.size() == 2 && inside(d, 1, {0, 1}) && !inside(d, 1, {6, 1}), "parentheses");
    check(with_config("forbidden = \"\"").specs.empty(), "nothing is forbidden");
    // names that the model does not have
    check(refused("forbidden = \"loc(comp2)==loc1\"", Error::converter_issue, "no component"),
          "an unknown component");
    check(refused("forbidden = \"loc(comp1)==loc3\"", Error::converter_issue, "no location 'loc3'"),
          "an unknown location");
    check(refused("forbidden = \"u >= 1\"", Error::not_supported, "'u', which is no state"),
          "a forbidden input");
}

/// The locations of a network: the location indices of the parallel automaton, the numbers of the
/// product.
void network_locations() {
    const test::TempFile cfg("network.cfg",
                             "forbidden = \"loc(cont1_1)==loc2 & x3 >= 0\"\nsystem = \"system\"\n"
                             "initially = \"x1==0 & x2==0 & x3==0 & x4==0 & x5==0 & "
                             "loc(cont1_1)==loc2 & loc(system.cont2_1)==loc1\"");
    const std::string xml = test::data_file("test_hybrid_parallel_twocomp1.xml");
    const SpaceExModel parallel = spaceex2cora(xml, true, "", cfg.path());
    const auto &PHA = std::get<ParallelHybridAutomaton>(parallel.system);
    check(parallel.start_locations == std::vector<int64_t>({1, 0}), "a location per component");
    check(parallel.specs[0].locations ==
              std::vector<int64_t>({PHA.location_index({1, 0}), PHA.location_index({1, 1})}),
          "the location indices with component 0 in loc2");
    const SpaceExModel flat = spaceex2cora(xml, false, "", cfg.path());
    check(flat.start_locations == std::vector<int64_t>{2} &&
              flat.specs[0].locations == std::vector<int64_t>({2, 3}),
          "loc2 X loc1 and loc2 X loc2 of the product");
}

/// The form of the file: comments, other entries, the last line (which CORA loses) and faults.
void file_format() {
    const SpaceExModel m =
        with_config("# a comment\n\nscenario = \"supp\"\r\ntime-horizon = 4e1 # s\n"
                    "sampling-time = 0.5");
    check(m.t_final == 40.0 && m.sampling_time == 0.5, "the last line without a line break");
    const Error::Id issue = Error::converter_issue;
    check(refused("\nnonsense", issue, "config.cfg:2: a line must be 'key = value'"), "no value");
    check(refused("initially = \"x==1", issue, "the quote of this value is not closed"), "a quote");
    check(refused("time-horizon = -1", issue, "must be a positive number"), "a negative time");
    check(refused("time-horizon = soon", issue, "a number is expected, got 'soon'"), "a word");
    check(raises([&] { spaceex2cora(test::data_file("hybrid_bball.xml"), true, "", "/no.cfg"); },
                 Error::file_not_found, "/no.cfg"),
          "a missing cfg file");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    set_warning_handler([](const Message &) {});
    cora_parse_config();
    initial_sets();
    random_intervals();
    forbidden_states();
    network_locations();
    file_format();
    return test::finish("spaceex2cora: the cfg file");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
