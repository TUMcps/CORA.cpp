// test_spaceex_spaceex2cora_errors - broken SpaceEx files are errors that say where and what
//
// Every error names the file, the line and the fault; none is a crash, whatever the file holds.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: converter/spaceex2cora/spaceex2cora.m
// CORA: converter/spaceex2cora/phase1/SX2structHA.m
// CORA: converter/spaceex2cora/phase1/step1/xml2struct.m
// CORA: converter/spaceex2cora/phase1/step2/ParseTemplates.m
// CORA: converter/spaceex2cora/phase1/step2/ComputeBaseComponent.m
// CORA: converter/spaceex2cora/phase1/step2/ComputeNetworkComponent.m
// CORA: converter/spaceex2cora/phase1/step2/CollectVariables.m
// CORA: converter/spaceex2cora/phase1/step2/AssignTemplate.m
// CORA: converter/spaceex2cora/phase1/step2/parseCondition.m
// CORA: converter/spaceex2cora/phase1/auxiliary/parseAssignment.m
// CORA: converter/spaceex2cora/phase1/auxiliary/splitByAmpersand.m
// CORA: converter/spaceex2cora/phase1/auxiliary/str2symbolic.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateComponents.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateBC.m
// CORA: converter/spaceex2cora/phase1/step3/InstantiateNC.m
// CORA: converter/spaceex2cora/phase1/step3/applyMappingToCondition.m
// CORA: converter/spaceex2cora/phase1/step3/applyMappingToEquation.m
// CORA: converter/spaceex2cora/phase1/step3/applyRenames.m
// CORA: converter/spaceex2cora/phase1/step3/resolveBinds.m
// CORA: converter/spaceex2cora/phase1/step4/createBClist.m
// CORA: converter/spaceex2cora/phase1/step4/ProductMerge.m
// CORA: converter/spaceex2cora/phase1/step4/automatonProduct.m
// CORA: converter/spaceex2cora/phase1/step5/classifyVariablesFlat.m
// CORA: converter/spaceex2cora/phase1/step5/classifyVariablesParallel.m
// CORA: converter/spaceex2cora/phase1/step5/applySymMapping.m
// CORA: converter/spaceex2cora/phase1/step5/eq2linSys.m
// CORA: converter/spaceex2cora/phase1/step5/eq2linSysFlat.m
// CORA: converter/spaceex2cora/phase1/step5/eq2set.m
// CORA: converter/spaceex2cora/phase1/step5/outputMatrices.m
// CORA: converter/spaceex2cora/phase1/step5/outputMatricesComp2Comp.m
// CORA: converter/spaceex2cora/phase1/step5/FormalizeBaseComponent.m
// CORA: converter/spaceex2cora/phase2/StructHA2file.m
// CORA: converter/spaceex2cora/phase2/data2NonLinSys.m
// CORA: converter/spaceex2cora/phase2/data2ParallelHA.m
// CORA: converter/spaceex2cora/phase3/parseSpaceExConfig.m
// CORA: converter/spaceex2cora/phase3/auxiliary/parseInitial.m
// CORA: converter/spaceex2cora/phase3/auxiliary/parseForbidden.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/rng.h"
#include "spaceex_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A file, the identifier of its error, and a part of the message.
struct Case {
    std::string text;
    Error::Id id;
    std::string message;
};

/// A model of one component with the content.
std::string model(const std::string &content) {
    return "<sspaceex>\n<component id=\"c\">\n<param name=\"x\" type=\"real\" local=\"false\"/>\n" +
           content + "</component>\n</sspaceex>\n";
}

/// The same with one location and a flow.
std::string flow(const std::string &text) {
    return model("<location id=\"1\"><flow>" + text + "</flow></location>\n");
}

/// Checks the cases as xml files.
void refused(const std::vector<Case> &cases) {
    for (const Case &c : cases) {
        const test::TempFile file("broken.xml", c.text);
        check(raises([&] { spaceex2cora(file.path()); }, c.id, c.message), c.message);
    }
}

/// Texts that are no XML.
void check_broken_xml() {
    const Error::Id issue = Error::converter_issue;
    refused({{"", issue, "broken.xml:1: the file holds no XML element"},
             {"plain text", issue, "no XML element"},
             {"<sspaceex>\n<component id=\"a\">", issue, ":2: <component> is not closed"},
             {"<sspaceex>\n</component>", issue, ":2: </component> does not close <sspaceex>"},
             {"<sspaceex a=1>", issue, "needs a value in quotes"},
             {"<sspaceex a=\"1\" a=\"2\">", issue, "has the attribute 'a' twice"},
             {"<sspaceex a=\"1", issue, "the value of the attribute 'a' is not closed"},
             {"<sspaceex", issue, "the file ends inside an element"},
             {"<sspaceex/><more/>", issue, "goes on after the end of <sspaceex>"},
             // parts that are not closed, and entities
             {"<!-- no end", issue, "the comment is not closed"},
             {"<sspaceex><![CDATA[ x </sspaceex>", issue, "the CDATA section is not closed"},
             {flow("x' == 1 &amp; x' == 2"), issue, "assigns a variable twice"},
             {"<sspaceex>a && b</sspaceex>", issue, "a single '&' must be written as &amp;"},
             {"<sspaceex>&more;</sspaceex>", issue, "unknown entity '&more;'"},
             {"<sspaceex>&#xFFFFFFF;</sspaceex>", issue, "unknown entity"},
             {"<!DOCTYPE a [<!ENTITY b SYSTEM \"/etc/passwd\">]><sspaceex/>", Error::not_supported,
              "a document type"}});
    std::string deep;
    for (int i = 0; i < 100000; ++i) {
        deep += "<a>";
    }
    refused({{deep, issue, "nested deeper than 64"}});
}

/// Files that are XML, but no SpaceEx model.
void check_broken_models() {
    const Error::Id issue = Error::converter_issue;
    const std::string loc = "<location id=\"1\" name=\"on\"><flow>x' == 1</flow></location>\n";
    refused(
        {{"<sbml/>", issue, "the root element is <sbml>"},
         {"<sspaceex/>", issue, "the file defines no component"},
         {"<sspaceex><component/></sspaceex>", issue, "<component> has no attribute 'id'"},
         {model(""), issue, "'c' has neither locations nor components"},
         {model(loc + "<bind component=\"c\" as=\"d\"/>"), issue, "both locations and components"},
         {model(loc + "<transition source=\"1\" target=\"7\"/>"), issue,
          ":5: a transition of 'c' names the location 7"},
         {model("<bind component=\"motor\" as=\"m\"/>"), issue,
          ":4: the component 'motor' is not defined"},
         {model("<bind component=\"c\" as=\"m\"/>"), issue, "contains itself"},
         {"<sspaceex><component id=\"c\"><param name=\"v\" type=\"real\" local=\"false\" "
          "d1=\"3\"/></component></sspaceex>",
          Error::not_supported, "'v' is a vector or matrix (d1 = 3)"}});
    // binds of a second component
    const auto net = [&](const std::string &map) {
        return "<sspaceex><component id=\"c\"><param name=\"x\" type=\"real\" local=\"false\"/>" +
               loc + "</component>\n<component id=\"n\"><param name=\"z\" type=\"real\" " +
               "local=\"false\"/><bind component=\"c\" as=\"d\">" + map +
               "</bind></component></sspaceex>";
    };
    refused({{net("<map key=\"y\">z</map>"), issue, "'c' has no parameter 'y'"},
             {net("<map key=\"x\">w</map>"), issue, "the variable 'w' is no parameter of"},
             {net("<map key=\"x\">3</map>"), issue, "changes a parameter that is bound"}});
    const test::TempFile file("good.xml", model(loc));
    check(raises([&] { spaceex2cora(file.path(), true, "motor"); }, issue, "no component 'motor'"),
          "an unknown root");
    check(raises([&] { spaceex2cora("/no/such/file.xml"); }, Error::file_not_found,
                 "/no/such/file.xml"),
          "a missing file");
    check(raises([&] { spaceex2cora(""); }, Error::wrong_value, "the path of a SpaceEx model"),
          "no name of a file");
}

/// Formulas that are none.
void check_broken_formulas() {
    const Error::Id issue = Error::converter_issue, unsupported = Error::not_supported;
    refused({{flow("x' == 1 +"), issue, ":4: a term is missing at the end in 'x' == 1 +'"},
             {flow("x' == \n 2x"), issue, ":5: not a number (a product needs a '*')"},
             {flow("x' == (1 + x"), issue, "')' is missing"},
             {flow("x' == 1 x"), issue, "unexpected 'x'"},
             {flow("x' == * 2"), issue, "a term is expected before '*'"},
             {flow("x'"), issue, "a comparison (<=, <, >=, >, ==) is missing"},
             {flow("x' == y"), issue, "the variable 'y' is no parameter of the component 'c'"},
             {flow("x' == x/0"), issue, "a division by zero"},
             {flow("x == 1"), issue, "without a prime"},
             {flow("x' &lt;= 1"), unsupported, "gives a range"},
             {flow("x' == 1 | x' == 2"), unsupported, "alternatives (|)"},
             {flow("x' == abs(x)"), unsupported, "the function 'abs' is not supported (known: pow"},
             {flow("x' == x^x"), unsupported, "a power needs a constant exponent"},
             {flow("x' == 1 + x'"), unsupported, "a primed variable must stand alone"},
             {flow("x' == " + std::string(300, '(') + "x"), issue, "nested deeper than 200"},
             {flow("loc(c) == on"), unsupported, "loc(...) stands in the flow"},
             {model("<location id=\"1\"><invariant>x' == 1</invariant></location>"), issue,
              "a primed variable stands in the invariant"}});
}

/// Two components that change one variable are no parallel automata; as a product they must agree.
void check_shared_states() {
    const auto net = [](const std::string &second) {
        return "<sspaceex><component id=\"a\"><param name=\"x\" type=\"real\" local=\"false\"/>"
               "<location id=\"1\"><flow>x' == 1</flow></location></component><component id=\"b\">"
               "<param name=\"x\" type=\"real\" local=\"false\"/><location id=\"1\"><flow>x' == " +
               second +
               "</flow></location></component><component id=\"n\"><param name=\"x\" type=\"real\" "
               "local=\"false\"/><bind component=\"a\" as=\"a\"><map key=\"x\">x</map></bind>"
               "<bind component=\"b\" as=\"b\"><map "
               "key=\"x\">x</map></bind></component></sspaceex>";
    };
    const test::TempFile same("same.xml", net("1")), other("other.xml", net("2"));
    check(raises([&] { spaceex2cora(same.path()); }, Error::converter_issue,
                 "both change the variable 'x': convert with parallel = false"),
          "one state in two components");
    check(spaceex2cora(same.path(), false).states.size() == 1, "the same flow twice is one");
    check(raises([&] { spaceex2cora(other.path(), false); }, Error::converter_issue,
                 "different values"),
          "contradicting flows");
}

/// An undeclared variable that gives an output its value is an input of the flow that reads it.
void check_undeclared_input() {
    const test::TempFile file(
        "undeclared.xml",
        model("<param name=\"y\" type=\"real\" local=\"false\"/><location id=\"1\">"
              "<invariant>y == 2*w &amp; x &lt;= 3</invariant><flow>x' == y</flow>"
              "</location>\n"));
    const SpaceExModel m = spaceex2cora(file.path());
    check(m.states == std::vector<std::string>{"x"} && m.inputs == std::vector<std::string>{"w"},
          "an undeclared variable behind an output");
}

/// A file with random damage is read or refused, never a crash or another exception.
void check_damaged_files(const std::string &name, int tries) {
    const std::string good = test::read_text(test::data_file(name + ".xml"));
    Rng rng(4);
    for (int k = 0; k < tries; ++k) {
        std::string text = good;
        const auto at = std::size_t(rng.uniform(0, double(good.size() - 1)));
        // cut the end, change one character, or drop a piece
        if (k % 3 == 0) {
            text.resize(at);
        } else if (k % 3 == 1) {
            text[at] = "<>&\"'()=x0 "[std::size_t(rng.uniform(0, 10.99))];
        } else {
            text.erase(at, std::size_t(rng.uniform(1, 200)));
        }
        const test::TempFile file("damaged.xml", text);
        try {
            spaceex2cora(file.path(), k % 2 == 0);
        } catch (const Error &) {
            continue; // refused with a message
        }
    }
    check(true, "damaged files");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    set_warning_handler([](const Message &) {});
    check_broken_xml();
    check_broken_models();
    check_broken_formulas();
    check_shared_states();
    check_undeclared_input();
    check_damaged_files("test_hybrid_parallel_twocomp1", 200);
    if (test::long_tier()) {
        for (const char *name :
             {"test_hybrid_parallel_twocomp1", "test_hybrid_parallel_emptycomp",
              "test_hybrid_flat_twoloc4", "test_nonlinear2", "lowpass_parallel"}) {
            check_damaged_files(name, 3000);
        }
    }
    return test::finish("spaceex2cora: wrong inputs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
