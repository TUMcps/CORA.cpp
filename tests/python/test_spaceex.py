"""test_spaceex - the SpaceEx converter from Python

The systems and names of the test models, the cfg file as arguments of reach, the outputs of a
location, systems written and read again, and the errors with file and line.
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Niklas Kochdumper, Maximilian Perschl, Mark Wetzlinger, Farah Atour
# CORA: converter/spaceex2cora/spaceex2cora.m
# CORA: converter/spaceex2cora/phase1/SX2structHA.m
# CORA: converter/spaceex2cora/phase1/step1/xml2struct.m
# CORA: converter/spaceex2cora/phase1/step2/ParseTemplates.m
# CORA: converter/spaceex2cora/phase1/step2/ComputeBaseComponent.m
# CORA: converter/spaceex2cora/phase1/step2/ComputeNetworkComponent.m
# CORA: converter/spaceex2cora/phase1/step2/CollectVariables.m
# CORA: converter/spaceex2cora/phase1/step2/AssignTemplate.m
# CORA: converter/spaceex2cora/phase1/step2/parseCondition.m
# CORA: converter/spaceex2cora/phase1/auxiliary/parseAssignment.m
# CORA: converter/spaceex2cora/phase1/auxiliary/splitByAmpersand.m
# CORA: converter/spaceex2cora/phase1/auxiliary/str2symbolic.m
# CORA: converter/spaceex2cora/phase1/step3/InstantiateComponents.m
# CORA: converter/spaceex2cora/phase1/step3/InstantiateBC.m
# CORA: converter/spaceex2cora/phase1/step3/InstantiateNC.m
# CORA: converter/spaceex2cora/phase1/step3/applyMappingToCondition.m
# CORA: converter/spaceex2cora/phase1/step3/applyMappingToEquation.m
# CORA: converter/spaceex2cora/phase1/step3/applyRenames.m
# CORA: converter/spaceex2cora/phase1/step3/resolveBinds.m
# CORA: converter/spaceex2cora/phase1/step4/createBClist.m
# CORA: converter/spaceex2cora/phase1/step4/ProductMerge.m
# CORA: converter/spaceex2cora/phase1/step4/automatonProduct.m
# CORA: converter/spaceex2cora/phase1/step5/classifyVariablesFlat.m
# CORA: converter/spaceex2cora/phase1/step5/classifyVariablesParallel.m
# CORA: converter/spaceex2cora/phase1/step5/applySymMapping.m
# CORA: converter/spaceex2cora/phase1/step5/eq2linSys.m
# CORA: converter/spaceex2cora/phase1/step5/eq2linSysFlat.m
# CORA: converter/spaceex2cora/phase1/step5/eq2set.m
# CORA: converter/spaceex2cora/phase1/step5/outputMatrices.m
# CORA: converter/spaceex2cora/phase1/step5/outputMatricesComp2Comp.m
# CORA: converter/spaceex2cora/phase1/step5/FormalizeBaseComponent.m
# CORA: converter/spaceex2cora/phase2/StructHA2file.m
# CORA: converter/spaceex2cora/phase2/data2NonLinSys.m
# CORA: converter/spaceex2cora/phase2/data2ParallelHA.m
# CORA: converter/spaceex2cora/phase3/parseSpaceExConfig.m
# CORA: converter/spaceex2cora/phase3/auxiliary/parseInitial.m
# CORA: converter/spaceex2cora/phase3/auxiliary/parseForbidden.m
# CORA: converter/cora2spaceex/cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_assignment_cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_flow_cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_guard_cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_headline_cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_hybrid_cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_invariant_cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_levelSet_cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_location_cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_parameter_cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_polytope_cora2spaceex.m
# CORA: converter/cora2spaceex/private/priv_transition_cora2spaceex.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import cora
import numpy as np


D = cora.dynamics
S = cora.sets
DATA = Path(__file__).parents[1] / "data" / "spaceex"


def load(model, **options):
    """The model of the test data, its notes about ignored conditions not shown."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return D.spaceex2cora(str(DATA / f"{model}.xml"), **options)


class TestRead(unittest.TestCase):
    """spaceex2cora."""

    def test_systems(self):
        linear = load("test_linear2")
        self.assertIsInstance(linear.system, D.LinearSys)
        np.testing.assert_allclose(linear.system.A, [[2, 1], [4, -3]])
        np.testing.assert_allclose(linear.system.B, [[0.5], [-0.25]])
        self.assertEqual((linear.states, linear.inputs), (["x1", "x2"], ["u1"]))
        self.assertFalse(hasattr(linear, "c"))
        self.assertIsInstance(load("test_nonlinear1").system, D.NonlinearSys)
        self.assertIsInstance(load("test_hybrid_flat_fourloc").system, D.HybridAutomaton)
        network = load("test_hybrid_parallel_twocomp2")
        self.assertIsInstance(network.system, D.ParallelHybridAutomaton)
        self.assertEqual(network.components[1].outputs, ["y2", "y3"])
        self.assertEqual(network.components[0].name, "system.cont1_1")
        flat = load("test_hybrid_parallel_twocomp2", parallel=False, name="flat")
        self.assertIsInstance(flat.system, D.HybridAutomaton)
        self.assertEqual((flat.name, len(flat.system.locations)), ("flat", 4))

    def test_reference(self):
        # the matrices that CORA builds for the four locations of a flat automaton
        with open(DATA / "reference" / "test_hybrid_flat_fourloc_flat.json", encoding="utf-8") as file:
            theirs = json.load(file)["system"]["locations"]
        for mine, other in zip(load("test_hybrid_flat_fourloc").system.locations, theirs, strict=True):
            self.assertEqual(mine.name, other["name"])
            np.testing.assert_allclose(np.ravel(mine.flow.A), other["flow"]["A"]["data"])
            np.testing.assert_allclose(mine.c, other["flow"]["c"]["data"])
            targets = [t["target"] - 1 for t in other["transitions"]]
            self.assertEqual([t.target for t in mine.transitions], targets)

    def test_config(self):
        m = load("hybrid_bball", cfg_file=str(DATA / "bball.cfg"))
        self.assertEqual((m.t_final, m.sampling_time, m.start_locations), (40.0, 0.1, []))
        np.testing.assert_allclose(m.initial_set.inf, [10, 0])
        np.testing.assert_allclose(m.initial_set.sup, [10.2, 0])
        self.assertIsNone(m.input_set)
        # the specifications go into reach as they are
        R = m.system.reach(S.Zonotope(m.initial_set), t_final=0.5, time_step=0.1, specs=m.specs)
        self.assertTrue(R.verified)

    def test_urgent(self):
        # a location without an invariant: a run may stay beyond the guard x >= 5, or has to jump there
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "stay.xml"
            file.write_text('<?xml version="1.0"?><sspaceex><component id="c">'
                            '<param name="x" type="real" local="false" d1="1" d2="1" dynamics="any"/>'
                            '<location id="1" name="a"><flow>x\' == 1</flow></location>'
                            '<location id="2" name="b"><flow>x\' == -1</flow></location>'
                            '<transition source="1" target="2"><guard>x &gt;= 5</guard></transition>'
                            '</component></sspaceex>', encoding="utf-8")
            for urgent in (False, True):
                system = D.spaceex2cora(str(file), urgent=urgent).system
                self.assertEqual(bool(system.locations[0].invariant.contains(np.array([6.0]))), not urgent)
                # from x = 0 at rate 1: the jump is in the set in both cases, staying until x = 8 in one
                R = system.reach(S.Zonotope(S.Interval([0.0], [0.1])), t_final=8.0, time_step=0.1,
                                 guard_intersect="nondet_guard")
                reached = max(float(np.max(R0.interval().sup)) for R0 in R.branches[0].time_interval)
                self.assertGreater(len(R.branches), 1)
                self.assertEqual(reached >= 8.0, not urgent)

    def test_offset(self):
        # x' = -x + 1: the set of the system as returned holds 1 + (x0 - 1) exp(-t)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "offset.xml"
            file.write_text(
                '<sspaceex><component id="c"><param name="x" type="real" local="false"/>'
                "<location id=\"1\"><flow>x' == -x + 1</flow></location></component></sspaceex>",
                encoding="utf-8",
            )
            system = D.spaceex2cora(str(file)).system
        self.assertIsInstance(system, D.HybridAutomaton)
        R = system.reach(S.Zonotope([0.05], [[0.05]]), t_final=2.0, time_step=0.1)
        sets = R.branches[0].time_interval
        self.assertEqual(len(sets), 20)
        for k, Z in enumerate(sets):
            for x0 in (0.0, 0.1):
                self.assertTrue(Z.contains([1 + (x0 - 1) * np.exp(-0.1 * (k + 0.5))]))

    def test_errors(self):
        # a missing file, a broken one, and an unknown root
        with self.assertRaisesRegex(cora.errors.FileNotFound, "missing.xml"):
            D.spaceex2cora("missing.xml")
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "broken.xml"
            file.write_text("<sspaceex>\n<component>", encoding="utf-8")
            message = "broken.xml:2: <component> is not closed"
            with self.assertRaisesRegex(cora.errors.ConverterIssue, message):
                D.spaceex2cora(str(file))
        with self.assertRaisesRegex(cora.errors.ConverterIssue, "no component 'motor'"):
            load("test_linear1", root_id="motor")


class TestWrite(unittest.TestCase):
    """cora2spaceex."""

    def again(self, system):
        # the system that comes back from a file of its own
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            file = str(Path(folder) / "model.xml")
            D.cora2spaceex(system, file)
            return D.spaceex2cora(file)

    def test_linear(self):
        # every digit of a random system, with its names
        rng = np.random.default_rng(4)
        A, B, c = rng.random((2, 2)), rng.random((2, 3)), rng.random(2)
        back = self.again(D.SpaceExModel(D.LinearSys(A, B), states=["p", "v"], inputs=["a", "b", "d"]))
        np.testing.assert_array_equal(back.system.A, A)
        np.testing.assert_array_equal(back.system.B, B)
        # an offset stands in the one location of an automaton
        whole = S.Polytope(np.zeros((0, 2)), np.zeros(0))
        automaton = D.HybridAutomaton("m", [D.Location("a", whole, [], D.LinearSys(A, B), c)])
        location = self.again(automaton).system.locations[0]
        np.testing.assert_array_equal(location.c, c)
        np.testing.assert_array_equal(location.flow.A, A)
        self.assertEqual(self.again(D.LinearSys(A, B)).states, ["x1", "x2"])

    def test_names(self):
        for name in ("test_nonlinear2", "test_hybrid_flat_twoloc1", "test_hybrid_parallel_threecomp"):
            model = load(name)
            back = self.again(model)
            self.assertEqual((back.states, back.inputs), (model.states, model.inputs))
            self.assertIs(type(back.system), type(model.system))


class TestLocationOutput(unittest.TestCase):
    """Location.with_output."""

    def test_output(self):
        network = load("test_hybrid_parallel_twocomp2").system
        location = network.components[0].locations[0]
        self.assertEqual(len(location.output), 1)
        self.assertEqual(len(location.with_output(location.output * 2).output), 2)
        with self.assertRaises(cora.errors.WrongValue):
            location.with_output([])


if __name__ == "__main__":
    unittest.main()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
