"""test_display - every set, system and reachable set as its block, its JSON object and its code

The block that str() prints, the short repr, the HTML of Jupyter and the JSON object; the Python code
of print_code evaluates to the same object (the same JSON, bit for bit), and the MATLAB code calls
CORA's constructor.
"""

# Authors:       Claude Opus 5.5
# Written:       14-December-2026
# Last update:   14-December-2026
# Reviewed:      ---

# CORA authors: Matthias Althoff, Mark Wetzlinger, Tobias Ladner
# CORA: contSet/@contSet/display.m
# CORA: contSet/@zonotope/display.m
# CORA: contSet/@contSet/printSet.m
# CORA: contSet/@contSet/getPrintSetInfo.m
# CORA: contSet/@capsule/getPrintSetInfo.m
# CORA: contSet/@conPolyZono/display.m
# CORA: contSet/@conPolyZono/getPrintSetInfo.m
# CORA: contSet/@conZonotope/getPrintSetInfo.m
# CORA: contSet/@ellipsoid/getPrintSetInfo.m
# CORA: contSet/@emptySet/getPrintSetInfo.m
# CORA: contSet/@fullspace/getPrintSetInfo.m
# CORA: contSet/@interval/getPrintSetInfo.m
# CORA: contSet/@polyZonotope/getPrintSetInfo.m
# CORA: contSet/@polygon/getPrintSetInfo.m
# CORA: contSet/@polytope/getPrintSetInfo.m
# CORA: contSet/@zonoBundle/getPrintSetInfo.m
# CORA: contSet/@zonotope/getPrintSetInfo.m
# CORA: matrixSet/@intervalMatrix/getPrintSetInfo.m
# CORA: contDynamics/@contDynamics/display.m
# CORA: contDynamics/@contDynamics/getPrintSystemInfo.m
# CORA: contDynamics/@contDynamics/printSystem.m
# CORA: contDynamics/@linearSys/getPrintSystemInfo.m
# CORA: contDynamics/@linearSysDT/display.m
# CORA: contDynamics/@linearSysDT/getPrintSystemInfo.m
# CORA: contDynamics/@linParamSys/display.m
# CORA: contDynamics/@linParamSys/getPrintSystemInfo.m
# CORA: contDynamics/@linearARX/display.m
# CORA: contDynamics/@linearARX/getPrintSystemInfo.m
# CORA: contDynamics/@nonlinearSys/display.m
# CORA: contDynamics/@nonlinearSys/getPrintSystemInfo.m
# CORA: contDynamics/@nonlinearSysDT/display.m
# CORA: contDynamics/@nonlinearSysDT/getPrintSystemInfo.m
# CORA: nn/@neuralNetwork/display.m
# CORA: specification/@specification/printSpec.m
# CORA: global/classes/@trajectory/printTrajectory.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import unittest

import cora
import numpy as np


def _objects():
    """One object of every class that code can build, with its MATLAB code."""
    sets, dyn = cora.sets, cora.dynamics
    Z = sets.Zonotope(np.array([1.0, 0.0]), np.array([[1.0, 0.0], [0.5, 1.0], [0.0, 0.2]]))
    return [
        # the sets
        (Z, "Z = zonotope([1; 0], [1 0.5 0; 0 1 0.2]);"),
        (sets.Zonotope(np.array([0.1, 1 / 3]), np.array([[1e-17, 2.5e300]])), None),
        (sets.Zonotope.matrix(np.eye(2), 0.1 * np.ones((1, 2, 2))), None),
        (sets.Interval(np.array([-1.0, 0.0]), np.array([1.0, np.inf])), "I = interval([-1; 0], [1; Inf]);"),
        (sets.Interval.matrix(np.array([[-1.0, 0.0]]), np.array([[1.0, 2.0]])), None),
        (sets.Interval.empty(2), "I = interval.empty(2);"),
        (sets.Capsule(np.array([1.0, 2.0]), np.array([3.0, 4.0]), 0.5), "C = capsule([1; 2], [3; 4], 0.5);"),
        (sets.ConZonotope(np.zeros(2), np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), np.ones((1, 3)),
                          np.ones(1)),
         "cz = conZonotope([0; 0], [1 0 1; 0 1 1], [1 1 1], 1);"),
        (sets.Ellipsoid(np.array([1.0, 0.0]), np.diag([2.0, 1.0])), None),
        (sets.EmptySet(2), "O = emptySet(2);"),
        (sets.Fullspace(3), "fs = fullspace(3);"),
        (sets.Polytope(np.vstack([np.eye(2), -np.eye(2)]), np.ones(4)), None),
        (sets.Polytope(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])), "P = polytope([0 1 0; 0 0 1]);"),
        (sets.PolyZonotope(np.zeros(2), np.eye(2), np.array([[0.5, 0.5]]), np.array([[1, 1], [0, 2]]),
                           [1, 2]),
         "pz = polyZonotope([0; 0], [1 0; 0 1], [0.5; 0.5], [1 1; 0 2], [1; 2]);"),
        (sets.ZonoBundle([Z, Z + np.array([1.0, 0.0])]), None),
        (sets.Polygon(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])), None),
        # the systems
        (dyn.LinearSys(np.array([[0.0, 1.0], [-1.0, -0.5]]), np.array([[0.0], [1.0]])),
         "sys = linearSys([0 1; -1 -0.5], [0; 1]);"),
        (dyn.LinearSys(np.eye(2), np.ones((2, 1)), np.ones((1, 2))),
         "sys = linearSys([1 0; 0 1], [1; 1], [], [1 1]);"),
        (dyn.LinearSysDT(np.array([[1.0, 0.1], [0.0, 1.0]]), 0.1),
         "sys = linearSysDT([1 0.1; 0 1], [], [], [], [], [], [], [], 0.1);"),
        (dyn.LinParamSys(sets.Zonotope.matrix(-np.eye(2), 0.1 * np.ones((1, 2, 2))), c=np.zeros(2)), None),
    ]


def _namespace():
    """The names that the printed Python code uses."""
    return {**vars(cora.sets), **vars(cora.dynamics), "np": np}


class Display(unittest.TestCase):
    # str is the block, repr its header, Jupyter the HTML, and the JSON object is the data
    def test_the_forms_of_every_object(self):
        for obj, _ in _objects():
            with self.subTest(repr(obj)):
                header = repr(obj)[1:-1]
                self.assertTrue(repr(obj).startswith("<") and repr(obj).endswith(">"))
                self.assertTrue(str(obj).startswith(header))
                self.assertTrue(obj._repr_html_().startswith("<pre>"))
                record = json.loads(obj.to_json())
                self.assertEqual(record["kind"], "object")
                self.assertEqual(f"{record['type']} ({record['summary']})", header)
                self.assertEqual(cora.to_json(obj), obj.to_json())

    # the block of the issue, the same as C++ prints
    def test_the_block_of_a_zonotope(self):
        Z = _objects()[0][0]
        self.assertEqual(
            str(Z),
            "Zonotope (dimension 2, 3 generators):\n"
            "│ center      [ 1.0   0.0 ]\n"
            "│ generators  [ 1.0   0.0 ]\n"
            "│             [ 0.5   1.0 ]\n"
            "╰             [ 0.0   0.2 ]",
        )
        self.assertEqual(repr(Z), "<Zonotope (dimension 2, 3 generators)>")

    # a value of more than 10 rows shows its first and last rows and its shape
    def test_a_large_value_is_cut(self):
        Z = cora.sets.Zonotope(np.arange(200.0), np.ones((50, 200)))
        text = str(Z)
        self.assertIn("(200)", text)
        self.assertIn("…", text)
        self.assertIn("(50 × 200)", text)
        self.assertIn("⋮", text)

    # the Python code builds the same object, bit for bit
    def test_the_python_code_builds_the_object(self):
        for obj, _ in _objects():
            with self.subTest(repr(obj)):
                code = cora.print_code(obj)
                self.assertEqual(code, obj.print_code("python"))
                self.assertEqual(eval(code, _namespace()).to_json(), obj.to_json())  # noqa: S307

    # MATLAB calls CORA's constructor, generators as columns; C++ declares the variable
    def test_the_matlab_and_cpp_code(self):
        for obj, matlab in _objects():
            if matlab is not None:
                with self.subTest(matlab):
                    self.assertEqual(cora.print_code(obj, "matlab"), matlab)
        Z = _objects()[0][0]
        self.assertEqual(
            cora.print_code(Z, "cpp"),
            "Zonotope Z(Tensor({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}, {0.0, 0.2}}));",
        )

    # what code cannot build, and an unknown format, are refused
    def test_the_refusals(self):
        Z = _objects()[0][0]
        with self.assertRaises(cora.CORAError):
            cora.print_code(Z, "java")
        with self.assertRaises(cora.CORAError):
            cora.print_code(cora.sets.Zonotope.matrix(np.eye(2), np.ones((1, 2, 2))), "matlab")
        f = cora.dynamics.NonlinearSys(lambda x, u: [x[1], -x[0] + u[0]], 2, 1)
        self.assertIn("x2'  -x1 + u1", str(f))
        with self.assertRaises(cora.CORAError):
            cora.print_code(f)

    # a reachable set shows the algorithm, the steps, the time span, the sets and the time
    def test_a_reachable_set(self):
        sys = cora.dynamics.LinearSys(-np.eye(2), np.array([[1.0], [0.0]]))
        X0 = cora.sets.Zonotope(np.ones(2), 0.1 * np.eye(2))
        U = cora.sets.Zonotope(np.zeros(1), 0.05 * np.eye(1))
        R = sys.reach(X0, input_set=U, t_final=1.0, alg="standard", time_step=0.1)
        text = str(R)
        self.assertTrue(text.startswith("ReachSet (dimension 2, 10 steps):"), text)
        self.assertIn("algorithm       standard", text)
        self.assertIn("set_class       Zonotope", text)
        self.assertEqual(R.algorithm, "standard")
        self.assertGreater(R.computing_time, 0)
        record = json.loads(R.to_json())
        self.assertEqual(len(record["fields"]["time_interval"]), 10)
        with self.assertRaises(cora.CORAError):
            cora.print_code(R)

    # with CORA_OUTPUT=json an object prints as its JSON object
    def test_json_output(self):
        Z = _objects()[0][0]
        cora.set_output("json")
        try:
            self.assertEqual(str(Z), Z.to_json())
        finally:
            cora.set_output("text")


def _residual():
    """The residual network of #578: two linear layers around a ReLU added to the identity."""
    nn = cora.nn

    def linear(out, inputs):
        return nn.Linear(np.ones((out, inputs)), np.zeros(out))

    return nn.NeuralNetwork(
        [linear(16, 4), nn.ReLU(), nn.Composite([[linear(16, 16), nn.ReLU(), linear(16, 16)], []], "add"),
         nn.ReLU(), linear(2, 16)]
    )


class Others(unittest.TestCase):
    # a network lists its layers as a table, and code does not build it
    def test_a_neural_network(self):
        nn = cora.nn.NeuralNetwork([([[1.0, -1.0], [0.5, 2.0]], [0.0, 1.0]), cora.nn.ReLU(),
                                    ([[1.0, 1.0]], [0.5])])
        self.assertEqual(repr(nn), "<NeuralNetwork (3 layers, 2 inputs, 1 output)>")
        self.assertIn("relu_2", str(nn))
        self.assertIn("inputs      x (2)", str(nn))
        record = json.loads(nn.to_json())
        self.assertEqual(record["fields"]["layers"][0]["fields"]["W"], [[1, -1], [0.5, 2]])
        self.assertEqual(record["fields"]["edges"][0]["fields"], {"from": "x", "to": "linear_1", "label": ""})
        with self.assertRaises(cora.CORAError):
            cora.print_code(nn)

    # a composite nests its paths and has its merge; the graph, Mermaid and DOT come from the record
    def test_a_residual_network(self):
        net = _residual()
        text = net.display(width=100)
        self.assertIn("composite_3", text)
        self.assertIn("path 2", text)
        self.assertIn("add_3", text)
        drawing = net.graph(width=100)
        self.assertTrue(drawing.startswith("NeuralNetwork graph:\n  x (4)\n"), drawing)
        self.assertIn("identity", drawing)
        self.assertIn("add_3 (16, 16 → 16)", drawing)
        self.assertIn("relu_2 -- identity --> add_3", net.print_code("mermaid"))
        self.assertIn("subgraph cluster_composite_3", cora.print_code(net, "dot"))
        self.assertIn("wider than the terminal", net.graph(width=20))
        with self.assertRaises(cora.CORAError):
            net.display(rows=3)

    # max_rows cuts the table, None shows every row; the global default too
    def test_the_rows_of_a_table(self):
        layers = [cora.nn.Identity(3)]
        for _ in range(11):
            layers += [cora.nn.ReLU(), cora.nn.Identity(3)]
        net = cora.nn.NeuralNetwork(layers)
        self.assertIn("⋮ 3 more layers (max_rows)", net.display())
        self.assertNotIn("more layers", net.display(max_rows=None))
        self.assertIn("⋮ 21 more layers (max_rows)", net.display(max_rows=2))
        before = cora.display_options()
        self.assertEqual(before, {"max_rows": 20, "width": 0})
        try:
            cora.set_display_options(max_rows=None)
            self.assertNotIn("more layers", str(net))
        finally:
            cora.set_display_options()
        self.assertEqual(cora.display_options(), before)

    # a safe set prints as the code that builds it; a timed one does not
    def test_a_specification(self):
        spec_module = cora.specification
        S = cora.sets.Zonotope(np.zeros(2), np.eye(2))
        spec = spec_module.Specification.safe_set(S)
        self.assertEqual(repr(spec), "<Specification (safe set)>")
        code = cora.print_code(spec)
        self.assertEqual(
            code, "Specification.safe_set(Zonotope(center=[0.0, 0.0], generators=[[1.0, 0.0], [0.0, 1.0]]))"
        )
        built = eval(code, {**vars(spec_module), **vars(cora.sets)})  # noqa: S307
        self.assertEqual(built.to_json(), spec.to_json())
        timed = spec.with_time(0.5, 1.0)
        self.assertIn("time", str(timed))
        with self.assertRaises(cora.CORAError):
            cora.print_code(timed)

    # trajectories show their first and last run and the shape with the names of the axes
    def test_a_trajectory(self):
        traj = cora.dynamics.Trajectory(x=np.array([[0.0, 1.0], [0.5, 0.8], [0.9, 0.3]]), t=[0.0, 0.1, 0.2])
        self.assertEqual(repr(traj), "<Trajectory (1 trajectory, 3 time points)>")
        self.assertIn("time_step", str(traj))
        self.assertIn("(3 time points × 2 states)", str(traj))
        runs = cora.dynamics.Trajectory(x=np.zeros((5, 1, 3, 2)), t=[0.0, 0.1, 0.2])
        self.assertIn("run 5", str(runs))
        self.assertIn("(5 runs × 3 time points × 2 states)", str(runs))
        self.assertEqual(json.loads(traj.to_json())["fields"]["t"], [0, 0.1, 0.2])


# ----------------------------------------  END OF CODE  ----------------------------------------- #
