import dis

import numpy as np
import pytest

from pecunia import generate
from pecunia.atoms import And, At, Or
from pecunia.code_builder import CodeBuilder


def _template(t, x, v):
    t, x, v = yield v


def _opnames(func):
    return [ins.opname for ins in dis.get_instructions(func)]


def test_many_constants():
    contract, x = At(1.0), np.linspace(0.5, 1.5, 11)
    expected = x
    for k in range(140):
        contract = Or([And([contract, -k / 1e4]), -1 - k / 1e4])
        expected = np.maximum(expected - k / 1e4, -1 - k / 1e4)

    evolution = generate.from_graph(contract, implementation="bytecode")
    assert "EXTENDED_ARG" in _opnames(evolution)
    (v,) = next(evolution(1.0, x, x * 0.0))
    np.testing.assert_allclose(v, expected)


def test_long_jumps():
    b = CodeBuilder({"t": 0, "x": 1, "v": 2}, {None: 0, 0: 1, 1: 2})
    start_while, end_while = b.label(), b.label()
    b.mark(start_while)
    b.load_fast("t")
    b.load_const(0)
    b.compare_op("<")
    b.pop_jump_if_false(end_while)
    for _ in range(200):
        b.load_fast("t")
        b.load_const(1)
        b.binary_add()
        b.store_fast("t")
    b.load_fast("v")
    b.yield_value()
    b.pop_top()
    b.jump_backward(start_while)
    b.mark(end_while)
    b.load_fast("t")
    b.yield_value()
    b.pop_top()
    b.load_const(None)
    b.return_value()
    evolve = b.replace(_template)

    assert _opnames(evolve).count("EXTENDED_ARG") == 2
    g = evolve(-400, None, "v")
    assert [next(g), g.send(None), g.send(None)] == ["v", "v", 0]
    with pytest.raises(StopIteration):
        g.send(None)
