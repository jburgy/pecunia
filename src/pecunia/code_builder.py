"""Minimal assembler for CPython 3.12+ generator bytecode."""

import sys
from dis import get_instructions
from functools import cache
from inspect import CO_GENERATOR
from opcode import _inline_cache_entries  # type: ignore[attr-defined]
from opcode import EXTENDED_ARG, hasarg, opmap, stack_effect

NB_ADD = 0  # BINARY_OP oparg, see Include/opcode.h
INTRINSIC_STOPITERATION_ERROR = 3  # CALL_INTRINSIC_1 oparg
MAX_LINETABLE_ENTRY = 8  # code units


def _template(t, x, v):
    t, x, v = yield v


def _yield_opargs() -> tuple[int, int]:
    """YIELD_VALUE oparg and the RESUME oparg that follows it in a plain generator"""
    instructions = list(get_instructions(_template))
    i = next(i for i, ins in enumerate(instructions) if ins.opname == "YIELD_VALUE")
    yield_value, resume = instructions[i], instructions[i + 1]
    assert resume.opname == "RESUME"
    assert yield_value.arg is not None and resume.arg is not None
    return yield_value.arg, resume.arg


YIELD_VALUE_ARG, RESUME_AFTER_YIELD_ARG = _yield_opargs()


@cache
def _compare_arg(op: str) -> int:
    """COMPARE_OP oparg encoding varies by version (and coerces to bool in 3.13+)"""
    code = compile(f"if a {op} b: pass", "<probe>", "exec")
    arg = next(ins.arg for ins in get_instructions(code) if ins.opname == "COMPARE_OP")
    assert arg is not None
    return arg


def _caches(op: int) -> int:
    entries = _inline_cache_entries
    if isinstance(entries, list):  # 3.12
        return entries[op]
    return entries.get(OPNAME[op], 0)


OPNAME = {op: name for name, op in opmap.items()}


def _varint(value: int) -> bytes:
    """Little-endian 6-bit chunks, as used by co_linetable"""
    out = bytearray()
    while value >= 64:
        out.append(64 | (value & 63))
        value >>= 6
    out.append(value)
    return bytes(out)


def _except_varint(value: int, start: bool = False) -> bytes:
    """Big-endian 6-bit chunks, as used by co_exceptiontable"""
    chunks = [value & 63]
    while value := value >> 6:
        chunks.append(value & 63)
    out = bytearray(chunk | 64 for chunk in reversed(chunks))
    out[-1] &= 63
    if start:
        out[0] |= 128
    return bytes(out)


class Label:
    pass


class CodeBuilder:
    def __init__(self, varnames, consts):
        self.varnames = varnames
        self.consts = consts
        self.items: list = []

    def __len__(self):
        return len(self.items)

    def emit(self, name, arg=0):
        self.items.append((opmap[name], arg))

    def label(self) -> Label:
        return Label()

    def mark(self, label: Label):
        self.items.append(label)

    def binary_add(self):
        self.emit("BINARY_OP", NB_ADD)

    def build_tuple(self, count):
        self.emit("BUILD_TUPLE", count)

    def call_function_ex(self, func):
        """Replace the tuple on top of the stack with ``func(*tuple)``"""
        if sys.version_info < (3, 13):  # stack: NULL, func, args
            self.load_const(func)
            self.emit("PUSH_NULL")
        else:  # stack: func, NULL, args[, kwargs]
            self.emit("PUSH_NULL")
            self.load_const(func)
        self.swap(3)
        if sys.version_info >= (3, 14):
            self.emit("PUSH_NULL")
        self.emit("CALL_FUNCTION_EX")

    def compare_op(self, op):
        self.emit("COMPARE_OP", _compare_arg(op))

    def jump_backward(self, label: Label):
        self.emit("JUMP_BACKWARD", label)

    def load_fast(self, name):
        varnames = self.varnames
        self.emit("LOAD_FAST", varnames.setdefault(name, len(varnames)))

    def load_const(self, const):
        consts = self.consts
        self.emit("LOAD_CONST", consts.setdefault(const, len(consts)))

    def pop_jump_if_false(self, label: Label):
        self.emit("POP_JUMP_IF_FALSE", label)
        if "NOT_TAKEN" in opmap:  # 3.14+ branch monitoring marker
            self.emit("NOT_TAKEN")

    def pop_top(self):
        self.emit("POP_TOP")

    def return_value(self):
        self.emit("RETURN_VALUE")

    def store_fast(self, name):
        varnames = self.varnames
        self.emit("STORE_FAST", varnames.setdefault(name, len(varnames)))

    def swap(self, i=2):
        self.emit("SWAP", i)

    def unpack_sequence(self, count):
        self.emit("UNPACK_SEQUENCE", count)

    def yield_value(self):
        self.emit("YIELD_VALUE", YIELD_VALUE_ARG)
        self.emit("RESUME", RESUME_AFTER_YIELD_ARG)

    def _assemble(self, items):
        """Resolve labels to relative jumps, inserting EXTENDED_ARG as needed"""
        extended = [0] * len(items)
        while True:
            offsets, offset = [], 0
            for item, ext in zip(items, extended):
                offsets.append(offset)
                if not isinstance(item, Label):
                    offset += ext + 1 + _caches(item[0])
            labels = {
                item: offsets[i]
                for i, item in enumerate(items)
                if isinstance(item, Label)
            }
            instructions, changed = [], False
            for i, item in enumerate(items):
                if isinstance(item, Label):
                    continue
                op, arg = item
                if isinstance(arg, Label):
                    after = offsets[i] + extended[i] + 1 + _caches(op)
                    target = labels[arg]
                    arg = after - target if "BACKWARD" in OPNAME[op] else target - after
                    assert arg >= 0
                ext = (arg.bit_length() - 1) // 8
                if ext > extended[i]:
                    extended[i], changed = ext, True
                instructions.append((op, arg, extended[i], offsets[i]))
            if not changed:
                return instructions, labels

    def replace(self, func):
        assert func.__code__.co_flags & CO_GENERATOR
        start, handler = Label(), Label()
        items = [
            (opmap["RETURN_GENERATOR"], 0),
            (opmap["POP_TOP"], 0),
            start,
            (opmap["RESUME"], 0),
            *self.items,
            handler,
            (opmap["CALL_INTRINSIC_1"], INTRINSIC_STOPITERATION_ERROR),
            (opmap["RERAISE"], 1),
        ]
        instructions, labels = self._assemble(items)

        code, linetable = bytearray(), bytearray()
        depth = 0
        stacksize = 2  # lasti and exception pushed on entry to handler
        for line, (op, arg, ext, offset) in enumerate(instructions):
            for shift in range(ext, 0, -1):
                code += bytes((EXTENDED_ARG, (arg >> (8 * shift)) & 255))
            code += bytes((op, arg & 255)) + bytes(2 * _caches(op))
            if offset >= labels[start]:  # stack_effect(RETURN_GENERATOR) varies
                depth += stack_effect(op, arg) if op in hasarg else stack_effect(op)
                stacksize = max(stacksize, depth)
            # PY_CODE_LOCATION_INFO_NO_COLUMNS, one line per instruction
            length = ext + 1 + _caches(op)
            delta = int(line > 0)
            while length:
                chunk = min(length, MAX_LINETABLE_ENTRY)
                linetable.append(0x80 | (13 << 3) | (chunk - 1))
                linetable += _varint(delta << 1)
                length -= chunk
                delta = 0

        exceptiontable = (
            _except_varint(labels[start], start=True)
            + _except_varint(labels[handler] - labels[start])
            + _except_varint(labels[handler])
            + _except_varint(1)  # depth 0, lasti
        )
        code_object = func.__code__.replace(
            co_code=bytes(code),
            co_stacksize=stacksize,
            co_firstlineno=1,
            co_varnames=tuple(self.varnames),
            co_consts=tuple(self.consts),
            co_filename="generated",
            co_linetable=bytes(linetable),
            co_exceptiontable=exceptiontable,
        )
        return type(func)(code_object, {})
