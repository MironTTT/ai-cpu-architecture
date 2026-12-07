"""Structural graphs: hand-built, not learned.

Reference topologies for C++ validation at full scale, where pure gradient
descent does not converge on ``add8``.
"""

from __future__ import annotations

from collections.abc import Callable

from .export import HardGraph


def ripple_adder(n_bits: int = 8) -> HardGraph:
    """Ripple-carry adder over ``n_bits`` full adders.

    Inputs: ``0..n_bits-1`` bits of ``a``, ``n_bits..2*n_bits-1`` bits of ``b``,
    LSB first (same order as the task table feeds them); outputs ``n_bits+1``
    sum bits, LSB first. LSB stage is a half adder (carry-in 0), later stages do
    t=a^b, s=t^carry, carry=(a&b)|(t&carry). All 2+5*(n_bits-1) nodes are binary.
    """
    if n_bits < 1:
        raise ValueError("n_bits должен быть >= 1")

    n_inputs = 2 * n_bits
    ops: list[str] = []
    src: list[tuple[int, int]] = []
    thr: list[float] = []

    def emit(op: str, a: int, b: int) -> int:
        ops.append(op)
        src.append((a, b))
        thr.append(0.5)   # unused by hard nodes
        return n_inputs + len(ops) - 1

    # LSB stage: half adder
    s0 = emit("XOR", 0, n_bits)
    carry = emit("AND", 0, n_bits)
    outputs = [s0]

    for i in range(1, n_bits):
        a, b = i, n_bits + i
        t = emit("XOR", a, b)                 # a ^ b
        outputs.append(emit("XOR", t, carry))  # s = a ^ b ^ carry
        c_ab = emit("AND", a, b)              # a & b
        c_tc = emit("AND", t, carry)          # (a ^ b) & carry
        carry = emit("OR", c_ab, c_tc)        # carry into next bit

    outputs.append(carry)   # MSB of the sum

    return HardGraph(
        task=f"add{n_bits}",
        n_inputs=n_inputs,
        n_outputs=n_bits + 1,
        ops=ops,
        src=src,
        outputs=outputs,
        thr=thr,
        meta={"source": "structural", "structure": "ripple-carry adder"},
    )


#: Task name -> builder of its structural graph.
STRUCTURAL: dict[str, Callable[[], HardGraph]] = {
    "add8": ripple_adder,
}
