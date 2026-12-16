"""Historical ("before") graph core; fixed version: src/cpp/graph.h and src/cpp/graph.cpp."""

import random
import time
import copy
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

random.seed(42)
np.random.seed(42)

NODE_TYPES = ["ADD", "MUL", "MOD10", "DIV10", "COPY"]

@dataclass
class Node:
    type: str
    inputs: List[int] = field(default_factory=list)
    
    def arity(self):
        return {"ADD": 2, "MUL": 2, "MOD10": 1, "DIV10": 1, "COPY": 1}[self.type]

@dataclass
class Graph:
    nodes: List[Node]
    input_nodes: List[int]
    output_nodes: List[int]
    
    def copy(self):
        return Graph(
            nodes=[Node(n.type, list(n.inputs)) for n in self.nodes],
            input_nodes=list(self.input_nodes),
            output_nodes=list(self.output_nodes)
        )
    
    def size(self):
        return sum(len(n.inputs) for n in self.nodes) + len(self.nodes)


def execute(graph: Graph, inputs: List[int]) -> List[int]:
    """inputs: values for input_nodes, in input_nodes order."""
    values = [0] * len(graph.nodes)
    for idx, val in zip(graph.input_nodes, inputs):
        values[idx] = int(val)
    
    for i, node in enumerate(graph.nodes):
        if i in graph.input_nodes:
            continue
        try:
            if node.type == "ADD":
                a, b = node.inputs
                values[i] = values[a] + values[b]
            elif node.type == "MUL":
                a, b = node.inputs
                values[i] = values[a] * values[b]
            elif node.type == "MOD10":
                values[i] = values[node.inputs[0]] % 10
            elif node.type == "DIV10":
                values[i] = values[node.inputs[0]] // 10
            elif node.type == "COPY":
                values[i] = values[node.inputs[0]]
        except (IndexError, ZeroDivisionError):
            values[i] = 0
    
    return [values[o] for o in graph.output_nodes]


def gen_examples(n: int, digits: int = 4):
    """Random (inputs, targets) pairs of 2*digits little-endian digits."""
    examples = []
    lo = 10 ** (digits - 1)
    hi = 10 ** digits - 1
    for _ in range(n):
        a = random.randint(lo, hi)
        b = random.randint(lo, hi)
        a_digits = [(a // 10**i) % 10 for i in range(digits)]
        b_digits = [(b // 10**i) % 10 for i in range(digits)]
        result = a * b
        r_digits = [(result // 10**i) % 10 for i in range(2 * digits)]
        examples.append((a_digits + b_digits, r_digits))
    return examples


# Carry nodes are built in a second pass, after the column sums, so carries[k]
# is still None during assembly: no carry reaches the next column and the graph
# fails almost always. This is the intended "before" baseline.
def build_mul_graph(digits: int = 4) -> Graph:
    """Schoolbook multiplication graph."""
    nodes = []
    d = digits
    n_inputs = 2 * d
    
    # 0..n_inputs-1: input placeholders, values injected by execute
    for _ in range(n_inputs):
        nodes.append(Node("COPY", []))
    
    # Partial products p[i][j] = a_i * b_j
    partial_idx = {}
    for i in range(d):
        for j in range(d):
            a_idx = i        # a_i
            b_idx = d + j    # b_j
            idx = len(nodes)
            nodes.append(Node("MUL", [a_idx, b_idx]))
            partial_idx[(i, j)] = idx
    
    # column[k] = sum of p[i][j] with i+j=k, plus incoming carry
    carries = [None] * (2 * d)  # carry_in per column
    column_sums = []
    
    for k in range(2 * d - 1):
        terms = []
        for i in range(d):
            j = k - i
            if 0 <= j < d:
                terms.append(partial_idx[(i, j)])
        
        if not terms:
            column_sums.append(None)
            continue
        
        cur = terms[0]
        for t in terms[1:]:
            idx = len(nodes)
            nodes.append(Node("ADD", [cur, t]))
            cur = idx
        
        if carries[k] is not None:
            idx = len(nodes)
            nodes.append(Node("ADD", [cur, carries[k]]))
            cur = idx
        
        column_sums.append(cur)
    
    digit_nodes = [None] * (2 * d)
    for k in range(2 * d - 1):
        if column_sums[k] is None:
            continue
        d_idx = len(nodes)
        nodes.append(Node("MOD10", [column_sums[k]]))
        digit_nodes[k] = d_idx
        c_idx = len(nodes)
        nodes.append(Node("DIV10", [column_sums[k]]))
        carries[k + 1] = c_idx
    
    # Top digit is the last carry, if any
    if carries[2 * d - 1] is not None:
        digit_nodes[2 * d - 1] = carries[2 * d - 1]
    else:
        # No zero constant node exists: reuse the previous digit.
        digit_nodes[2 * d - 1] = digit_nodes[2 * d - 2]
    
    output_nodes = []
    for k in range(2 * d):
        if digit_nodes[k] is None:
            idx = len(nodes)
            nodes.append(Node("COPY", [0]))
            output_nodes.append(idx)
        else:
            output_nodes.append(digit_nodes[k])
    
    input_nodes = list(range(n_inputs))
    return Graph(nodes=nodes, input_nodes=input_nodes, output_nodes=output_nodes)


def random_graph(digits: int = 4, n_internal: int = 50) -> Graph:
    """Random graph: evolution without a structural seed."""
    n_inputs = 2 * digits
    n_outputs = 2 * digits
    nodes = [Node("COPY", []) for _ in range(n_inputs)]
    
    for _ in range(n_internal):
        t = random.choice(NODE_TYPES)
        arity = {"ADD": 2, "MUL": 2, "MOD10": 1, "DIV10": 1, "COPY": 1}[t]
        # Inputs must point at already existing nodes
        avail = list(range(len(nodes)))
        inputs = [random.choice(avail) for _ in range(arity)]
        nodes.append(Node(t, inputs))
    
    output_nodes = random.sample(range(n_inputs, len(nodes)), n_outputs) if len(nodes) > n_inputs + n_outputs else list(range(n_inputs, len(nodes)))[:n_outputs]
    while len(output_nodes) < n_outputs:
        output_nodes.append(output_nodes[-1])
    
    return Graph(nodes=nodes, input_nodes=list(range(n_inputs)), output_nodes=output_nodes)


def mutate(graph: Graph, rate: float = 0.1) -> Graph:
    g = graph.copy()
    n_inputs = len(g.input_nodes)
    
    for i in range(n_inputs, len(g.nodes)):  # inputs are never mutated
        if random.random() < rate:
            if random.random() < 0.3:
                g.nodes[i].type = random.choice(NODE_TYPES)
                new_arity = g.nodes[i].arity()
                while len(g.nodes[i].inputs) < new_arity:
                    g.nodes[i].inputs.append(random.randint(0, len(g.nodes) - 1))
                g.nodes[i].inputs = g.nodes[i].inputs[:new_arity]
            elif random.random() < 0.6 and g.nodes[i].inputs:
                pos = random.randrange(len(g.nodes[i].inputs))
                g.nodes[i].inputs[pos] = random.randint(0, len(g.nodes) - 1)
    
    return g


def fitness(graph: Graph, examples) -> float:
    correct = 0
    total = 0
    for inputs, targets in examples:
        try:
            out = execute(graph, inputs)
        except Exception:
            continue
        for o, t in zip(out, targets):
            total += 1
            if o == t:
                correct += 1
    return correct / total if total > 0 else 0.0


def evolve(pop_size: int, generations: int, examples, digits: int,
           init_fn, mutation_rate: float = 0.1, tournament_size: int = 5):
    population = [init_fn(digits) for _ in range(pop_size)]
    fitnesses = [fitness(g, examples) for g in population]
    
    best_idx = int(np.argmax(fitnesses))
    best_fit = fitnesses[best_idx]
    best_graph = population[best_idx].copy()
    
    for gen in range(generations):
        new_pop = []
        for _ in range(pop_size):
            idxs = random.sample(range(pop_size), tournament_size)
            winner = max(idxs, key=lambda i: fitnesses[i])
            child = mutate(population[winner], rate=mutation_rate)
            new_pop.append(child)
        
        population = new_pop
        fitnesses = [fitness(g, examples) for g in population]
        
        gen_best = max(fitnesses)
        if gen_best > best_fit:
            best_fit = gen_best
            best_graph = population[int(np.argmax(fitnesses))].copy()
        
        if gen % 10 == 0 or gen == generations - 1:
            print(f"  gen {gen:4d}  best={gen_best:.4f}  overall={best_fit:.4f}")
    
    return best_graph, best_fit


def benchmark(graph: Graph, n: int = 1000, digits: int = 4):
    examples = gen_examples(n, digits)
    t0 = time.perf_counter()
    correct = 0
    total = 0
    for inputs, targets in examples:
        out = execute(graph, inputs)
        for o, t in zip(out, targets):
            total += 1
            if o == t:
                correct += 1
    elapsed = time.perf_counter() - t0
    return correct / total, elapsed, len(examples)


def main():
    DIGITS = 4
    N_EXAMPLES = 200
    POP_SIZE = 100
    GENERATIONS = 100
    
    print("=" * 60)
    print(f"ГРАФОВОЕ ЯДРО — {DIGITS}-значное умножение")
    print("=" * 60)
    
    print("\n[1] Структурный граф (алгоритм умножения, без эволюции)")
    struct_graph = build_mul_graph(DIGITS)
    print(f"    Узлов: {len(struct_graph.nodes)}, параметров: {struct_graph.size()}")
    acc, t, n = benchmark(struct_graph, n=200, digits=DIGITS)
    print(f"    Точность: {acc:.4f}  ({int(acc*n*2*DIGITS)}/{n*2*DIGITS} цифр)")
    print(f"    Время: {t:.3f} сек на {n} примеров = {n/t:.0f} примеров/сек")
    
    print("\n[2] Эволюция от структурного старта (мутации в графе)")
    train_examples = gen_examples(N_EXAMPLES, DIGITS)
    t0 = time.time()
    best_graph, best_fit = evolve(
        pop_size=POP_SIZE, generations=GENERATIONS, examples=train_examples,
        digits=DIGITS, init_fn=lambda d: build_mul_graph(d).copy(),
        mutation_rate=0.1, tournament_size=5
    )
    print(f"    Время эволюции: {time.time()-t0:.1f} сек")
    print(f"    Лучший fitness: {best_fit:.4f}")
    
    print("\n[3] Финальный бенчмарк лучшего графа на 1000 свежих примерах")
    acc, t, n = benchmark(best_graph, n=1000, digits=DIGITS)
    print(f"    Точность: {acc:.4f}")
    print(f"    Время: {t:.3f} сек на {n} примеров = {n/t:.0f} примеров/сек")
    print(f"    Узлов: {len(best_graph.nodes)}, параметров: {best_graph.size()}")
    
    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ")
    print("=" * 60)
    print(f"Граф: {best_graph.size()} параметров, {n/t:.0f} примеров/сек")
    print(f"3B трансформер (baseline): ~0.07 задач/сек, 74% на GSM8K")
    print(f"Ускорение: ~{(n/t)/0.07:.0f}×")
    print(f"Параметров: {best_graph.size()} vs 3 000 000 000 = в {3_000_000_000/best_graph.size():.0f}× меньше")


if __name__ == "__main__":
    main()