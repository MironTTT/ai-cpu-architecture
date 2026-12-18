#pragma once
// Graph-of-operations core: op set, DAG container, executors, structural
// multiplier, dataset and benchmark.
//
// A graph is a flat node array in topological order. Execution is one linear
// pass over it, so a sparse graph stays in L1/L2 and no matrix is read unless a
// MAT node asks for one (Graph-GPT).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <cerrno>
#include <iostream>

// Minimal primitive set; multiply, divide, digit and carry are built from these.
enum class Op : uint8_t {
    Input = 0,   // value supplied from outside
    Add,         // in[0] + in[1]
    Mul,         // in[0] * in[1]
    Mod10,       // in[0] % 10, least significant decimal digit
    Div10,       // in[0] / 10, carry into the next column
    Copy,        // in[0]
    Const,       // value stored in in[0] (arity = 0)
    // Boolean basis. Graphs discovered by differentiable training
    // (src/python/diffgraph) use bits 0/1, so bitwise ops equal boolean ops.
    And,         // in[0] & in[1]
    Or,          // in[0] | in[1]
    Xor,         // in[0] ^ in[1]
    Nand,        // 1 - (in[0] & in[1]) for bits 0/1
    // Probabilistic basis. Same nodes with values in [0,1]; these graphs run on
    // the float executor. On bits the polynomial forms are exact.
    SoftAnd,     // a * b
    SoftOr,      // a + b - a*b
    SoftXor,     // a + b - 2*a*b
    SoftNot,     // 1 - a
    Avg,         // (a + b) / 2
    Threshold,   // a >= thr ? 1 : 0, the only discontinuous op
    // Concept-space basis. Node value is a vector of `width` floats; all ops are
    // elementwise and closed on [-1,1]. Concept is a direction, bind is a vector
    // product, neg flips the sign.
    Bind,        // a * b
    Blend,       // (a + b) / 2
    Neg,         // -a
    Gate,        // a >= thr ? +1 : -1
    // Affine basis (stage 7). BIND/BLEND/NEG nearly suffice for role unbinding,
    // but BLEND halves, so A - B + C needs true vector add/sub. ADD/MUL cannot
    // express it: their values are bits, not numbers.
    Plus,        // a + b
    Minus,       // a - b
    // Graph-GPT basis (stages 9 and 10). MAT and BIAS carry a parameter id in
    // in[1]; the values live in ParamStore, not in the graph.
    Mat,         // dst = M * a
    Bias,        // dst = a + b_vec
    Tanh,        // dst = tanh(a)
    OpCount
};

inline const char* opName(Op op) noexcept {
    switch (op) {
        case Op::Input: return "IN";
        case Op::Add:   return "ADD";
        case Op::Mul:   return "MUL";
        case Op::Mod10: return "MOD10";
        case Op::Div10: return "DIV10";
        case Op::Copy:  return "COPY";
        case Op::Const: return "CONST";
        case Op::And:   return "AND";
        case Op::Or:    return "OR";
        case Op::Xor:   return "XOR";
        case Op::Nand:  return "NAND";
        case Op::SoftAnd:   return "SOFT_AND";
        case Op::SoftOr:    return "SOFT_OR";
        case Op::SoftXor:   return "SOFT_XOR";
        case Op::SoftNot:   return "SOFT_NOT";
        case Op::Avg:       return "AVG";
        case Op::Threshold: return "THRESHOLD";
        case Op::Bind:      return "BIND";
        case Op::Blend:     return "BLEND";
        case Op::Neg:       return "NEG";
        case Op::Gate:      return "GATE";
        case Op::Plus:      return "PLUS";
        case Op::Minus:     return "MINUS";
        case Op::Mat:       return "MAT";
        case Op::Bias:      return "BIAS";
        case Op::Tanh:      return "TANH";
        default:        return "?";
    }
}

// Number of input slots used by the op.
inline uint8_t arityOf(Op op) noexcept {
    switch (op) {
        case Op::Add:
        case Op::Mul:
        case Op::And:
        case Op::Or:
        case Op::Xor:
        case Op::Nand:
        case Op::SoftAnd:
        case Op::SoftOr:
        case Op::SoftXor:
        case Op::Avg:
        case Op::Bind:
        case Op::Blend:
        case Op::Plus:
        case Op::Minus: return 2;
        case Op::Mod10:
        case Op::Div10:
        case Op::Copy:
        case Op::SoftNot:
        case Op::Neg:
        case Op::Gate:
        case Op::Threshold:
        case Op::Mat:
        case Op::Bias:
        case Op::Tanh: return 1;
        default:        return 0;   // Input, Const
    }
}

// True if the op needs float values. One such node forces the whole graph onto
// the float executor: values are no longer bits.
inline bool isSoftOp(Op op) noexcept {
    switch (op) {
        case Op::SoftAnd:
        case Op::SoftOr:
        case Op::SoftXor:
        case Op::SoftNot:
        case Op::Avg:
        case Op::Threshold:
        case Op::Bind:
        case Op::Blend:
        case Op::Neg:
        case Op::Gate:
        case Op::Plus:
        case Op::Minus:
        case Op::Mat:
        case Op::Bias:
        case Op::Tanh:      return true;
        default:            return false;
    }
}

// Concept ops work on a vector rather than a scalar and are executed by
// executeConceptInto.
inline bool isConceptOp(Op op) noexcept {
    switch (op) {
        case Op::Bind:
        case Op::Blend:
        case Op::Neg:
        case Op::Gate:
        case Op::Plus:
        case Op::Minus:
        case Op::Mat:
        case Op::Bias:
        case Op::Tanh: return true;
        default:        return false;
    }
}

// Name -> op, used by the JSON graph loader.
inline bool opFromName(const std::string& name, Op& out) noexcept {
    static const struct { const char* name; Op op; } kTable[] = {
        {"INPUT", Op::Input}, {"IN", Op::Input}, {"CONST", Op::Const},
        {"ADD", Op::Add},     {"MUL", Op::Mul},
        {"MOD10", Op::Mod10}, {"DIV10", Op::Div10}, {"COPY", Op::Copy},
        {"AND", Op::And},     {"OR", Op::Or},
        {"XOR", Op::Xor},     {"NAND", Op::Nand},
        {"SOFT_AND", Op::SoftAnd}, {"SOFT_OR", Op::SoftOr},
        {"SOFT_XOR", Op::SoftXor}, {"SOFT_NOT", Op::SoftNot},
        {"AVG", Op::Avg},          {"THRESHOLD", Op::Threshold},
        {"BIND", Op::Bind},        {"BLEND", Op::Blend},
        {"NEG", Op::Neg},          {"GATE", Op::Gate},
        {"PLUS", Op::Plus},        {"MINUS", Op::Minus},
        {"MAT", Op::Mat},          {"BIAS", Op::Bias},       {"TANH", Op::Tanh},
    };
    for (const auto& e : kTable) {
        if (name == e.name) { out = e.op; return true; }
    }
    return false;
}

// Terminal ops read nothing: graph leaves.
inline bool isLeafOp(Op op) noexcept {
    return op == Op::Input || op == Op::Const;
}

// Node: op plus input indices. Trivially copyable, so graphs can be copied,
// mutated and crossed as flat memory blocks with no per-node allocation.
struct Node {
    Op      op    = Op::Const;
    uint8_t arity = 0;
    int32_t in[2] = {0, 0};   // input node indices; Const keeps its value in in[0]
    float   thr   = 0.5f;     // Threshold cutoff, unused by other ops
};

static_assert(sizeof(Node) <= 16, "Node must stay compact for cache locality");

// Graph: nodes + input list + output list.
//
// EXECUTION INVARIANT: every edge points strictly backwards (in[k] < i). This
// topological order gives one linear pass with no recursion and no
// "already computed?" checks. repair(), mutate() and crossover() maintain it.
class Graph {
public:
    std::vector<Node>    nodes;    // nodes in execution order
    std::vector<int32_t> inputs;   // Op::Input node indices, in feed order
    std::vector<int32_t> outputs;  // node indices whose values form the answer

    int32_t addNode(Op op, int32_t a = 0, int32_t b = 0) {
        Node n;
        n.op    = op;
        n.arity = arityOf(op);
        n.in[0] = a;
        n.in[1] = b;
        nodes.push_back(n);
        return static_cast<int32_t>(nodes.size()) - 1;
    }

    int32_t addInput() {
        const int32_t idx = addNode(Op::Input);
        inputs.push_back(idx);
        return idx;
    }

    int32_t addConst(int32_t value) {
        return addNode(Op::Const, value, 0);
    }

    size_t nodeCount() const noexcept { return nodes.size(); }

    size_t edgeCount() const noexcept {
        size_t e = 0;
        for (const Node& n : nodes) e += n.arity;
        return e;
    }

    // Graph parameters in the Python version's terms: nodes + edges.
    size_t paramCount() const noexcept { return nodeCount() + edgeCount(); }

    bool empty() const noexcept { return nodes.empty(); }

    void clear() {
        nodes.clear();
        inputs.clear();
        outputs.clear();
    }

    bool isValidDag() const noexcept {
        const int32_t n = static_cast<int32_t>(nodes.size());
        for (int32_t i = 0; i < n; ++i) {
            const Node& node = nodes[static_cast<size_t>(i)];
            if (node.arity != arityOf(node.op)) return false;
            for (uint8_t k = 0; k < node.arity; ++k) {
                if (node.in[k] < 0 || node.in[k] >= i) return false;
            }
        }
        for (const int32_t o : outputs) if (o < 0 || o >= n) return false;
        for (const int32_t in : inputs)  if (in < 0 || in >= n) return false;
        return true;
    }

    // Makes node 0 be Const 0, shifting every index by one.
    void ensureZeroAtFront() {
        if (!nodes.empty() && nodes[0].op == Op::Const && nodes[0].in[0] == 0) return;

        for (Node& n : nodes) {
            for (uint8_t k = 0; k < n.arity; ++k) {
                if (n.in[k] >= 0) n.in[k] += 1;
            }
        }
        for (int32_t& x : inputs)  if (x >= 0) x += 1;
        for (int32_t& x : outputs) if (x >= 0) x += 1;

        Node zero;
        zero.op    = Op::Const;
        zero.arity = 0;
        zero.in[0] = 0;
        zero.in[1] = 0;
        nodes.insert(nodes.begin(), zero);
    }

    // Restores the backward-edge invariant after mutation or crossover. Broken
    // edges are rewired to Const 0, not dropped, so the structure survives for
    // further evolution.
    void repair() {
        for (Node& n : nodes) n.arity = arityOf(n.op);

        bool needZero = false;
        const int32_t n = static_cast<int32_t>(nodes.size());
        for (int32_t i = 0; i < n && !needZero; ++i) {
            for (uint8_t k = 0; k < nodes[static_cast<size_t>(i)].arity; ++k) {
                const int32_t s = nodes[static_cast<size_t>(i)].in[k];
                if (s < 0 || s >= i) { needZero = true; break; }
            }
        }
        if (needZero) ensureZeroAtFront();

        const int32_t n2 = static_cast<int32_t>(nodes.size());
        for (int32_t i = 0; i < n2; ++i) {
            Node& node = nodes[static_cast<size_t>(i)];
            for (uint8_t k = 0; k < node.arity; ++k) {
                const int32_t s = node.in[k];
                if (s < 0 || s >= i) node.in[k] = 0;   // 0 = Const 0
            }
        }
        for (int32_t& o : outputs) if (o < 0 || o >= n2) o = 0;
        for (int32_t& i : inputs)  if (i < 0 || i >= n2) i = 0;
    }
};

// Integer executor. No allocation and no bounds checks; values is a
// caller-owned scratch buffer of nodes.size(), reused across calls.
//
// memset is needed only for slots not yet computed: an edge repaired to Const 0
// may point at a node later in the array.
inline void executeInto(const Graph& g,
                        const int32_t* __restrict in, size_t nIn,
                        int32_t* __restrict out,
                        int32_t* __restrict values) noexcept {
    const Node* __restrict nodes = g.nodes.data();
    const size_t n = g.nodes.size();

    std::memset(values, 0, n * sizeof(int32_t));

    const size_t ni = (nIn < g.inputs.size()) ? nIn : g.inputs.size();
    for (size_t i = 0; i < ni; ++i) values[g.inputs[i]] = in[i];

    for (size_t i = 0; i < n; ++i) {
        const Node& nd = nodes[i];
        switch (nd.op) {
            case Op::Input:
                break;                                  // value already written
            case Op::Add:
                values[i] = static_cast<int32_t>(
                    static_cast<uint32_t>(values[nd.in[0]]) +
                    static_cast<uint32_t>(values[nd.in[1]]));   // wrap, no UB
                break;
            case Op::Mul:
                values[i] = static_cast<int32_t>(
                    static_cast<int64_t>(values[nd.in[0]]) *
                    static_cast<int64_t>(values[nd.in[1]]));
                break;
            case Op::Mod10:
                values[i] = values[nd.in[0]] % 10;
                break;
            case Op::Div10:
                values[i] = values[nd.in[0]] / 10;
                break;
            case Op::Copy:
                values[i] = values[nd.in[0]];
                break;
            case Op::Const:
                values[i] = nd.in[0];
                break;
            case Op::And:
                values[i] = values[nd.in[0]] & values[nd.in[1]];
                break;
            case Op::Or:
                values[i] = values[nd.in[0]] | values[nd.in[1]];
                break;
            case Op::Xor:
                values[i] = values[nd.in[0]] ^ values[nd.in[1]];
                break;
            case Op::Nand:
                values[i] = 1 - (values[nd.in[0]] & values[nd.in[1]]);
                break;
            // Soft ops never reach this executor: the loader marks such graphs
            // as float and executeFloatInto runs them. A stray node yields 0
            // instead of a silently wrong value.
            default:
                values[i] = 0;
                break;
        }
    }

    for (size_t i = 0; i < g.outputs.size(); ++i) out[i] = values[g.outputs[i]];
}

// Float executor for graphs with probabilistic nodes.
//
// Separate function rather than a flag in executeInto: the integer path is the
// hottest code here and an extra branch costs throughput, while soft graphs take
// this path only. Hard ops use their polynomial forms, which are bit-identical
// to the boolean result on bits 0/1 and smooth on [0,1].
inline void executeFloatInto(const Graph& g,
                        const float* __restrict in, size_t nIn,
                        float* __restrict out,
                        float* __restrict values) noexcept {
    const Node* __restrict nodes = g.nodes.data();
    const size_t n = g.nodes.size();

    std::memset(values, 0, n * sizeof(float));

    const size_t ni = (nIn < g.inputs.size()) ? nIn : g.inputs.size();
    for (size_t i = 0; i < ni; ++i) values[g.inputs[i]] = in[i];

    for (size_t i = 0; i < n; ++i) {
        const Node& nd = nodes[i];
        const float a = (nd.in[0] >= 0) ? values[nd.in[0]] : 0.0f;
        const float b = (nd.in[1] >= 0) ? values[nd.in[1]] : 0.0f;
        switch (nd.op) {
            case Op::Input:   break;
            case Op::Add:     values[i] = a + b; break;
            case Op::Mul:
            case Op::And:
            case Op::SoftAnd: values[i] = a * b; break;
            case Op::Or:
            case Op::SoftOr:  values[i] = a + b - a * b; break;
            case Op::Xor:
            case Op::SoftXor: values[i] = a + b - 2.0f * a * b; break;
            case Op::Nand:    values[i] = 1.0f - a * b; break;
            case Op::Copy:    values[i] = a; break;
            case Op::SoftNot: values[i] = 1.0f - a; break;
            case Op::Avg:     values[i] = 0.5f * (a + b); break;
            case Op::Threshold: values[i] = (a >= nd.thr) ? 1.0f : 0.0f; break;
            case Op::Const:   values[i] = static_cast<float>(nd.in[0]); break;
            case Op::Mod10:   values[i] = static_cast<float>(static_cast<int32_t>(a) % 10); break;
            case Op::Div10:   values[i] = static_cast<float>(static_cast<int32_t>(a) / 10); break;
            default:          values[i] = 0.0f; break;
        }
    }

    for (size_t i = 0; i < g.outputs.size(); ++i) out[i] = values[g.outputs[i]];
}

// External parameters for MAT and BIAS. Matrices are stored row-major as
// [out][in], so each output component is a contiguous dot product.
struct ParamStore {
    std::vector<std::vector<float>> matrices;
    std::vector<std::vector<float>> vectors;
};

// Vector executor for concept graphs.
//
// A slot is `width` consecutive floats in values: input channel k occupies
// values[k*width .. k*width+width), node j takes the block at j*width. All ops
// are elementwise, so the component loop is innermost and one node is `width`
// independent operations over contiguous memory. That is why concept graphs are
// fast: no matrices, no allocation.
//
// Readout is a separate function, conceptReadout: similarity to the query
// channel, not the raw node value.
inline void executeConceptInto(const Graph& g, size_t width,
                               const float* __restrict in,
                               float* __restrict values,
                               const ParamStore* params = nullptr) noexcept {
    const Node* __restrict nodes = g.nodes.data();
    const size_t n = g.nodes.size();
    const size_t total = n * width;

    std::memset(values, 0, total * sizeof(float));

    // Inputs: channel k -> node g.inputs[k].
    for (size_t k = 0; k < g.inputs.size(); ++k) {
        const float* src = in + k * width;
        float* dst = values + static_cast<size_t>(g.inputs[k]) * width;
        std::memcpy(dst, src, width * sizeof(float));
    }

    // Nodes: components are independent, so the inner loop vectorizes with no
    // per-element branch.
    for (size_t i = 0; i < n; ++i) {
        const Node& nd = nodes[i];
        if (nd.op == Op::Input) continue;
        const float* a = (nd.in[0] >= 0)
            ? values + static_cast<size_t>(nd.in[0]) * width : nullptr;
        const float* b = (nd.in[1] >= 0)
            ? values + static_cast<size_t>(nd.in[1]) * width : nullptr;
        float* dst = values + i * width;
        switch (nd.op) {
            case Op::Bind:
                for (size_t j = 0; j < width; ++j) dst[j] = a[j] * b[j];
                break;
            case Op::Blend:
                for (size_t j = 0; j < width; ++j) dst[j] = 0.5f * (a[j] + b[j]);
                break;
            case Op::Neg:
                for (size_t j = 0; j < width; ++j) dst[j] = -a[j];
                break;
            case Op::Gate:
                for (size_t j = 0; j < width; ++j)
                    dst[j] = (a[j] >= nd.thr) ? 1.0f : -1.0f;
                break;
            case Op::Plus:
                for (size_t j = 0; j < width; ++j) dst[j] = a[j] + b[j];
                break;
            case Op::Minus:
                for (size_t j = 0; j < width; ++j) dst[j] = a[j] - b[j];
                break;
            case Op::Mat: {
                const int id = nd.in[1];
                if (params && id >= 0 && static_cast<size_t>(id) < params->matrices.size()) {
                    const float* M = params->matrices[static_cast<size_t>(id)].data();
                    for (size_t j = 0; j < width; ++j) {
                        const float* row = M + j * width;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        size_t k = 0;
                        for (; k + 4 <= width; k += 4) {
                            s0 += row[k]     * a[k];
                            s1 += row[k + 1] * a[k + 1];
                            s2 += row[k + 2] * a[k + 2];
                            s3 += row[k + 3] * a[k + 3];
                        }
                        for (; k < width; ++k) s0 += row[k] * a[k];
                        dst[j] = (s0 + s1) + (s2 + s3);
                    }
                } else {
                    for (size_t j = 0; j < width; ++j) dst[j] = 0.0f;
                }
                break;
            }
            case Op::Bias: {
                const int id = nd.in[1];
                if (params && id >= 0 && static_cast<size_t>(id) < params->vectors.size()) {
                    const float* v = params->vectors[static_cast<size_t>(id)].data();
                    for (size_t j = 0; j < width; ++j) dst[j] = a[j] + v[j];
                } else {
                    for (size_t j = 0; j < width; ++j) dst[j] = a[j];
                }
                break;
            }
            case Op::Tanh:
                for (size_t j = 0; j < width; ++j) dst[j] = std::tanh(a[j]);
                break;
            // Hard and probabilistic ops are elementwise too, so bases can be
            // mixed in one graph (for example BIND with AVG) without a second
            // loader.
            case Op::Copy:    for (size_t j = 0; j < width; ++j) dst[j] = a[j]; break;
            case Op::SoftNot: for (size_t j = 0; j < width; ++j) dst[j] = 1.0f - a[j]; break;
            case Op::Avg:     for (size_t j = 0; j < width; ++j) dst[j] = 0.5f * (a[j] + b[j]); break;
            case Op::SoftAnd: for (size_t j = 0; j < width; ++j) dst[j] = a[j] * b[j]; break;
            case Op::SoftOr:
                for (size_t j = 0; j < width; ++j) dst[j] = a[j] + b[j] - a[j] * b[j];
                break;
            case Op::SoftXor:
                for (size_t j = 0; j < width; ++j) dst[j] = a[j] + b[j] - 2.0f * a[j] * b[j];
                break;
            case Op::Threshold:
                for (size_t j = 0; j < width; ++j) dst[j] = (a[j] >= nd.thr) ? 1.0f : 0.0f;
                break;
            default:
                // Digit ops are meaningless in a concept graph.
                for (size_t j = 0; j < width; ++j) dst[j] = 0.0f;
                break;
        }
    }
}

// Output/query similarity, same formula as the Python exporter: mean elementwise
// product clamped to [0,1]. Clamping matters because orthogonal concepts average
// to zero only approximately; finite width leaves ~1/width noise.
inline float conceptReadout(const float* __restrict out_ch,
                            const float* __restrict query,
                            size_t width) noexcept {
    float acc = 0.0f;
    for (size_t j = 0; j < width; ++j) acc += out_ch[j] * query[j];
    acc /= static_cast<float>(width);
    return (acc < 0.0f) ? 0.0f : ((acc > 1.0f) ? 1.0f : acc);
}

// Public API: execute(graph, inputs) -> outputs.
inline std::vector<int32_t> execute(const Graph& g, const std::vector<int32_t>& inputs) {
    std::cerr << "execute nodes=" << g.nodes.size() << " inputs=" << g.inputs.size() << "\n";
    std::vector<int32_t> values(g.nodes.size(), 0);
    std::vector<int32_t> out(g.outputs.size(), 0);
    executeInto(g, inputs.data(), inputs.size(), out.data(), values.data());
    return out;
}

// Structural multiply graph: a cascaded decimal adder.
//
//  Inputs: a0..a_{d-1}, b0..b_{d-1}     (least significant first)
//  Outputs: r0..r_{2d-1}
//
//      p[i][j]   = a_i * b_j                  d^2 partial products
//      colsum[k] = sum of p[i][j] with i+j==k one long-multiplication column
//
//  Cascade (the ripple carry):
//      s_k     = colsum[k] + carry_{k-1}
//      digit_k = s_k % 10
//      carry_k = s_k / 10
//
// carry_k is an INTEGER, not a digit: for 4x4 a column sum peaks near 324, so
// the carry reaches about 35. The carry node is built in the same pass and fed
// into the next column, so the cascade is closed.
struct MulGraph {
    Graph   graph;
    int32_t overflowCarry = -1;   // carry out of the last column
};

MulGraph buildMulGraph(int digits);

struct Dataset {
    int      digits = 4;
    size_t   n      = 0;
    std::vector<int32_t> inputs;   // n * 2*digits
    std::vector<int32_t> targets;  // n * 2*digits
    std::vector<int32_t> a, b;     // source numbers, for reporting

    const int32_t* in(size_t e) const noexcept {
        return inputs.data() + e * static_cast<size_t>(2 * digits);
    }
    const int32_t* tg(size_t e) const noexcept {
        return targets.data() + e * static_cast<size_t>(2 * digits);
    }
};

// 10^e. int64 is required: 9-digit operands need up to 10^17.
int64_t ipow10(int e);

Dataset genExamples(size_t n, int digits, uint64_t seed);

struct BenchStats {
    size_t examples      = 0;
    size_t correctDigits = 0;
    size_t totalDigits   = 0;
    size_t correctWhole  = 0;   // examples with every digit correct
    double accuracyDigits  = 0.0;
    double accuracyWhole   = 0.0;
    double seconds         = 0.0;
    double examplesPerSec  = 0.0;
    size_t repeats         = 0;
};

BenchStats runBenchmark(const Graph& g, const Dataset& ds, double minSeconds);

// Cascade diagnostics: which column sums and carries actually occur.
struct CascadeInfo {
    int32_t maxColumnSum = 0;
    int32_t maxCarry     = 0;
    size_t  worst        = 0;
};

CascadeInfo analyzeCascade(const Dataset& ds);

// One candidate from a cosine search over the codebook.
struct QueryHit {
    int   id  = 0;
    float cos = -2.0f;
};


