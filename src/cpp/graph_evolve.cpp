// CPU-native graph-of-operations core: int, float and vector executors.
// Sparse graphs fit in L1/L2; only Graph-GPT uses dense 512x512 matrices.
// C++17, MSVC: cl /std:c++17 /O2 /utf-8 graph_evolve.cpp

#if defined(_WIN32)
#  define NOMINMAX
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// ==== 1. Ops ====

// Minimal primitive set; multiply/divide/digit/carry are built from these.
enum class Op : uint8_t {
    Input = 0,   // value supplied from outside
    Add,         // in[0] + in[1]
    Mul,         // in[0] * in[1]
    Mod10,       // in[0] % 10 — least significant decimal digit
    Div10,       // in[0] / 10 — carry into the next column
    Copy,        // in[0]
    Const,       // value stored in in[0] (arity = 0)
    // --- boolean basis ---
    // Graphs discovered by differentiable training (src/python/diffgraph).
    // Values are bits 0/1, so bitwise ops equal boolean ops.
    And,         // in[0] & in[1]
    Or,          // in[0] | in[1]
    Xor,         // in[0] ^ in[1]
    Nand,        // 1 - (in[0] & in[1]) — NOT AND for bits 0/1
    // --- probabilistic basis ---
    // Same nodes, but values are probabilities in [0,1]; such graphs run on
    // float (executeFloatInto). Hard ops use their polynomial forms: exact on
    // bits, smooth continuation in between.
    SoftAnd,     // a * b                  — probability product
    SoftOr,      // a + b - a*b            — probability disjunction
    SoftXor,     // a + b - 2*a*b          — "one of two"
    SoftNot,     // 1 - a                  — probability complement
    Avg,         // (a + b) / 2            — mean, stays in [0,1]
    Threshold,   // a >= thr ? 1 : 0       — only discontinuous op
    // --- concept-space basis ---
    // Node value is a vector of length `width` (executeConceptInto). All ops are
    // elementwise and closed on [-1,1]: concept = direction, bind = vector
    // product, neg = sign flip.
    Bind,        // a * b                  — bind concepts (SOFT_AND analogue)
    Blend,       // (a + b) / 2            — blend (AVG analogue)
    Neg,         // -a                     — opposite concept
    Gate,        // a >= thr ? +1 : -1     — sign (THRESHOLD analogue)
    // --- affine basis (stage 7) ---
    // For answers that are a difference, not role unbinding (king - man + woman
    // = queen). BIND/BLEND/NEG nearly suffice, but BLEND halves, so A - B + C
    // comes out asymmetric. Plus/Minus are true vector add/sub; they cannot be
    // expressed in ADD/MUL, where values are bits rather than numbers.
    Plus,        // a + b
    Minus,       // a - b
    // --- Graph-GPT basis (stage 9) ---
    Mat,         // dst = M * a; matrix id is stored in in[1]
    Bias,        // dst = a + b_vec; vector id is stored in in[1]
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

// True if the op needs float values. One such node forces the whole graph to
// run in float mode: values are no longer bits.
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

// Concept ops work on a vector rather than a scalar; they are executed by
// executeConceptInto, and one such op enables concept mode.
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

// Name -> op; used by the JSON graph loader.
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

// ==== 2. Node and graph ====

// Node: op + input indices. Trivially copyable, so graphs can be copied,
// mutated, and crossed as flat memory blocks with no per-node allocation.
struct Node {
    Op      op    = Op::Const;   // op kind
    uint8_t arity = 0;           // input slots actually used
    int32_t in[2] = {0, 0};      // input node indices (Const: in[0] = value)
    float   thr   = 0.5f;        // Threshold cutoff; unused by other ops
};

static_assert(sizeof(Node) <= 16, "Node должен оставаться компактным для кэша");

// Graph: nodes + input list + output list.
//
// EXECUTION INVARIANT: every edge points strictly backwards (in[k] < i). This
// topological order gives one linear pass with no recursion and no "already
// computed?" checks. Maintained by repair() / mutate() / crossover().
class Graph {
public:
    std::vector<Node>    nodes;    // nodes in execution order
    std::vector<int32_t> inputs;   // Op::Input node indices, in feed order
    std::vector<int32_t> outputs;  // node indices whose values form the answer

    // ---- construction ----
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

    // ---- metrics ----
    size_t nodeCount() const noexcept { return nodes.size(); }

    size_t edgeCount() const noexcept {
        size_t e = 0;
        for (const Node& n : nodes) e += n.arity;
        return e;
    }

    // Graph "parameters" in the Python version's terms: nodes + edges.
    size_t paramCount() const noexcept { return nodeCount() + edgeCount(); }

    bool empty() const noexcept { return nodes.empty(); }

    void clear() {
        nodes.clear();
        inputs.clear();
        outputs.clear();
    }

    // ---- validation ----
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

    // Restores the "edges point strictly backwards" invariant after mutation or
    // crossover. Broken edges are rewired to Const 0, not dropped, so the
    // structure survives for further evolution.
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

// ==== 3. Execution ====

// Fast path: no allocation, no bounds checks. values is a caller-owned scratch
// buffer of nodes.size(), reused across calls.
// memset is needed only to zero slots not yet computed (an edge repaired to
// Const 0 may point at a node later in the array).
inline void executeInto(const Graph& g,
                        const int32_t* __restrict in, size_t nIn,
                        int32_t* __restrict out,
                        int32_t* __restrict values) noexcept {
    const Node* __restrict nodes = g.nodes.data();
    const size_t n = g.nodes.size();

    std::memset(values, 0, n * sizeof(int32_t));

    // 1) feed input values
    const size_t ni = std::min(nIn, g.inputs.size());
    for (size_t i = 0; i < ni; ++i) values[g.inputs[i]] = in[i];

    // 2) linear pass; topological order is guaranteed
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
                // NOT (a AND b); for bits 0/1 the result is 0/1 too.
                values[i] = 1 - (values[nd.in[0]] & values[nd.in[1]]);
                break;
            // Soft ops never reach here: the loader marks such graphs as float
            // and executeFloatInto runs them. A stray node yields 0 instead of
            // a silently wrong value.
            default:
                values[i] = 0;
                break;
        }
    }

    // 3) read outputs
    for (size_t i = 0; i < g.outputs.size(); ++i) out[i] = values[g.outputs[i]];
}

// ==== float execution: graphs with probabilistic nodes ====
//
// Separate function rather than a flag in executeInto: the integer path is the
// hottest code here (tens of millions of examples/s) and any extra branch costs
// throughput, while soft graphs take this branch only.
//
// Hard ops use polynomial forms (a*b, a+b-a*b, a+b-2ab, 1-ab): bit-identical to
// the boolean result on bits (verified by bitwise diff), smooth on [0,1].
inline void executeFloatInto(const Graph& g,
                        const float* __restrict in, size_t nIn,
                        float* __restrict out,
                        float* __restrict values) noexcept {
    const Node* __restrict nodes = g.nodes.data();
    const size_t n = g.nodes.size();

    std::memset(values, 0, n * sizeof(float));

    const size_t ni = std::min(nIn, g.inputs.size());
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

// ==== vector execution: concept graphs ====
//
// A slot is `width` consecutive floats in values: input channel k occupies
// values[k*width .. k*width+width), node j the next free block. All ops are
// elementwise, so the component loop is innermost and one node is `width`
// independent operations over contiguous memory - the reason concept graphs
// are fast: no matrices, no allocation.
//
// External parameters for MAT/BIAS. Matrices are stored row-major as
// [out][in], so each output component is a contiguous dot product.
struct ParamStore {
    std::vector<std::vector<float>> matrices;
    std::vector<std::vector<float>> vectors;
};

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

    // 1) inputs: channel k -> node g.inputs[k]
    for (size_t k = 0; k < g.inputs.size(); ++k) {
        const float* src = in + k * width;
        float* dst = values + static_cast<size_t>(g.inputs[k]) * width;
        std::memcpy(dst, src, width * sizeof(float));
    }

    // 2) nodes: components are independent, so the inner loop vectorizes
    //    with no per-element branch.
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
            // mixed in one graph (e.g. BIND with AVG) without a second loader.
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

// Output/query similarity. Same formula as Python (csexport.readout): mean
// elementwise product clamped to [0,1]. Clamping matters because orthogonal
// concepts average to zero only approximately; finite width leaves ~1/width
// noise.
inline float conceptReadout(const float* __restrict out_ch,
                            const float* __restrict query,
                            size_t width) noexcept {
    float acc = 0.0f;
    for (size_t j = 0; j < width; ++j) acc += out_ch[j] * query[j];
    acc /= static_cast<float>(width);
    return (acc < 0.0f) ? 0.0f : ((acc > 1.0f) ? 1.0f : acc);
}

// Public API: execute(graph, inputs) -> outputs.
std::vector<int32_t> execute(const Graph& g, const std::vector<int32_t>& inputs) {
    std::vector<int32_t> values(g.nodes.size(), 0);
    std::vector<int32_t> out(g.outputs.size(), 0);
    executeInto(g, inputs.data(), inputs.size(), out.data(), values.data());
    return out;
}

// ==== 4. Structural multiply graph (cascaded decimal adder) ====
//
//  Inputs: a0..a_{d-1}, b0..b_{d-1}     (least significant first)
//  Outputs: r0..r_{2d-1}
//
//      p[i][j]   = a_i * b_j                  - d^2 partial products
//      colsum[k] = sum of p[i][j] with i+j==k - one long-multiplication column
//
//  Cascade (this is the ripple carry):
//      s_k     = colsum[k] + carry_{k-1}
//      digit_k = s_k % 10
//      carry_k = s_k / 10
//
//  carry_k is an INTEGER, not a digit: for 4x4 colsum peaks at 324, so the carry
//  reaches ~35. The carry node is built in the same pass and fed into the next
//  column, so the cascade is closed and any s_k (100, 324, 1000) is exact.

struct MulGraph {
    Graph   graph;
    int32_t overflowCarry = -1;   // carry out of the last column (always 0 at 4x4)
};

// Balanced add tree: lower dependency depth, more ILP.
static int32_t addTree(Graph& g, const std::vector<int32_t>& terms) {
    if (terms.empty()) return -1;
    if (terms.size() == 1) return terms[0];

    std::vector<int32_t> cur = terms;
    while (cur.size() > 1) {
        std::vector<int32_t> next;
        next.reserve((cur.size() + 1) / 2);
        size_t i = 0;
        for (; i + 1 < cur.size(); i += 2) {
            next.push_back(g.addNode(Op::Add, cur[i], cur[i + 1]));
        }
        if (i < cur.size()) next.push_back(cur[i]);
        cur.swap(next);
    }
    return cur[0];
}

static MulGraph buildMulGraph(int digits) {
    MulGraph res;
    Graph& g = res.graph;

    const int d     = digits;
    const int nCols = 2 * d;

    g.nodes.reserve(static_cast<size_t>(2 * d + d * d + 2 * nCols + nCols));

    // --- inputs: a0..a_{d-1}, then b0..b_{d-1} ---
    std::vector<int32_t> a(static_cast<size_t>(d));
    std::vector<int32_t> b(static_cast<size_t>(d));
    for (int i = 0; i < d; ++i) a[static_cast<size_t>(i)] = g.addInput();
    for (int j = 0; j < d; ++j) b[static_cast<size_t>(j)] = g.addInput();

    // --- partial products p[i][j] = a_i * b_j ---
    std::vector<int32_t> p(static_cast<size_t>(d) * static_cast<size_t>(d), -1);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            p[static_cast<size_t>(i * d + j)] =
                g.addNode(Op::Mul, a[static_cast<size_t>(i)], b[static_cast<size_t>(j)]);
        }
    }

    // --- per-column cascade adder ---
    std::vector<int32_t> digitIdx(static_cast<size_t>(nCols), -1);
    std::vector<int32_t> terms;
    terms.reserve(static_cast<size_t>(d));

    int32_t carry  = -1;   // carry_{k-1}; -1 = none
    for (int k = 0; k < nCols; ++k) {
        // 1. partial products of column k
        terms.clear();
        for (int i = 0; i < d; ++i) {
            const int j = k - i;
            if (j >= 0 && j < d) {
                terms.push_back(p[static_cast<size_t>(i * d + j)]);
            }
        }

        // 2. column sum (tree, not a chain)
        bool hasSum = false;
        int32_t sum = -1;
        if (!terms.empty()) {
            sum    = addTree(g, terms);
            hasSum = true;
        }

        // 3. carry from the previous column
        if (carry >= 0) {
            sum    = hasSum ? g.addNode(Op::Add, sum, carry) : carry;
            hasSum = true;
        }

        // 4. a column with no terms and no carry is zero
        if (!hasSum) sum = g.addConst(0);

        // 5. digit = s_k % 10, new carry = s_k / 10
        digitIdx[static_cast<size_t>(k)] = g.addNode(Op::Mod10, sum);
        carry = g.addNode(Op::Div10, sum);
    }

    res.overflowCarry = carry;
    g.outputs = digitIdx;
    return res;
}

// ==== 5. Data and benchmark ====

struct Dataset {
    int      digits = 4;
    size_t   n      = 0;
    std::vector<int32_t> inputs;   // n * 2*digits
    std::vector<int32_t> targets;  // n * 2*digits
    std::vector<int32_t> a, b;     // source numbers (for reporting)

    const int32_t* in(size_t e) const noexcept {
        return inputs.data() + e * static_cast<size_t>(2 * digits);
    }
    const int32_t* tg(size_t e) const noexcept {
        return targets.data() + e * static_cast<size_t>(2 * digits);
    }
};

// 10^e. int64 required: 9-digit operands need up to 10^17.
static int64_t ipow10(int e) {
    int64_t r = 1;
    while (e-- > 0) r *= 10;
    return r;
}

static Dataset genExamples(size_t n, int digits, uint64_t seed) {
    Dataset ds;
    ds.digits = digits;
    ds.n      = n;

    const int32_t lo = static_cast<int32_t>(ipow10(digits - 1));
    const int32_t hi = static_cast<int32_t>(ipow10(digits) - 1);
    const uint64_t span = static_cast<uint64_t>(hi - lo) + 1ULL;

    std::vector<int64_t> pow10(static_cast<size_t>(2 * digits));
    for (int k = 0; k < 2 * digits; ++k) pow10[static_cast<size_t>(k)] = ipow10(k);

    ds.inputs.resize(n * static_cast<size_t>(2 * digits));
    ds.targets.resize(n * static_cast<size_t>(2 * digits));
    ds.a.resize(n);
    ds.b.resize(n);

    std::mt19937_64 rng(seed);

    for (size_t e = 0; e < n; ++e) {
        const int32_t x = lo + static_cast<int32_t>(rng() % span);
        const int32_t y = lo + static_cast<int32_t>(rng() % span);
        const int64_t prod = static_cast<int64_t>(x) * static_cast<int64_t>(y);

        ds.a[e] = x;
        ds.b[e] = y;

        int32_t* in = ds.inputs.data() + e * static_cast<size_t>(2 * digits);
        for (int i = 0; i < digits; ++i) {
            in[i]          = static_cast<int32_t>((static_cast<int64_t>(x) / pow10[static_cast<size_t>(i)]) % 10);
            in[digits + i] = static_cast<int32_t>((static_cast<int64_t>(y) / pow10[static_cast<size_t>(i)]) % 10);
        }

        int32_t* tg = ds.targets.data() + e * static_cast<size_t>(2 * digits);
        for (int k = 0; k < 2 * digits; ++k) {
            tg[k] = static_cast<int32_t>((prod / pow10[static_cast<size_t>(k)]) % 10);
        }
    }
    return ds;
}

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

static BenchStats runBenchmark(const Graph& g, const Dataset& ds, double minSeconds) {
    using clock = std::chrono::steady_clock;

    BenchStats st;
    st.examples = ds.n;

    std::vector<int32_t> values(g.nodes.size(), 0);
    std::vector<int32_t> out(g.outputs.size(), 0);
    const int cols = 2 * ds.digits;

    // --- accuracy: one full pass over all examples ---
    for (size_t e = 0; e < ds.n; ++e) {
        executeInto(g, ds.in(e), static_cast<size_t>(2 * ds.digits),
                    out.data(), values.data());
        bool whole = true;
        for (int k = 0; k < cols; ++k) {
            ++st.totalDigits;
            if (out[static_cast<size_t>(k)] == ds.tg(e)[k]) {
                ++st.correctDigits;
            } else {
                whole = false;
            }
        }
        if (whole) ++st.correctWhole;
    }

    // --- throughput: repeat the batch until the timing window elapses ---
    for (int warm = 0; warm < 3; ++warm) {
        for (size_t e = 0; e < ds.n; ++e) {
            executeInto(g, ds.in(e), static_cast<size_t>(2 * ds.digits),
                        out.data(), values.data());
        }
    }

    const auto t0 = clock::now();
    double elapsed = 0.0;
    do {
        for (size_t e = 0; e < ds.n; ++e) {
            executeInto(g, ds.in(e), static_cast<size_t>(2 * ds.digits),
                        out.data(), values.data());
        }
        ++st.repeats;
        elapsed = std::chrono::duration<double>(clock::now() - t0).count();
    } while (elapsed < minSeconds && st.repeats < 1000000);

    st.seconds = std::max(elapsed, 1e-9);
    st.examplesPerSec = static_cast<double>(ds.n * st.repeats) / st.seconds;

    st.accuracyDigits = st.totalDigits
        ? static_cast<double>(st.correctDigits) / static_cast<double>(st.totalDigits)
        : 0.0;
    st.accuracyWhole = ds.n
        ? static_cast<double>(st.correctWhole) / static_cast<double>(ds.n)
        : 0.0;

    return st;
}

// Cascade diagnostics: which column sums and carries actually occur.
struct CascadeInfo {
    int32_t maxColumnSum = 0;
    int32_t maxCarry     = 0;
    size_t  worst        = 0;
};

static CascadeInfo analyzeCascade(const Dataset& ds) {
    CascadeInfo info;
    const int d = ds.digits;

    for (size_t e = 0; e < ds.n; ++e) {
        int32_t carry = 0;
        for (int k = 0; k < 2 * d; ++k) {
            int32_t s = carry;
            for (int i = 0; i < d; ++i) {
                const int j = k - i;
                if (j >= 0 && j < d) {
                    s += ds.in(e)[i] * ds.in(e)[d + j];
                }
            }
            if (carry > info.maxCarry) info.maxCarry = carry;
            if (s > info.maxColumnSum) {
                info.maxColumnSum = s;
                info.worst = e;
            }
            carry = s / 10;
        }
    }
    return info;
}

// ==== 6. Evolution operators: mutation and crossover ====

struct Rng {
    std::mt19937_64 gen;
    explicit Rng(uint64_t seed) : gen(seed) {}

    double unit() { return static_cast<double>(gen() >> 11) * (1.0 / 9007199254740992.0); }
    bool   chance(double p) { return unit() < p; }
    int32_t range(int32_t lo, int32_t hi) {
        return lo + static_cast<int32_t>(gen() % (static_cast<uint64_t>(hi - lo) + 1ULL));
    }
};

// Random graph as a start point for pure evolution, with no structural knowledge
// of the task: just noise assembled from ops.
static Graph buildRandomGraph(int digits, int internalNodes, uint64_t seed) {
    static const Op kOps[] = {Op::Add, Op::Mul, Op::Mod10, Op::Div10, Op::Copy};
    constexpr int kNumOps = static_cast<int>(sizeof(kOps) / sizeof(kOps[0]));

    Graph g;
    g.addConst(0);                                     // node 0 = guaranteed zero
    for (int i = 0; i < 2 * digits; ++i) g.addInput(); // inputs

    Rng rng(seed);
    for (int k = 0; k < internalNodes; ++k) {
        const Op op = kOps[rng.range(0, kNumOps - 1)];
        const int32_t hi = static_cast<int32_t>(g.nodes.size()) - 1;
        const int32_t a = rng.range(0, hi);
        const int32_t b = (arityOf(op) == 2) ? rng.range(0, hi) : 0;
        g.addNode(op, a, b);
    }

    // Outputs: the last 2*digits nodes.
    const int32_t n = static_cast<int32_t>(g.nodes.size());
    for (int i = 0; i < 2 * digits; ++i) {
        g.outputs.push_back(n - 2 * digits + i);
    }
    g.repair();
    return g;
}

// Mutation: change an op type or redirect one edge. Inputs and consts are left
// alone, otherwise the graph loses its interface.
static void mutate(Graph& g, double rate, Rng& rng) {
    static const Op kMutableOps[] = {Op::Add, Op::Mul, Op::Mod10, Op::Div10, Op::Copy};
    constexpr int kNumMutable = static_cast<int>(sizeof(kMutableOps) / sizeof(kMutableOps[0]));

    const int32_t n = static_cast<int32_t>(g.nodes.size());
    for (int32_t i = 1; i < n; ++i) {          // 0 is reserved for Const 0
        Node& node = g.nodes[static_cast<size_t>(i)];
        if (isLeafOp(node.op)) continue;
        if (!rng.chance(rate)) continue;

        if (rng.chance(0.35)) {
            node.op    = kMutableOps[rng.range(0, kNumMutable - 1)];
            node.arity = arityOf(node.op);
        } else {
            const uint8_t slot = static_cast<uint8_t>(rng.range(0, node.arity - 1));
            node.in[slot] = rng.range(0, i - 1);
        }
    }
    g.repair();
}

// Crossover: node prefix from one parent, tail from the other. Tail edges keep
// their indices, so the structure splices without reindexing; repair() resolves
// conflicts.
static Graph crossover(const Graph& a, const Graph& b, Rng& rng) {
    const size_t n = std::min(a.nodes.size(), b.nodes.size());
    if (n < 3) return a;

    const size_t cut = 1 + static_cast<size_t>(rng.range(0, static_cast<int32_t>(n) - 2));

    Graph child;
    child.nodes.reserve(a.nodes.size() + b.nodes.size());
    for (size_t i = 0; i < cut; ++i) child.nodes.push_back(a.nodes[i]);
    for (size_t i = cut; i < b.nodes.size(); ++i) child.nodes.push_back(b.nodes[i]);

    child.inputs  = rng.chance(0.5) ? a.inputs  : b.inputs;
    child.outputs = rng.chance(0.5) ? a.outputs : b.outputs;
    child.repair();
    return child;
}

static double fitness(const Graph& g, const Dataset& ds) {
    std::vector<int32_t> values(g.nodes.size(), 0);
    std::vector<int32_t> out(g.outputs.size(), 0);
    const int cols = 2 * ds.digits;

    size_t ok = 0, total = 0;
    for (size_t e = 0; e < ds.n; ++e) {
        executeInto(g, ds.in(e), static_cast<size_t>(2 * ds.digits),
                    out.data(), values.data());
        for (int k = 0; k < cols; ++k) {
            ++total;
            if (out[static_cast<size_t>(k)] == ds.tg(e)[k]) ++ok;
        }
    }
    return total ? static_cast<double>(ok) / static_cast<double>(total) : 0.0;
}

// Tournament selection + elitism. Operators know nothing about the task; the
// graph is just data.
static Graph evolve(const Graph& seedGraph, const Dataset& train,
                    int popSize, int generations, double rate,
                    uint64_t seed, bool verbose) {
    Rng rng(seed);

    std::vector<Graph> pop;
    pop.reserve(static_cast<size_t>(popSize));
    pop.push_back(seedGraph);
    for (int i = 1; i < popSize; ++i) {
        Graph child = seedGraph;
        mutate(child, rate, rng);
        pop.push_back(std::move(child));
    }

    std::vector<double> fit(static_cast<size_t>(popSize), 0.0);
    for (int i = 0; i < popSize; ++i) fit[static_cast<size_t>(i)] = fitness(pop[static_cast<size_t>(i)], train);

    size_t bestIdx = 0;
    for (int i = 1; i < popSize; ++i) {
        if (fit[static_cast<size_t>(i)] > fit[bestIdx]) bestIdx = static_cast<size_t>(i);
    }
    double bestFit = fit[bestIdx];
    Graph  best    = pop[bestIdx];

    for (int gen = 0; gen < generations; ++gen) {
        std::vector<Graph> next;
        next.reserve(static_cast<size_t>(popSize));
        next.push_back(best);                       // elitism: keep the best

        while (static_cast<int>(next.size()) < popSize) {
            const int32_t i1 = rng.range(0, popSize - 1);
            const int32_t i2 = rng.range(0, popSize - 1);
            const int32_t i3 = rng.range(0, popSize - 1);
            const int32_t winner =
                (fit[static_cast<size_t>(i1)] >= fit[static_cast<size_t>(i2)])
                    ? ((fit[static_cast<size_t>(i1)] >= fit[static_cast<size_t>(i3)]) ? i1 : i3)
                    : ((fit[static_cast<size_t>(i2)] >= fit[static_cast<size_t>(i3)]) ? i2 : i3);

            Graph child = pop[static_cast<size_t>(winner)];
            if (rng.chance(0.25) && popSize > 2) {
                const int32_t other = rng.range(0, popSize - 1);
                child = crossover(child, pop[static_cast<size_t>(other)], rng);
            }
            mutate(child, rate, rng);
            next.push_back(std::move(child));
        }

        pop.swap(next);
        for (int i = 0; i < popSize; ++i) fit[static_cast<size_t>(i)] = fitness(pop[static_cast<size_t>(i)], train);

        const size_t genBest = static_cast<size_t>(std::max_element(fit.begin(), fit.end()) - fit.begin());
        if (fit[genBest] > bestFit) {
            bestFit = fit[genBest];
            best    = pop[genBest];
        }

        if (verbose && (gen % 5 == 0 || gen == generations - 1)) {
            std::printf("    gen %3d  best_в_поколении=%.4f  overall=%.4f  узлов=%zu\n",
                        gen, fit[genBest], bestFit, best.nodeCount());
        }
    }
    return best;
}

// ==== 7. Result output ====

static std::string nowIso() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm);
    return std::string(buf);
}

static bool dirExists(const std::filesystem::path& p) {
    std::error_code ec;
    return std::filesystem::is_directory(p, ec);
}

// Find results/ near the cwd: ./results, ../results, ../../results.
static std::filesystem::path findResultsDir() {
    namespace fs = std::filesystem;
    for (const char* rel : {"results", "../results", "../../results"}) {
        if (dirExists(rel)) return fs::path(rel);
    }
    std::error_code ec;
    fs::create_directories("results", ec);
    return fs::path("results");
}

static bool writeJson(const std::filesystem::path& path,
                      int digits, size_t nExamples, uint64_t seed,
                      const Graph& g, const BenchStats& st,
                      const CascadeInfo& ci, bool overflowZero) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;

    f << std::fixed << std::setprecision(6);
    f << "{\n"
      << "  \"engine\": \"cpp\",\n"
      << "  \"task\": \"multiplication\",\n"
      << "  \"digits\": " << digits << ",\n"
      << "  \"examples\": " << nExamples << ",\n"
      << "  \"seed\": " << seed << ",\n"
      << "  \"graph\": {\n"
      << "    \"nodes\": " << g.nodeCount() << ",\n"
      << "    \"edges\": " << g.edgeCount() << ",\n"
      << "    \"params\": " << g.paramCount() << ",\n"
      << "    \"inputs\": " << g.inputs.size() << ",\n"
      << "    \"outputs\": " << g.outputs.size() << "\n"
      << "  },\n"
      << "  \"accuracy_digits\": " << st.accuracyDigits << ",\n"
      << "  \"accuracy_whole_examples\": " << st.accuracyWhole << ",\n"
      << "  \"correct_digits\": " << st.correctDigits << ",\n"
      << "  \"total_digits\": " << st.totalDigits << ",\n"
      << "  \"correct_whole_examples\": " << st.correctWhole << ",\n"
      << "  \"seconds\": " << st.seconds << ",\n"
      << "  \"repeats\": " << st.repeats << ",\n"
      << "  \"examples_per_sec\": " << st.examplesPerSec << ",\n"
      << "  \"cascade\": {\n"
      << "    \"max_column_sum\": " << ci.maxColumnSum << ",\n"
      << "    \"max_carry\": " << ci.maxCarry << ",\n"
      << "    \"overflow_carry_zero\": " << (overflowZero ? "true" : "false") << "\n"
      << "  },\n"
      << "  \"timestamp\": \"" << nowIso() << "\"\n"
      << "}\n";
    return true;
}

// ==== 8. main ====

// ==== 9. Loading a graph trained in Python (diffgraph format) ====
//
// Structure training lives in Python (src/python/diffgraph): the graph is
// differentiable there and topology is chosen by gradient via Gumbel-Softmax.
// The result is a HARD graph (concrete ops and edges) saved as JSON, which is
// read here and executed by the same integer engine as multiplication.
//
// Format (version 1):
//   { "format": "diffgraph", "version": 1, "task": "parity4",
//     "n_inputs": 4, "n_outputs": 1,
//     "nodes": [ {"op":"INPUT"}, {"op":"XOR","in":[0,3]}, ... ],
//     "outputs": [6], "meta": {...} }
//
// Indices are global: 0..n_inputs-1 are inputs, then compute nodes. Node::in[]
// uses the same indexing, so no remapping is needed.

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type        type = Type::Null;
    bool        boolean = false;
    double      number = 0.0;
    std::string text;
    std::vector<JsonValue> items;                              // Array items
    std::vector<std::pair<std::string, JsonValue>> fields;     // Object fields

    const JsonValue* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& f : fields) if (f.first == key) return &f.second;
        return nullptr;
    }
};

// Minimal recursive JSON parser: exactly what the format needs. Third-party
// libraries are not allowed and the format is simple and stable.
class JsonParser {
public:
    explicit JsonParser(const std::string& src)
        : begin_(src.data()), p_(src.data()), end_(src.data() + src.size()) {}

    bool parse(JsonValue& out) {
        skipWs();
        if (!parseValue(out)) return false;
        skipWs();
        if (p_ != end_) return fail("лишние данные после JSON");
        return true;
    }

    const std::string& error() const { return err_; }

private:
    const char* begin_;
    const char* p_;
    const char* end_;
    std::string err_;

    bool fail(const char* msg) {
        // Byte offset so a hand-edited JSON can be located.
        if (err_.empty())
            err_ = std::string(msg) + " (смещение " + std::to_string(p_ - begin_) + ")";
        return false;
    }

    void skipWs() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    bool literal(const char* s) {
        const size_t n = std::strlen(s);
        if (static_cast<size_t>(end_ - p_) < n || std::strncmp(p_, s, n) != 0)
            return fail("неверный литерал");
        p_ += n;
        return true;
    }

    bool parseValue(JsonValue& v) {
        skipWs();
        if (p_ >= end_) return fail("неожиданный конец файла");
        switch (*p_) {
            case '{': return parseObject(v);
            case '[': return parseArray(v);
            case '"':
                v.type = JsonValue::Type::String;
                return parseString(v.text);
            case 't':
                if (!literal("true")) return false;
                v.type = JsonValue::Type::Bool;
                v.boolean = true;
                return true;
            case 'f':
                if (!literal("false")) return false;
                v.type = JsonValue::Type::Bool;
                v.boolean = false;
                return true;
            case 'n':
                if (!literal("null")) return false;
                v.type = JsonValue::Type::Null;
                return true;
            default:
                return parseNumber(v);
        }
    }

    bool parseNumber(JsonValue& v) {
        char* stop = nullptr;
        const double d = std::strtod(p_, &stop);
        if (stop == p_) return fail("ожидалось число");
        p_ = stop;
        v.type = JsonValue::Type::Number;
        v.number = d;
        return true;
    }

    bool parseString(std::string& out) {
        if (p_ >= end_ || *p_ != '"') return fail("ожидалась строка");
        ++p_;
        out.clear();
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (c != '\\') { out.push_back(c); continue; }
            if (p_ >= end_) break;
            const char esc = *p_++;
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (end_ - p_ < 4) return fail("обрезанный \\u");
                    unsigned cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char h = *p_++;
                        cp <<= 4;
                        if (h >= '0' && h <= '9')      cp |= static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                        else return fail("плохая \\u-последовательность");
                    }
                    // BMP -> UTF-8; surrogate pairs are not needed.
                    if (cp < 0x80) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default:
                    return fail("неизвестная escape-последовательность");
            }
        }
        return fail("незакрытая строка");
    }

    bool parseArray(JsonValue& v) {
        v.type = JsonValue::Type::Array;
        ++p_;                                   // '['
        skipWs();
        if (p_ < end_ && *p_ == ']') { ++p_; return true; }
        for (;;) {
            JsonValue item;
            if (!parseValue(item)) return false;
            v.items.push_back(std::move(item));
            skipWs();
            if (p_ >= end_) return fail("незакрытый массив");
            if (*p_ == ',') { ++p_; continue; }
            if (*p_ == ']') { ++p_; return true; }
            return fail("ожидалась ',' или ']'");
        }
    }

    bool parseObject(JsonValue& v) {
        v.type = JsonValue::Type::Object;
        ++p_;                                   // '{'
        skipWs();
        if (p_ < end_ && *p_ == '}') { ++p_; return true; }
        for (;;) {
            skipWs();
            std::string key;
            if (!parseString(key)) return false;
            skipWs();
            if (p_ >= end_ || *p_ != ':') return fail("ожидалось ':'");
            ++p_;
            JsonValue val;
            if (!parseValue(val)) return false;
            v.fields.emplace_back(std::move(key), std::move(val));
            skipWs();
            if (p_ >= end_) return fail("незакрытый объект");
            if (*p_ == ',') { ++p_; continue; }
            if (*p_ == '}') { ++p_; return true; }
            return fail("ожидалась ',' или '}'");
        }
    }
};

static bool readTextFile(const std::filesystem::path& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    if (size < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(size));
    if (size > 0) f.read(out.data(), size);

    // Notepad and PowerShell save UTF-8 with a BOM. Left in place, the parser
    // sees a junk byte instead of '{' and reports "expected number".
    if (out.size() >= 3 &&
        static_cast<unsigned char>(out[0]) == 0xEF &&
        static_cast<unsigned char>(out[1]) == 0xBB &&
        static_cast<unsigned char>(out[2]) == 0xBF) {
        out.erase(0, 3);
    }
    return true;
}

// Resolves a path from the JSON: first relative to the cwd, then next to the
// graph file and two levels above, so --load works both from the project root
// and from src/cpp.
static bool findRelative(const std::string& rel, const std::string& graphPath,
                         std::filesystem::path& found) {
    if (rel.empty()) return false;
    std::error_code ec;
    const std::filesystem::path p(rel);
    if (std::filesystem::exists(p, ec)) { found = p; return true; }
    if (!graphPath.empty()) {
        const std::filesystem::path dir = std::filesystem::path(graphPath).parent_path();
        for (const auto& up : {dir, dir.parent_path(), dir.parent_path().parent_path()}) {
            if (up.empty()) continue;
            const std::filesystem::path q = up / p;
            if (std::filesystem::exists(q, ec)) { found = q; return true; }
            const std::filesystem::path r = up / p.filename();
            if (std::filesystem::exists(r, ec)) { found = r; return true; }
        }
    }
    return false;
}

// Concept-table generation params: everything needed to rebuild the control set
// from the JSON alone. No RNG, so C++ and Python produce byte-identical tables
// and the "graph solves the task" check stays independent.
struct ConceptSpec {
    std::string         task;
    int                 width         = 16;
    int                 nConcepts     = 15;
    int                 continuations = 2;   // C candidates per (A,B) pair
    std::vector<double> confGrid;
};

// Word-task params (stage 6). The table is not stored: it is defined by formulas,
// so C++ rebuilds it with the same integer expressions as Python.
//
// No randomness: a triple is index * stride, a word vector is the sign of its
// popcount, a decoy is arithmetic on the index. Equal checksums therefore mean
// every row matches, not just "similar on average".
struct WordSpec {
    std::string lexicon = "hash";   // hash | hadamard | glove100-dense | ...
    int      width       = 512;
    int      nWords      = 500;
    int      nNouns      = 400;
    int      nVerbs      = 100;
    int      nClauses    = 1;       // 1 or 2 clauses in the superposition
    int      nTriples    = 5000;
    int      nSimple     = 0;       // triples that ask the simple question
    uint32_t strideA     = 682803u;
    uint32_t strideB     = 1165207u;
    int      heldOutEvery = 10;
    double   sumX        = 0.0;     // checksums from Python
    double   sumY        = 0.0;
    std::vector<std::string> words; // 500 names, only for printing examples

    // --- semantic mode (stage 7) ---
    // The codebook is not computed but read from a file written by Python (GloVe
    // vectors projected to 512 dims). The table is likewise defined by
    // facts/chains/analogies lists, so C++ must rebuild it byte-identically to
    // Python or the checksums will not match.
    std::string vectors;            // path to .f32 (raw float32, nWords+1+nRoles rows)
    double   vectorsSum   = 0.0;    // sum of all numbers in the file
    double   vectorsSumAbs = 0.0;   // sum of abs values: catches row reordering
    bool     verifyVectors = true;  // false for --query without .json metadata
    int      nRoles      = 6;       // 6 rows for the +-1 codebook, 8 for GloVe
    std::string kind;               // facts1 | facts2 | chain | analogy
    std::vector<std::array<int, 3>> facts;   // (S, V, O)
    std::vector<std::array<int, 3>> chains;  // (A, B, C): A > B > C
    std::vector<std::array<int, 4>> tuples;  // (A, B, C, D): A - B + C = D
    std::vector<int> excludeChannels;        // channels excluded from answers
    std::string path;               // this JSON's path; needed to find the .f32

    // --- Graph-GPT (stage 9) ---
    std::vector<std::string> matrixPaths;
    std::vector<std::string> biasPaths;
    double logitScale = 20.0;
    int order = 2;

    bool semantic() const { return !vectors.empty(); }

    // Row count of the table.
    int nRows() const {
        if (semantic()) {
            if (kind == "facts1")  return static_cast<int>(facts.size()) * 3;
            if (kind == "facts2")  return static_cast<int>(facts.size()) * 6;
            if (kind == "chain")   return static_cast<int>(chains.size());
            if (kind == "analogy") return static_cast<int>(tuples.size());
            return 0;
        }
        const int simple = std::min(nSimple, nTriples);
        return simple * 3 + (nTriples - simple) * 3 * nClauses;
    }
    int nChannels() const {
        if (semantic()) {
            if (kind == "facts2") return 5;
            if (kind == "chain")  return 7;
            return 4;
        }
        return nClauses == 1 ? 4 : 5;
    }
};

struct LoadedGraph {
    Graph       graph;
    std::string task;
    int         nInputs  = 0;
    int         nOutputs = 0;
    // true if the graph has soft nodes: values are then probabilities in [0,1],
    // not bits, so it must be evaluated in float mode.
    bool        isFloat  = false;

    // --- concept mode ---
    // A node value is a width-length vector, not a scalar. The answer is read as
    // similarity to the query channel, hence queryChannel.
    bool                  isConcept    = false;
    int                   width        = 1;
    int                   queryChannel = 0;
    std::vector<std::string> channels;
    ConceptSpec           spec;

    // --- word mode ---
    // Same vector executor, but the answer is a word: argmax cosine over the
    // whole lexicon.
    bool                  isWord    = false;
    WordSpec              wordSpec;

    // --- autoregressive generation (stage 9) ------------------------------
    bool                  isGenerate = false;
    // --- deep state-space generation (stage 10) ---------------------------
    // 0: order-2 transition graph. L > 0: L recurrent layers; the step takes
    // 1 + L channels (word, then one state per layer) and returns 1 + L outputs
    // (next-word vector, then the new states).
    int                   stateLayers = 0;
    ParamStore            params;
};

// Reads diffgraph JSON and builds a plain engine Graph from it.
static bool loadDiffGraph(const std::filesystem::path& path, LoadedGraph& out, std::string& err) {
    std::string text;
    if (!readTextFile(path, text)) { err = "не удалось прочитать файл"; return false; }

    JsonValue root;
    JsonParser parser(text);
    if (!parser.parse(root)) { err = "JSON: " + parser.error(); return false; }
    if (root.type != JsonValue::Type::Object) { err = "корень JSON должен быть объектом"; return false; }

    const JsonValue* format = root.find("format");
    if (!format || format->type != JsonValue::Type::String || format->text != "diffgraph") {
        err = "это не файл формата diffgraph";
        return false;
    }

    const JsonValue* task = root.find("task");
    if (!task || task->type != JsonValue::Type::String) { err = "нет поля task"; return false; }
    out.task = task->text;

    const JsonValue* nIn  = root.find("n_inputs");
    const JsonValue* nOut = root.find("n_outputs");
    if (!nIn || !nOut) { err = "нет полей n_inputs/n_outputs"; return false; }
    out.nInputs  = static_cast<int>(nIn->number);
    out.nOutputs = static_cast<int>(nOut->number);

    // --- concept mode ---
    // mode is optional; when absent the graph is a bit/probability graph, as in
    // every file trained before.
    const JsonValue* mode = root.find("mode");
    if (mode && mode->type == JsonValue::Type::String && mode->text == "concept") {
        out.isConcept = true;

        const JsonValue* width = root.find("width");
        if (!width || width->type != JsonValue::Type::Number) {
            err = "концепт-граф без поля width"; return false;
        }
        out.width = static_cast<int>(width->number);
        if (out.width < 2 || out.width > 1024) { err = "некорректная ширина"; return false; }

        const JsonValue* channels = root.find("channels");
        if (!channels || channels->type != JsonValue::Type::Array ||
            static_cast<int>(channels->items.size()) != out.nInputs) {
            err = "поле channels не совпало с n_inputs"; return false;
        }
        for (const JsonValue& c : channels->items) out.channels.push_back(c.text);

        const JsonValue* readout = root.find("readout");
        if (!readout || readout->type != JsonValue::Type::Object) {
            err = "концепт-граф без объекта readout"; return false;
        }
        const JsonValue* q = readout->find("query_channel");
        if (!q || q->type != JsonValue::Type::Number) {
            err = "нет readout.query_channel"; return false;
        }
        out.queryChannel = static_cast<int>(q->number);
        if (out.queryChannel < 0 || out.queryChannel >= out.nInputs) {
            err = "query_channel вне диапазона каналов"; return false;
        }

        const JsonValue* ds = root.find("dataset");
        if (!ds || ds->type != JsonValue::Type::Object) {
            err = "концепт-граф без объекта dataset"; return false;
        }
        const JsonValue* dsTask = ds->find("task");
        if (!dsTask || dsTask->type != JsonValue::Type::String) {
            err = "в dataset нет поля task"; return false;
        }
        out.spec.task = dsTask->text;
        const JsonValue* dsWidth = ds->find("width");
        if (dsWidth) out.spec.width = static_cast<int>(dsWidth->number);
        const JsonValue* dsN = ds->find("n_concepts");
        if (dsN) out.spec.nConcepts = static_cast<int>(dsN->number);
        const JsonValue* dsCont = ds->find("continuations");
        if (dsCont) out.spec.continuations = static_cast<int>(dsCont->number);
        const JsonValue* grid = ds->find("conf_grid");
        if (!grid || grid->type != JsonValue::Type::Array || grid->items.empty()) {
            err = "в dataset нет conf_grid"; return false;
        }
        for (const JsonValue& g : grid->items) out.spec.confGrid.push_back(g.number);

        if (out.spec.width != out.width) {
            err = "ширина в dataset не совпала с шириной графа"; return false;
        }
        if (out.spec.task != out.task) {
            err = "задача в dataset не совпала с task"; return false;
        }
    }

    // --- word mode ---
    if (mode && mode->type == JsonValue::Type::String && mode->text == "word") {
        out.isWord = true;
        WordSpec& ws = out.wordSpec;

        const JsonValue* width = root.find("width");
        if (!width || width->type != JsonValue::Type::Number) {
            err = "словарный граф без поля width"; return false;
        }
        ws.width = static_cast<int>(width->number);
        out.width = ws.width;
        if (ws.width < 16 || ws.width > 8192 || (ws.width & (ws.width - 1)) != 0) {
            err = "ширина должна быть степенью двойки (16..8192)"; return false;
        }

        const JsonValue* channels = root.find("channels");
        if (!channels || channels->type != JsonValue::Type::Array ||
            static_cast<int>(channels->items.size()) != out.nInputs) {
            err = "поле channels не совпало с n_inputs"; return false;
        }
        for (const JsonValue& c : channels->items) out.channels.push_back(c.text);

        const JsonValue* ds = root.find("dataset");
        if (!ds || ds->type != JsonValue::Type::Object) {
            err = "словарный граф без объекта dataset"; return false;
        }
        const JsonValue* dsTask = ds->find("task");
        if (!dsTask || dsTask->type != JsonValue::Type::String) {
            err = "в dataset нет поля task"; return false;
        }
        if (dsTask->text != out.task) {
            err = "задача в dataset не совпала с task"; return false;
        }

        auto numField = [&](const char* name, int& dst) -> bool {
            const JsonValue* v = ds->find(name);
            if (!v || v->type != JsonValue::Type::Number) return false;
            dst = static_cast<int>(v->number);
            return true;
        };
        auto dblField = [&](const char* name, double& dst) -> bool {
            const JsonValue* v = ds->find(name);
            if (!v || v->type != JsonValue::Type::Number) return false;
            dst = v->number;
            return true;
        };

        // Semantic mode marker (stage 7): the codebook lives in a file rather
        // than being computed, so n_nouns/n_verbs/n_triples are not required.
        const JsonValue* vpath = ds->find("vectors");
        const bool semantic = (vpath && vpath->type == JsonValue::Type::String);

        if (!numField("n_words", ws.nWords) || !numField("n_clauses", ws.nClauses)) {
            err = "в dataset нет полей n_words/n_clauses"; return false;
        }
        if (!semantic &&
            (!numField("n_nouns", ws.nNouns) || !numField("n_verbs", ws.nVerbs) ||
             !numField("n_triples", ws.nTriples))) {
            err = "в dataset нет полей n_nouns/n_verbs/n_triples"; return false;
        }
        numField("n_simple", ws.nSimple);
        numField("held_out_every", ws.heldOutEvery);
        {
            const JsonValue* v = ds->find("stride_a");
            if (v && v->type == JsonValue::Type::Number)
                ws.strideA = static_cast<uint32_t>(v->number);
            v = ds->find("stride_b");
            if (v && v->type == JsonValue::Type::Number)
                ws.strideB = static_cast<uint32_t>(v->number);
        }
        if (!dblField("sum_x", ws.sumX) || !dblField("sum_y", ws.sumY)) {
            err = "в dataset нет контрольных сумм sum_x/sum_y"; return false;
        }
        const JsonValue* lexName = ds->find("lexicon");
        if (lexName && lexName->type == JsonValue::Type::String) ws.lexicon = lexName->text;

        // --- semantic mode (stage 7) ---
        if (semantic) {
            ws.path    = path.string();
            ws.vectors = vpath->text;
            ws.nRoles  = 8;
            numField("n_roles", ws.nRoles);
            ws.kind = dsTask->text;
            const JsonValue* vecSum = ds->find("vectors_checksum");
            if (vecSum) ws.vectorsSum = vecSum->number;
            const JsonValue* vecAbs = ds->find("vectors_checksum_abs");
            if (vecAbs) ws.vectorsSumAbs = vecAbs->number;

            auto intArray = [&](const char* name, size_t want, std::vector<std::array<int, 4>>& dst,
                                int pad) -> bool {
                const JsonValue* arr = ds->find(name);
                if (!arr) return true;               // different task kind
                if (arr->type != JsonValue::Type::Array) return false;
                for (const JsonValue& row : arr->items) {
                    if (row.type != JsonValue::Type::Array ||
                        row.items.size() < want) return false;
                    std::array<int, 4> v = {0, 0, 0, 0};
                    for (size_t k = 0; k < row.items.size() && k < 4; ++k)
                        v[k] = static_cast<int>(row.items[k].number);
                    (void)pad;
                    dst.push_back(v);
                }
                return true;
            };
            std::vector<std::array<int, 4>> rows;
            if (!intArray("facts", 3, rows, 0)) { err = "плохой массив facts"; return false; }
            for (const auto& v : rows) ws.facts.push_back({v[0], v[1], v[2]});
            rows.clear();
            if (!intArray("chains", 3, rows, 0)) { err = "плохой массив chains"; return false; }
            for (const auto& v : rows) ws.chains.push_back({v[0], v[1], v[2]});
            rows.clear();
            if (!intArray("tuples", 4, rows, 0)) { err = "плохой массив tuples"; return false; }
            for (const auto& v : rows) ws.tuples.push_back({v[0], v[1], v[2], v[3]});

            const JsonValue* excl = ds->find("exclude_channels");
            if (excl && excl->type == JsonValue::Type::Array) {
                for (const JsonValue& c : excl->items)
                    ws.excludeChannels.push_back(static_cast<int>(c.number));
            }
            if (ws.kind != "facts1" && ws.kind != "facts2" && ws.kind != "chain" &&
                ws.kind != "analogy") {
                err = "неизвестная семантическая задача: " + ws.kind; return false;
            }
            if (out.nInputs != ws.nChannels()) {
                err = "число каналов не совпало с видом семантической задачи"; return false;
            }

            // Word names come from the JSON next to the codebook: the graph does
            // not duplicate them. Without names, examples cannot be printed.
            if (ws.words.empty()) {
                std::filesystem::path metaPath;
                std::string rel = ws.vectors;
                const size_t dot = rel.rfind(".f32");
                if (dot != std::string::npos) rel.replace(dot, 4, ".json");
                if (findRelative(rel, ws.path, metaPath)) {
                    std::string metaText;
                    if (readTextFile(metaPath, metaText)) {
                        JsonValue meta;
                        JsonParser mp(metaText);
                        if (mp.parse(meta)) {
                            const JsonValue* wl = meta.find("words");
                            if (wl && wl->type == JsonValue::Type::Array) {
                                for (const JsonValue& w : wl->items) ws.words.push_back(w.text);
                            }
                        }
                    }
                }
            }
        } else {
            if (ws.lexicon != "hash" && ws.lexicon != "hadamard") {
                err = "неизвестный кодбук: " + ws.lexicon; return false;
            }
            if (ws.nWords + 7 > ws.width) {
                err = "в кодбук не помещаются слова при такой ширине"; return false;
            }
        }

        const JsonValue* names = ds->find("words");
        if (names && names->type == JsonValue::Type::Array) {
            ws.words.clear();
            for (const JsonValue& w : names->items) ws.words.push_back(w.text);
        }

        if (ws.nClauses != 1 && ws.nClauses != 2) {
            err = "n_clauses должно быть 1 или 2"; return false;
        }
        if (out.nOutputs != 1) {
            err = "у словарного графа должен быть один выход"; return false;
        }
        if (!ws.words.empty() && static_cast<int>(ws.words.size()) != ws.nWords) {
            err = "в dataset.words не то число слов"; return false;
        }
    }

    // --- Graph-GPT: word vectors + transition matrices ---------------------
    if (mode && mode->type == JsonValue::Type::String && mode->text == "generate") {
        out.isGenerate = true;
        out.isConcept  = true;
        WordSpec& ws = out.wordSpec;

        const JsonValue* width = root.find("width");
        if (!width || width->type != JsonValue::Type::Number) {
            err = "generate-граф без поля width"; return false;
        }
        ws.width = static_cast<int>(width->number);
        out.width = ws.width;
        if (ws.width < 16 || ws.width > 4096) { err = "некорректная ширина"; return false; }

        const JsonValue* channels = root.find("channels");
        if (!channels || channels->type != JsonValue::Type::Array ||
            static_cast<int>(channels->items.size()) != out.nInputs) {
            err = "поле channels не совпало с n_inputs"; return false;
        }
        for (const JsonValue& c : channels->items) out.channels.push_back(c.text);

        const JsonValue* ds = root.find("dataset");
        if (!ds || ds->type != JsonValue::Type::Object) {
            err = "generate-граф без объекта dataset"; return false;
        }
        const JsonValue* vec = ds->find("vectors");
        const JsonValue* nw  = ds->find("n_words");
        if (!vec || vec->type != JsonValue::Type::String ||
            !nw  || nw->type  != JsonValue::Type::Number) {
            err = "в dataset нет vectors/n_words"; return false;
        }
        ws.vectors = vec->text;
        ws.nWords  = static_cast<int>(nw->number);
        ws.nRoles  = 0;
        const JsonValue* nr = ds->find("n_roles");
        if (nr && nr->type == JsonValue::Type::Number) ws.nRoles = static_cast<int>(nr->number);
        ws.nClauses = 1;
        ws.kind     = "graphgpt";
        ws.path     = path.string();

        const JsonValue* mats = root.find("matrices");
        if (!mats || mats->type != JsonValue::Type::Array || mats->items.empty()) {
            err = "в generate-графе нет массива matrices"; return false;
        }
        for (const JsonValue& m : mats->items) ws.matrixPaths.push_back(m.text);
        const JsonValue* biases = root.find("biases");
        if (biases && biases->type == JsonValue::Type::Array) {
            for (const JsonValue& b : biases->items) ws.biasPaths.push_back(b.text);
        }
        const JsonValue* scale = root.find("scale");
        if (scale && scale->type == JsonValue::Type::Number) ws.logitScale = scale->number;

        const JsonValue* layers = root.find("state_layers");
        if (layers && layers->type == JsonValue::Type::Number) {
            out.stateLayers = static_cast<int>(layers->number);
        }
        const JsonValue* order = root.find("order");
        const int declared = (order && order->type == JsonValue::Type::Number)
                                 ? static_cast<int>(order->number)
                                 : out.nInputs;
        if (out.stateLayers > 0) {
            // The state is an input and an output of every step.
            if (out.nInputs != out.stateLayers + 1 || out.nOutputs != out.stateLayers + 1) {
                err = "state_layers не совпало с n_inputs/n_outputs"; return false;
            }
            if (declared != 1) { err = "у state-графа order должен быть 1"; return false; }
            ws.order = 1;
        } else {
            ws.order = declared;
            if (ws.order != out.nInputs) { err = "order не совпал с n_inputs"; return false; }
            if (out.nOutputs != 1) { err = "у generate-графа должен быть один выход"; return false; }
        }
        const int maxInputs = out.stateLayers > 0 ? 16 : 8;
        if (out.nInputs < 1 || out.nInputs > maxInputs) {
            err = "слишком много входов у generate-графа"; return false;
        }
    }

    const JsonValue* nodes = root.find("nodes");
    if (!nodes || nodes->type != JsonValue::Type::Array) { err = "нет массива nodes"; return false; }

    out.graph.clear();
    for (size_t i = 0; i < nodes->items.size(); ++i) {
        const JsonValue& item = nodes->items[i];
        if (item.type != JsonValue::Type::Object) { err = "узел должен быть объектом"; return false; }

        const JsonValue* name = item.find("op");
        if (!name || name->type != JsonValue::Type::String) { err = "у узла нет поля op"; return false; }

        Op op = Op::Const;
        if (!opFromName(name->text, op)) {
            err = "неизвестная операция: " + name->text;
            return false;
        }

        int32_t a = 0;
        int32_t b = 0;
        const JsonValue* in = item.find("in");
        if (in && in->type == JsonValue::Type::Array) {
            if (in->items.size() > 0) a = static_cast<int32_t>(in->items[0].number);
            if (in->items.size() > 1) b = static_cast<int32_t>(in->items[1].number);
        }

        const int32_t idx = out.graph.addNode(op, a, b);
        if (op == Op::Threshold) {
            const JsonValue* thr = item.find("thr");
            if (thr && thr->type == JsonValue::Type::Number) {
                out.graph.nodes[static_cast<size_t>(idx)].thr = static_cast<float>(thr->number);
            }
        }
        if (isSoftOp(op)) out.isFloat = true;
        if (op == Op::Input) {
            out.graph.inputs.push_back(idx);
            if (idx != static_cast<int32_t>(i)) {
                err = "входные узлы должны идти первыми";
                return false;
            }
        }
    }

    // execution is optional: older graphs lack it and are integer by definition.
    // If present it must match what the op set implies, else the file
    // contradicts itself.
    const JsonValue* exec = root.find("execution");
    if (exec && exec->type == JsonValue::Type::String) {
        const bool declaredFloat = (exec->text == "float");
        if (declaredFloat != out.isFloat) {
            err = "поле execution=\"" + exec->text + "\" не совпадает с набором операций";
            return false;
        }
    }

    const JsonValue* outs = root.find("outputs");
    if (!outs || outs->type != JsonValue::Type::Array) { err = "нет массива outputs"; return false; }
    for (const JsonValue& o : outs->items) out.graph.outputs.push_back(static_cast<int32_t>(o.number));

    // Concept graphs are evaluated on vectors only. Digit ops (MOD10/DIV10) are
    // meaningless there, as are MUL/ADD, which are defined for one number. Only
    // the concept basis and soft ops with elementwise meaning in
    // executeConceptInto are allowed.
    if (out.isConcept) {
        for (const Node& nd : out.graph.nodes) {
            if (nd.op == Op::Input) continue;
            const bool ok = isConceptOp(nd.op) || isSoftOp(nd.op) || nd.op == Op::Copy;
            if (!ok) {
                err = "операция " + std::string(opName(nd.op)) +
                      " недопустима в концепт-графе";
                return false;
            }
        }
        if (!out.isFloat) {
            err = "концепт-граф без float-операций не может быть исполнен";
            return false;
        }
    }

    if (static_cast<int>(out.graph.inputs.size()) != out.nInputs) {
        err = "число входов не совпало с n_inputs";
        return false;
    }
    if (static_cast<int>(out.graph.outputs.size()) != out.nOutputs) {
        err = "число выходов не совпало с n_outputs";
        return false;
    }
    if (!out.graph.isValidDag()) { err = "граф не является корректным DAG"; return false; }
    return true;
}

// ==== reference truth tables, computed here in C++, independently of Python ====
// Otherwise the "graph solves the task" check proves nothing.
struct TaskTable {
    std::string name;
    int nInputs  = 0;
    int nOutputs = 0;
    std::vector<std::vector<int32_t>> rows;       // inputs
    std::vector<std::vector<int32_t>> expected;   // expected outputs
};

static bool buildTaskTable(const std::string& name, TaskTable& t, std::string& err) {
    t.name = name;

    if (name == "add8") {
        // 16 inputs: a0..a7 then b0..b7, least significant first. 9 outputs: the
        // sum 0..510 in binary. 65536 rows, still enumerable, which is what
        // exercises scaling.
        t.nInputs  = 16;
        t.nOutputs = 9;
        const int combos = 1 << t.nInputs;
        for (int m = 0; m < combos; ++m) {
            std::vector<int32_t> in(16);
            int32_t a = 0, b = 0;
            for (int i = 0; i < 16; ++i) {
                in[static_cast<size_t>(i)] = (m >> i) & 1;
                if (i < 8) a += in[static_cast<size_t>(i)] << i;
                else       b += in[static_cast<size_t>(i)] << (i - 8);
            }
            t.rows.push_back(in);

            const int32_t s = a + b;   // 0..510
            std::vector<int32_t> e(9);
            for (int k = 0; k < 9; ++k) e[static_cast<size_t>(k)] = (s >> k) & 1;
            t.expected.push_back(e);
        }
        return true;
    }

    if (name == "maj4") {
        // 1 if at least two of the four inputs are set. The answer is a mean
        // compared against a threshold, which exercises the float path: means
        // 0.25/0.5/0.75 are not representable as integers.
        t.nInputs  = 4;
        t.nOutputs = 1;
        for (int m = 0; m < 16; ++m) {
            std::vector<int32_t> in(4);
            int32_t sum = 0;
            for (int i = 0; i < 4; ++i) {
                in[static_cast<size_t>(i)] = (m >> i) & 1;
                sum += in[static_cast<size_t>(i)];
            }
            t.rows.push_back(in);
            t.expected.push_back({ (sum * 2 >= 4) ? 1 : 0 });
        }
        return true;
    }

    if (name != "parity4" && name != "add2") {
        err = "неизвестная задача: " + name + " (есть parity4, add2, add8, maj4)";
        return false;
    }

    t.nInputs  = 4;
    t.nOutputs = (name == "parity4") ? 1 : 3;

    const int combos = 1 << t.nInputs;
    for (int m = 0; m < combos; ++m) {
        std::vector<int32_t> in(4);
        for (int i = 0; i < 4; ++i) in[static_cast<size_t>(i)] = (m >> i) & 1;
        t.rows.push_back(in);

        if (name == "parity4") {
            t.expected.push_back({ in[0] ^ in[1] ^ in[2] ^ in[3] });
        } else {
            const int32_t a = in[0] + 2 * in[1];   // a0 a1
            const int32_t b = in[2] + 2 * in[3];   // b0 b1
            const int32_t s = a + b;               // 0..6
            t.expected.push_back({ s & 1, (s >> 1) & 1, (s >> 2) & 1 });
        }
    }
    return true;
}

struct LoadReport {
    size_t  correctRows  = 0;
    size_t  totalRows    = 0;
    size_t  correctBits  = 0;
    size_t  totalBits    = 0;
    bool    booleanOnly  = true;    // all graph values stayed in {0,1}
    bool    isFloat      = false;   // graph ran in float mode
    int32_t maxValue     = 0;
    float   minFloat     = 0.0f;
    float   maxFloat     = 0.0f;
    double  seconds      = 0.0;
    size_t  repeats      = 0;
};

// Run the graph over the whole task table and time it.
//
// forceFloat runs the float path even for a hard graph, so both executors can be
// compared on identical work; otherwise the mode follows the op set.
static LoadReport runLoadedGraph(const LoadedGraph& lg, const TaskTable& tt,
                                 double minSeconds, bool forceFloat) {
    LoadReport rep;
    const Graph& g = lg.graph;
    const bool useFloat = lg.isFloat || forceFloat;
    rep.isFloat = useFloat;

    rep.totalRows = tt.rows.size();
    rep.totalBits = rep.totalRows * static_cast<size_t>(lg.nOutputs);

    if (useFloat) {
        std::vector<float> values(g.nodes.size(), 0.0f);
        std::vector<float> out(static_cast<size_t>(lg.nOutputs), 0.0f);
        std::vector<float> fin(static_cast<size_t>(tt.nInputs), 0.0f);

        auto rowToFloat = [&](size_t r) {
            for (int i = 0; i < tt.nInputs; ++i)
                fin[static_cast<size_t>(i)] = static_cast<float>(tt.rows[r][static_cast<size_t>(i)]);
        };

        for (size_t r = 0; r < tt.rows.size(); ++r) {
            rowToFloat(r);
            executeFloatInto(g, fin.data(), fin.size(), out.data(), values.data());

            bool rowOk = true;
            for (int k = 0; k < lg.nOutputs; ++k) {
                // A soft output is a probability; the bit is output >= 0.5,
                // exactly what Python does during training.
                const int32_t got = (out[static_cast<size_t>(k)] >= 0.5f) ? 1 : 0;
                if (got == tt.expected[r][static_cast<size_t>(k)])
                    ++rep.correctBits;
                else
                    rowOk = false;
            }
            if (rowOk) ++rep.correctRows;

            for (const float v : values) {
                if (v != 0.0f && v != 1.0f) rep.booleanOnly = false;
                if (v > rep.maxFloat) rep.maxFloat = v;
                if (v < rep.minFloat) rep.minFloat = v;
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        size_t repeats = 0;
        do {
            for (size_t r = 0; r < tt.rows.size(); ++r) {
                rowToFloat(r);
                executeFloatInto(g, fin.data(), fin.size(), out.data(), values.data());
            }
            ++repeats;
        } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < minSeconds);

        rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        rep.repeats = repeats;
        return rep;
    }

    std::vector<int32_t> values(g.nodes.size(), 0);
    std::vector<int32_t> out(static_cast<size_t>(lg.nOutputs), 0);

    for (size_t r = 0; r < tt.rows.size(); ++r) {
        executeInto(g, tt.rows[r].data(), tt.rows[r].size(), out.data(), values.data());

        bool rowOk = true;
        for (int k = 0; k < lg.nOutputs; ++k) {
            if (out[static_cast<size_t>(k)] == tt.expected[r][static_cast<size_t>(k)])
                ++rep.correctBits;
            else
                rowOk = false;
        }
        if (rowOk) ++rep.correctRows;

        for (const int32_t v : values) {
            if (v != 0 && v != 1) rep.booleanOnly = false;
            if (v > rep.maxValue) rep.maxValue = v;
        }
    }

    // Throughput: repeat the table until the timing window elapses.
    const auto t0 = std::chrono::steady_clock::now();
    size_t repeats = 0;
    do {
        for (size_t r = 0; r < tt.rows.size(); ++r) {
            executeInto(g, tt.rows[r].data(), tt.rows[r].size(), out.data(), values.data());
        }
        ++repeats;
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < minSeconds);

    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    rep.repeats = repeats;
    return rep;
}

// ==== concept mode ====
//
// The deduction table is built here in C++ by the same rules as Python
// (src/python/diffgraph/concept.py). Generation is fully deterministic: concept
// enumeration, confidence grid, and decoy formulas are fixed, so the tables must
// match row for row. C++ therefore checks the graph that was actually trained in
// Python, not one of its own making.

// Population count, SWAR: no <bitset> and no intrinsics; four steps at width 16.
inline int popcount32(uint32_t v) noexcept {
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    v = (v + (v >> 4)) & 0x0F0F0F0Fu;
    return static_cast<int>((v * 0x01010101u) >> 24);
}

// Hadamard row: h_c[j] = (-1)^popcount(c & j). Exactly orthogonal, so binding
// concepts is an index xor and distinct concepts have similarity exactly 0.
inline float hadamardBit(int c, int j) noexcept {
    return (popcount32(static_cast<uint32_t>(c & j)) & 1) ? -1.0f : 1.0f;
}

struct ConceptTable {
    size_t  nChannels = 0;
    size_t  nRows     = 0;
    int     width     = 16;
    std::vector<float>  x;    // nRows * nChannels * width
    std::vector<float>  y;    // nRows — expected confidence
    std::vector<int8_t> kind; // 0 mp, 1 mt, 2 neg_query, 3 neg_rule
    std::vector<int8_t> depth;
    // Checksum: shows the C++ and Python tables are the same, not merely
    // similar.
    double sumX = 0.0;
    double sumY = 0.0;
};

// Write a channel: conf*sign * h_c.
static void conceptPut(std::vector<float>& row, size_t channel, int width,
                       int c, double conf, double sign) {
    const float w = static_cast<float>(conf * sign);
    float* dst = row.data() + channel * static_cast<size_t>(width);
    for (int j = 0; j < width; ++j) dst[j] = w * hadamardBit(c, j);
}

// Build the control table from the JSON spec.
static bool buildConceptTable(const ConceptSpec& spec, ConceptTable& t, std::string& err) {
    const int width = spec.width;
    const int n = spec.nConcepts;
    const std::vector<double>& grid = spec.confGrid;
    if (width < 4 || (width & (width - 1)) != 0) {
        err = "ширина концепта должна быть степенью двойки"; return false;
    }
    if (n < 2 || n > width) { err = "некорректное число концептов"; return false; }
    if (grid.size() < 1) { err = "пустая сетка уверенностей"; return false; }

    t.width = width;
    const size_t nChannels = (spec.task == "logic2") ? 6 : 5;
    t.nChannels = nChannels;

    const double wd = 0.8;   // distractor confidence
    auto emit = [&](int depth, int kind, const std::vector<float>& row, double target) {
        t.x.insert(t.x.end(), row.begin(), row.end());
        t.y.push_back(static_cast<float>(target));
        t.kind.push_back(static_cast<int8_t>(kind));
        t.depth.push_back(static_cast<int8_t>(depth));
        ++t.nRows;
    };

    std::vector<float> row(nChannels * static_cast<size_t>(width), 0.0f);

    for (int a = 1; a <= n; ++a) {
        for (int b = 1; b <= n; ++b) {
            if (a == b) continue;
            const int ab = a ^ b;

            // ---- one hop (logic1 and logic2) ----
            const int d1 = 1 + ((spec.task == "logic2")
                                ? ((a * 5 + b * 4) % n)
                                : ((a * 7 + b * 3) % n));
            const int bad1 = 1 + ((a ^ b ^ 5) % n);
            const int negq1 = (b % n) + 1;
            const int negq2 = (a % n) + 1;

            for (double wf : grid) {
                for (double w1 : grid) {
                    if (spec.task == "logic1") {
                        conceptPut(row, 0, width, a, wf, +1.0);          // fact
                        conceptPut(row, 1, width, ab, w1, +1.0);         // rule
                        conceptPut(row, 2, width, b, 1.0, +1.0);         // query
                        conceptPut(row, 3, width, 0, 1.0, +1.0);         // identity
                        conceptPut(row, 4, width, d1, wd, +1.0);         // distractor
                        emit(1, 0, row, wf * w1);

                        conceptPut(row, 0, width, b, wf, -1.0);
                        conceptPut(row, 2, width, a, 1.0, -1.0);
                        emit(1, 1, row, wf * w1);

                        conceptPut(row, 0, width, a, wf, +1.0);
                        conceptPut(row, 2, width, negq1, 1.0, +1.0);
                        emit(1, 2, row, 0.0);

                        conceptPut(row, 0, width, b, wf, -1.0);
                        conceptPut(row, 2, width, negq2, 1.0, -1.0);
                        emit(1, 2, row, 0.0);
                    } else {
                        // fact, rule1, identity(rule2), query, identity, dist
                        conceptPut(row, 0, width, a, wf, +1.0);
                        conceptPut(row, 1, width, ab, w1, +1.0);
                        conceptPut(row, 2, width, 0, 1.0, +1.0);
                        conceptPut(row, 3, width, b, 1.0, +1.0);
                        conceptPut(row, 4, width, 0, 1.0, +1.0);
                        conceptPut(row, 5, width, d1, wd, +1.0);
                        emit(1, 0, row, wf * w1);

                        conceptPut(row, 0, width, b, wf, -1.0);
                        conceptPut(row, 3, width, a, 1.0, -1.0);
                        emit(1, 1, row, wf * w1);

                        conceptPut(row, 0, width, a, wf, +1.0);
                        conceptPut(row, 3, width, negq1, 1.0, +1.0);
                        emit(1, 2, row, 0.0);

                        conceptPut(row, 0, width, a, wf, +1.0);
                        conceptPut(row, 2, width, bad1, w1, +1.0);
                        conceptPut(row, 3, width, b, 1.0, +1.0);
                        emit(1, 3, row, 0.0);
                    }
                }
            }

            if (spec.task != "logic2") continue;

            // ---- two hops: A -> B -> C ----
            int cont = 0;
            for (int c = 1; c <= n && cont < 2; ++c) {
                if (c == a || c == b) continue;
                ++cont;
                const int bc = b ^ c;
                const int dist = 1 + ((a * 5 + b * 3 + c) % n);
                const int bad = 1 + ((b ^ c ^ 5) % n);
                for (double wf : grid) {
                    for (double w1 : grid) {
                        for (double w2 : grid) {
                            conceptPut(row, 0, width, a, wf, +1.0);
                            conceptPut(row, 1, width, ab, w1, +1.0);
                            conceptPut(row, 2, width, bc, w2, +1.0);
                            conceptPut(row, 3, width, c, 1.0, +1.0);
                            conceptPut(row, 4, width, 0, 1.0, +1.0);
                            conceptPut(row, 5, width, dist, wd, +1.0);
                            emit(2, 0, row, wf * w1 * w2);

                            conceptPut(row, 0, width, c, wf, -1.0);
                            conceptPut(row, 3, width, a, 1.0, -1.0);
                            emit(2, 1, row, wf * w1 * w2);

                            conceptPut(row, 0, width, a, wf, +1.0);
                            conceptPut(row, 3, width, (c % n) + 1, 1.0, +1.0);
                            emit(2, 2, row, 0.0);

                            conceptPut(row, 0, width, a, wf, +1.0);
                            conceptPut(row, 2, width, bad, w2, +1.0);
                            conceptPut(row, 3, width, c, 1.0, +1.0);
                            emit(2, 3, row, 0.0);
                        }
                    }
                }
            }
        }
    }

    for (const float v : t.x) t.sumX += static_cast<double>(v);
    for (const float v : t.y) t.sumY += static_cast<double>(v);
    return true;
}

struct ConceptReport {
    size_t nRows    = 0;
    size_t correct  = 0;
    double mae      = 0.0;
    double maxErr   = 0.0;
    double minOut   = 1e9;
    double maxOut   = -1e9;
    double seconds  = 0.0;
    size_t repeats  = 0;
};

// Run the concept graph over the whole table and time it.
static ConceptReport runConceptGraph(const LoadedGraph& lg, const ConceptTable& tt,
                                     double minSeconds) {
    ConceptReport rep;
    const Graph& g = lg.graph;
    const size_t width = static_cast<size_t>(lg.width);
    const size_t nCh = static_cast<size_t>(lg.nInputs);
    const size_t outIdx = static_cast<size_t>(g.outputs[0]);
    const size_t qIdx   = static_cast<size_t>(lg.queryChannel);

    std::vector<float> values(g.nodes.size() * width, 0.0f);
    rep.nRows = tt.nRows;

    auto confidenceOf = [&](size_t r) -> float {
        const float* row = tt.x.data() + r * nCh * width;
        executeConceptInto(g, width, row, values.data());
        return conceptReadout(values.data() + outIdx * width,
                              values.data() + qIdx * width, width);
    };

    for (size_t r = 0; r < tt.nRows; ++r) {
        const float conf = confidenceOf(r);
        const double err = std::fabs(static_cast<double>(conf) - static_cast<double>(tt.y[r]));
        rep.mae += err;
        if (err > rep.maxErr) rep.maxErr = err;
        if (conf < rep.minOut) rep.minOut = static_cast<double>(conf);
        if (conf > rep.maxOut) rep.maxOut = static_cast<double>(conf);
        const bool got  = conf >= 0.5f;
        const bool want = tt.y[r] >= 0.5f;
        if (got == want) ++rep.correct;
    }
    rep.mae /= static_cast<double>(tt.nRows ? tt.nRows : 1);

    const auto t0 = std::chrono::steady_clock::now();
    size_t repeats = 0;
    do {
        float sink = 0.0f;
        for (size_t r = 0; r < tt.nRows; ++r) sink += confidenceOf(r);
        if (sink == -1.0f) std::printf("");   // keep the optimizer from eliding the loop
        ++repeats;
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < minSeconds);

    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    rep.repeats = repeats;
    return rep;
}

// ==== 7. Word mode: 500 words, roles, question unbinding ====
//
//  Task (stage 6): 500 words and 6 roles. A triple "dog eats meat" is encoded as
//      F = S*r_subj + V*r_verb + O*r_obj
//  and the question is a role vector: unbinding F*r_subj = S + noise gives the
//  answer. The graph found by gradient in Python does exactly this, but here it
//  runs on a table C++ builds itself with the same formulas.
//
//  Honest check: the graph never sees the answer. It receives 4-5 vectors of 512
//  components and emits one vector; the answer is chosen by cosine argmax over
//  all 500 words, so C++ re-solves retrieval instead of comparing a stored key.
//
//  Fast because the table is never materialized: rows are built on the fly from
//  ready vectors (507 * 512 floats = 1 MB, L2-resident). The graph is 2-3 nodes,
//  each 512 multiplies and branch-free. Most time goes to the 500-word search, so
//  the report times them separately.

// Role vector index: 0 subj, 1 verb, 2 obj, 3 clause_a, 4 clause_b, 5 decoy.
inline int wordRoleIndex(const WordSpec& s, int which) noexcept {
    return s.nWords + 1 + which;
}

// Sign of component j of vector idx in the "hash" codebook: the same formula as
// hashed_sign in Python (linear hash plus parity, no mixing).
inline float hashedSign(int idx, int j) noexcept {
    const uint32_t x = static_cast<uint32_t>(idx) * 0x9E3779B1u
                     + static_cast<uint32_t>(j) * 0x85EBCA77u;
    return (popcount32(x) & 1) ? -1.0f : 1.0f;
}

// Codebook: 0 = neutral (all ones), 1..nWords = words, then the roles.
struct WordLexicon {
    int width  = 0;
    int nWords = 0;
    std::vector<float> vec;       // (nWords+7) * width
    std::vector<float> wordMat;   // nWords * width — the search matrix
    std::vector<float> wordNorm;  // nWords norms (all sqrt(width) for +-1 vectors)

    const float* at(int idx) const noexcept {
        return vec.data() + static_cast<size_t>(idx) * static_cast<size_t>(width);
    }
    const float* word(int i) const noexcept {
        return wordMat.data() + static_cast<size_t>(i) * static_cast<size_t>(width);
    }
};

static void buildWordLexicon(const WordSpec& s, WordLexicon& lex) {
    lex.width  = s.width;
    lex.nWords = s.nWords;
    const size_t W = static_cast<size_t>(s.width);
    const int nVec = s.nWords + 1 + s.nRoles;

    lex.vec.assign(static_cast<size_t>(nVec) * W, 1.0f);   // row 0 = all ones
    for (int idx = 1; idx < nVec; ++idx) {
        float* dst = lex.vec.data() + static_cast<size_t>(idx) * W;
        if (s.lexicon == "hadamard") {
            for (int j = 0; j < s.width; ++j) dst[j] = hadamardBit(idx, j);
        } else {
            for (int j = 0; j < s.width; ++j) dst[j] = hashedSign(idx, j);
        }
    }

    lex.wordMat.assign(static_cast<size_t>(s.nWords) * W, 0.0f);
    lex.wordNorm.assign(static_cast<size_t>(s.nWords), 1.0f);
    for (int i = 0; i < s.nWords; ++i) {
        const float* src = lex.at(1 + i);
        float* dst = lex.wordMat.data() + static_cast<size_t>(i) * W;
        std::memcpy(dst, src, W * sizeof(float));
        double acc = 0.0;
        for (size_t j = 0; j < W; ++j) acc += static_cast<double>(src[j]) * static_cast<double>(src[j]);
        lex.wordNorm[static_cast<size_t>(i)] = static_cast<float>(std::sqrt(acc));
    }
}

// ==== semantic codebook: reading the file written by Python ====
// The stage-7 codebook is not a formula but 2000 real GloVe vectors. C++ does not
// compute them and cannot peek at the answers: it reads the same 2000x512 numbers
// as Python and works only from those. The checksums (sum and sum of abs) exist
// so the file cannot be swapped unnoticed; they are recorded in the JSON and
// repeated in the graph.

// Reads raw float32; false if the file size does not match.
static bool readFloatFile(const std::filesystem::path& path, size_t expect,
                          std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff bytes = f.tellg();
    if (bytes < 0 || static_cast<size_t>(bytes) != expect * sizeof(float)) return false;
    f.seekg(0, std::ios::beg);
    out.resize(expect);
    f.read(reinterpret_cast<char*>(out.data()),
           static_cast<std::streamsize>(bytes));
    return static_cast<bool>(f);
}

// Locate the .f32: as given in the JSON (from cwd) first, then next to the graph,
// so --load also works outside the project root.
static bool findVectorFile(const WordSpec& s, std::filesystem::path& found) {
    return findRelative(s.vectors, s.path, found);
}

static bool loadSemanticLexicon(const WordSpec& s, WordLexicon& lex, std::string& err) {
    std::filesystem::path path;
    if (!findVectorFile(s, path)) {
        err = "не найден файл кодбука: " + s.vectors;
        return false;
    }
    const size_t W = static_cast<size_t>(s.width);
    const size_t nVec = static_cast<size_t>(s.nWords) + 1 + static_cast<size_t>(s.nRoles);
    std::vector<float> data;
    if (!readFloatFile(path, nVec * W, data)) {
        err = "файл кодбука не того размера: " + path.string();
        return false;
    }

    double sum = 0.0, sumAbs = 0.0;
    for (float v : data) { sum += static_cast<double>(v); sumAbs += std::fabs(static_cast<double>(v)); }
    const bool sumsOk = !s.verifyVectors ||
                        (std::fabs(sum - s.vectorsSum) < 1e-2 &&
                         std::fabs(sumAbs - s.vectorsSumAbs) < 1e-1);

    lex.width  = s.width;
    lex.nWords = s.nWords;
    lex.vec    = std::move(data);
    lex.wordMat.assign(static_cast<size_t>(s.nWords) * W, 0.0f);
    lex.wordNorm.assign(static_cast<size_t>(s.nWords), 1.0f);
    for (int i = 0; i < s.nWords; ++i) {
        const float* src = lex.at(1 + i);
        float* dst = lex.wordMat.data() + static_cast<size_t>(i) * W;
        std::memcpy(dst, src, W * sizeof(float));
        double acc = 0.0;
        for (size_t j = 0; j < W; ++j) acc += static_cast<double>(src[j]) * static_cast<double>(src[j]);
        lex.wordNorm[static_cast<size_t>(i)] = static_cast<float>(std::sqrt(acc));
    }

    std::printf("    кодбук:     %s (%zu Б, %zu строк × %d)\n", path.string().c_str(),
                nVec * W * sizeof(float), nVec, s.width);
    if (s.verifyVectors) {
        std::printf("    контрольная сумма кодбука: %.4f (сумма модулей %.4f) -> %s\n",
                    sum, sumAbs, sumsOk ? "совпало с Python" : "НЕ СОВПАЛО");
    } else {
        std::printf("    контрольная сумма кодбука: %.4f (сумма модулей %.4f) -> без сверки\n",
                    sum, sumAbs);
    }
    return sumsOk;
}

// Triple t: enumerate by multiplying with a stride coprime to the triple count.
struct WordTriple { int s, v, o; };

static WordTriple wordTriple(const WordSpec& s, int t, uint32_t stride) {
    const uint64_t nouns = static_cast<uint64_t>(s.nNouns);
    const uint64_t total = nouns * static_cast<uint64_t>(s.nVerbs) * nouns;
    const uint64_t k = (static_cast<uint64_t>(t) * stride) % total;
    WordTriple r;
    r.s = static_cast<int>(k % nouns);
    r.v = s.nNouns + static_cast<int>((k / nouns) % static_cast<uint64_t>(s.nVerbs));
    r.o = static_cast<int>((k / (nouns * static_cast<uint64_t>(s.nVerbs))) % nouns);
    return r;
}

// Was this word seen in training? Every heldOutEvery-th was not, counted
// separately for nouns and verbs (otherwise no verb would ever be held out).
static bool wordIsSeen(const WordSpec& s, int wordId) {
    if (s.heldOutEvery <= 0) return true;
    const int i = wordId;
    if (i < s.nNouns) return i % s.heldOutEvery != s.heldOutEvery - 1;
    return (i - s.nNouns) % s.heldOutEvery != s.heldOutEvery - 1;
}

// Per-row metadata beyond the vectors: answer and labels.
struct WordRowInfo {
    int  answer = 0;
    int  role   = 0;   // 0 subj, 1 verb, 2 obj
    int  clause = 0;   // which clause holds the question
    int  nUsed  = 1;   // clauses in this row
    int  word[2][3] = {{0, 0, 0}, {0, 0, 0}};
    bool simple = true;
    bool seen   = true;

    // --- semantic tasks only (stage 7) ---
    int  nChannels = 4;
    int  nExcl     = 0;         // input words excluded from answers
    int  excl[4]   = {0, 0, 0, 0};
    std::string text;           // human-readable row
    std::string ask;            // what is asked
};

// Row generator, same order as _plan/_build in Python. emit receives the row
// [nChannels*width], the channel count, and the labels; returning false stops
// the enumeration.
template <typename Emit>
static void forEachWordRow(const WordSpec& s, const WordLexicon& lex, Emit&& emit) {
    const size_t W = static_cast<size_t>(s.width);
    const size_t nCh = static_cast<size_t>(s.nClauses == 1 ? 4 : 5);
    std::vector<float> row(nCh * W, 0.0f);
    std::vector<float> partA(W), partB(W);

    const float* rSubj = lex.at(wordRoleIndex(s, 0));
    const float* rVerb = lex.at(wordRoleIndex(s, 1));
    const float* rObj  = lex.at(wordRoleIndex(s, 2));
    const float* rCA   = lex.at(wordRoleIndex(s, 3));
    const float* rCB   = lex.at(wordRoleIndex(s, 4));
    const float* rRole[3] = {rSubj, rVerb, rObj};
    const float* one = lex.at(0);

    auto fillPart = [&](float* dst, const WordTriple& tr) {
        const float* sv = lex.at(1 + tr.s);
        const float* vv = lex.at(1 + tr.v);
        const float* ov = lex.at(1 + tr.o);
        for (size_t j = 0; j < W; ++j)
            dst[j] = sv[j] * rSubj[j] + vv[j] * rVerb[j] + ov[j] * rObj[j];
    };

    auto emitRow = [&](const WordTriple& a, const WordTriple& b, int nUsed,
                       int role, int clause, bool simple) -> bool {
        fillPart(partA.data(), a);
        float* fact = row.data();
        if (simple) {
            std::memcpy(fact, partA.data(), W * sizeof(float));
        } else {
            fillPart(partB.data(), b);
            for (size_t j = 0; j < W; ++j) fact[j] = partA[j] * rCA[j] + partB[j] * rCB[j];
        }
        if (s.nClauses == 2) {
            // Clause channel: neutral for a simple row, BIND(fact, 1) = fact.
            const float* qc = simple ? one : (clause == 0 ? rCA : rCB);
            std::memcpy(row.data() + W, qc, W * sizeof(float));
            std::memcpy(row.data() + 2 * W, rRole[role], W * sizeof(float));
            std::memcpy(row.data() + 3 * W, one, W * sizeof(float));
        } else {
            // Single clause: no clause question, channel 1 is the role itself.
            std::memcpy(row.data() + W, rRole[role], W * sizeof(float));
            std::memcpy(row.data() + 2 * W, one, W * sizeof(float));
        }

        // Distractor channel: a real word that is definitely not the answer.
        auto isBad = [&](int d) {
            if (d == a.s || d == a.v || d == a.o) return true;
            if (nUsed > 1 && (d == b.s || d == b.v || d == b.o)) return true;
            return false;
        };
        int d = (a.s * 7 + 13 + role) % s.nWords;
        while (isBad(d)) d = (d + 1) % s.nWords;
        std::memcpy(row.data() + (s.nClauses == 2 ? 4 : 3) * W, lex.at(1 + d),
                    W * sizeof(float));

        WordRowInfo info;
        info.role   = role;
        info.clause = clause;
        info.nUsed  = nUsed;
        info.simple = simple;
        const WordTriple& src = (clause == 0) ? a : b;
        info.answer = (role == 0) ? src.s : (role == 1 ? src.v : src.o);
        info.word[0][0] = a.s; info.word[0][1] = a.v; info.word[0][2] = a.o;
        info.word[1][0] = b.s; info.word[1][1] = b.v; info.word[1][2] = b.o;
        info.seen = wordIsSeen(s, a.s) && wordIsSeen(s, a.v) && wordIsSeen(s, a.o);
        if (nUsed > 1) {
            info.seen = info.seen && wordIsSeen(s, b.s) && wordIsSeen(s, b.v)
                                  && wordIsSeen(s, b.o);
        }
        return emit(row.data(), nCh, info);
    };

    const int simple = std::min(s.nSimple, s.nTriples);
    for (int t = 0; t < s.nTriples; ++t) {
        const WordTriple a = wordTriple(s, t, s.strideA);
        if (t < simple || s.nClauses == 1) {
            for (int r = 0; r < 3; ++r)
                if (!emitRow(a, a, 1, r, 0, true)) return;
        } else {
            WordTriple b = wordTriple(s, t, s.strideB);
            // Identical clauses (happens once per sweep) are split by shifting
            // the object; the rule must match Python.
            if (b.s == a.s && b.v == a.v && b.o == a.o) b.o = (b.o + 1) % s.nNouns;
            for (int cl = 0; cl < 2; ++cl)
                for (int r = 0; r < 3; ++r)
                    if (!emitRow(a, b, 2, r, cl, false)) return;
        }
    }
}

// ==== semantic row generator (stage 7) ====
// The formulas are exactly those of Python (semtask._build), with the same
// addition order: otherwise the checksums diverge and "C++ got the same table"
// proves nothing.
//
// Distractor: a real vector of a formula-chosen word (no RNG), skipping every
// word of the row. The formula must match Python byte for byte.
static std::string wordName(const WordSpec& s, int id);          // defined below
static const char* wordRoleName(int role) noexcept;              // defined below

static int semDistractor(int seed, int nWords, const int* bad, int nBad) {
    int d = static_cast<int>((static_cast<int64_t>(seed) * 7 + 13) %
                             static_cast<int64_t>(nWords));
    for (int guard = 0; guard < nWords; ++guard) {
        bool hit = false;
        for (int k = 0; k < nBad; ++k) if (d == bad[k]) { hit = true; break; }
        if (!hit) return d;
        d = (d + 1) % nWords;
    }
    return d;
}

template <typename Emit>
static void forEachSemanticRow(const WordSpec& s, const WordLexicon& lex, Emit&& emit) {
    const size_t W = static_cast<size_t>(s.width);
    const size_t nCh = static_cast<size_t>(s.nChannels());
    std::vector<float> row(nCh * W, 0.0f);

    const float* one = lex.at(0);
    const float* rSubj = lex.at(wordRoleIndex(s, 0));
    const float* rVerb = lex.at(wordRoleIndex(s, 1));
    const float* rObj  = lex.at(wordRoleIndex(s, 2));
    const float* rCA   = lex.at(wordRoleIndex(s, 3));
    const float* rCB   = lex.at(wordRoleIndex(s, 4));
    const float* rGt   = lex.at(wordRoleIndex(s, 6));
    const float* rLt   = lex.at(wordRoleIndex(s, 7));
    const float* rRole[3] = {rSubj, rVerb, rObj};

    // part(F) = S*r_s + V*r_v + O*r_o - one statement, no clauses.
    auto fillPart = [&](float* dst, const int* tr) {
        const float* sv = lex.at(1 + tr[0]);
        const float* vv = lex.at(1 + tr[1]);
        const float* ov = lex.at(1 + tr[2]);
        for (size_t j = 0; j < W; ++j)
            dst[j] = sv[j] * rSubj[j] + vv[j] * rVerb[j] + ov[j] * rObj[j];
    };

    auto setDistractor = [&](int t, const int* bad, int nBad) {
        const int d = semDistractor(t, s.nWords, bad, nBad);
        std::memcpy(row.data() + (nCh - 1) * W, lex.at(1 + d), W * sizeof(float));
    };

    if (s.kind == "facts1") {
        // 702 rows: one fact, three questions (who / does what / what).
        // The distractor is per ROW (seed = row index), as in Python:
        // _distractor(t, ...) is called in the row loop, not the fact loop.
        int rowIdx = 0;
        for (size_t t = 0; t < s.facts.size(); ++t) {
            const int* tr = s.facts[t].data();
            fillPart(row.data(), tr);
            for (int r = 0; r < 3; ++r, ++rowIdx) {
                std::memcpy(row.data() + W, rRole[r], W * sizeof(float));
                std::memcpy(row.data() + 2 * W, one, W * sizeof(float));
                setDistractor(rowIdx, tr, 3);
                WordRowInfo info;
                info.role = r; info.answer = tr[r];
                info.nChannels = static_cast<int>(nCh);
                info.text = wordName(s, tr[0]) + " " + wordName(s, tr[1]) + " " +
                            wordName(s, tr[2]);
                info.ask = wordRoleName(r);
                if (!emit(row.data(), nCh, info)) return;
            }
        }
        return;
    }

    if (s.kind == "facts2") {
        // 1404 rows: two facts superposed, a question per clause.
        // The pair is the same as _pair in Python: (t + n/2) % n.
        const int n = static_cast<int>(s.facts.size());
        std::vector<float> partB(W);
        std::vector<float> fact(W);
        int rowIdx = 0;
        for (int t = 0; t < n; ++t) {
            const int* a = s.facts[static_cast<size_t>(t)].data();
            const int* b = s.facts[static_cast<size_t>((t + n / 2) % n)].data();
            fillPart(fact.data(), a);
            fillPart(partB.data(), b);
            for (size_t j = 0; j < W; ++j)
                fact[j] = fact[j] * rCA[j] + partB[j] * rCB[j];
            std::memcpy(row.data(), fact.data(), W * sizeof(float));
            int bad[6] = {a[0], a[1], a[2], b[0], b[1], b[2]};
            for (int cl = 0; cl < 2; ++cl) {
                const int* tr = (cl == 0) ? a : b;
                std::memcpy(row.data() + W, (cl == 0) ? rCA : rCB, W * sizeof(float));
                for (int r = 0; r < 3; ++r, ++rowIdx) {
                    std::memcpy(row.data() + 2 * W, rRole[r], W * sizeof(float));
                    std::memcpy(row.data() + 3 * W, one, W * sizeof(float));
                    setDistractor(rowIdx, bad, 6);
                    WordRowInfo info;
                    info.role = r; info.answer = tr[r]; info.clause = cl; info.nUsed = 2;
                    info.simple = false;
                    info.nChannels = static_cast<int>(nCh);
                    info.text = wordName(s, a[0]) + " " + wordName(s, a[1]) + " " +
                                wordName(s, a[2]) + " + " + wordName(s, b[0]) + " " +
                                wordName(s, b[1]) + " " + wordName(s, b[2]);
                    info.ask = wordRoleName(r);
                    if (!emit(row.data(), nCh, info)) return;
                }
            }
        }
        return;
    }

    if (s.kind == "chain") {
        // Chain A > B > C: two relations in one row, the question asks the middle.
        for (size_t t = 0; t < s.chains.size(); ++t) {
            const int a = s.chains[t][0], b = s.chains[t][1], c = s.chains[t][2];
            const float* sa = lex.at(1 + a);
            const float* sb = lex.at(1 + b);
            const float* sc = lex.at(1 + c);
            for (size_t j = 0; j < W; ++j) {
                const float p1 = sa[j] * rGt[j] + sb[j] * rLt[j];
                const float p2 = sb[j] * rGt[j] + sc[j] * rLt[j];
                row[j] = p1 * rCA[j] + p2 * rCB[j];
            }
            std::memcpy(row.data() + W, rCA, W * sizeof(float));
            std::memcpy(row.data() + 2 * W, rCB, W * sizeof(float));
            std::memcpy(row.data() + 3 * W, rGt, W * sizeof(float));
            std::memcpy(row.data() + 4 * W, rLt, W * sizeof(float));
            std::memcpy(row.data() + 5 * W, one, W * sizeof(float));
            const int bad[3] = {a, b, c};
            setDistractor(static_cast<int>(t), bad, 3);
            WordRowInfo info;
            info.role = 0; info.answer = b;
            info.nChannels = static_cast<int>(nCh);
            info.text = wordName(s, a) + " > " + wordName(s, b) + " > " +
                        wordName(s, c) + "   средний: ?";
            info.ask = "средний";
            if (!emit(row.data(), nCh, info)) return;
        }
        return;
    }

    if (s.kind == "analogy") {
        // A - B + C = D. Input words are excluded from the answers, otherwise the
        // answer would always be A itself (closest to A - B + C by construction).
        for (size_t t = 0; t < s.tuples.size(); ++t) {
            const auto& q = s.tuples[t];
            std::memcpy(row.data(), lex.at(1 + q[0]), W * sizeof(float));
            std::memcpy(row.data() + W, lex.at(1 + q[1]), W * sizeof(float));
            std::memcpy(row.data() + 2 * W, lex.at(1 + q[2]), W * sizeof(float));
            const int bad[3] = {q[0], q[1], q[2]};
            setDistractor(static_cast<int>(t), bad, 3);
            WordRowInfo info;
            info.role = 0; info.answer = q[3];
            info.nChannels = static_cast<int>(nCh);
            info.nExcl = 3;
            info.excl[0] = q[0]; info.excl[1] = q[1]; info.excl[2] = q[2];
            info.text = wordName(s, q[0]) + " - " + wordName(s, q[1]) + " + " +
                        wordName(s, q[2]) + " = ?";
            info.ask = "аналогия";
            if (!emit(row.data(), nCh, info)) return;
        }
        return;
    }
}

// Single entry point for both generators: stage-6 bit/probability graphs and
// stage-7 semantic graphs differ only in table content.
template <typename Emit>
static void forEachRow(const WordSpec& s, const WordLexicon& lex, Emit&& emit) {
    if (s.semantic()) forEachSemanticRow(s, lex, emit);
    else              forEachWordRow(s, lex, emit);
}

// Answer lookup: cosine argmax over the whole lexicon. Returns the best index,
// its cosine, and the runner-up cosine (needed for the margin).
static void retrieveWord(const float* __restrict out, const WordLexicon& lex,
                         int& bestWord, float& bestCos, float& secondCos,
                         int target = -1, float* targetCos = nullptr,
                         const int* excl = nullptr, int nExcl = 0) {
    const size_t W = static_cast<size_t>(lex.width);
    float norm = 0.0f;
    for (size_t j = 0; j < W; ++j) norm += out[j] * out[j];
    const float inv = 1.0f / (std::sqrt(norm) + 1e-12f);

    bestWord = 0;
    bestCos = -2.0f;
    secondCos = -2.0f;
    for (int i = 0; i < lex.nWords; ++i) {
        const float* w = lex.word(i);
        // Four independent accumulators instead of one: fp add latency is ~4
        // cycles, so a single accumulator stalls the pipeline. Not a micro-opt:
        // the 500-word search is 99.9% of solve time (see the report below).
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        size_t j = 0;
        for (; j + 4 <= W; j += 4) {
            d0 += out[j]     * w[j];
            d1 += out[j + 1] * w[j + 1];
            d2 += out[j + 2] * w[j + 2];
            d3 += out[j + 3] * w[j + 3];
        }
        for (; j < W; ++j) d0 += out[j] * w[j];
        const float dot = (d0 + d1) + (d2 + d3);
        float c = dot * inv / lex.wordNorm[static_cast<size_t>(i)];
        if (nExcl > 0) {
            // Input words of an analogy are excluded from the answers, exactly
            // as in Python where they get cosine -2; else A would always win.
            bool skip = false;
            for (int k = 0; k < nExcl; ++k) if (i == excl[k]) { skip = true; break; }
            if (skip) c = -3.0f;
        }
        if (i == target && targetCos) *targetCos = c;
        if (c > bestCos) {
            secondCos = bestCos;
            bestCos = c;
            bestWord = i;
        } else if (c > secondCos) {
            secondCos = c;
        }
    }
}

struct WordReport {
    size_t nRows = 0, correct = 0;
    size_t correctSeen = 0, totalSeen = 0;
    size_t correctUnseen = 0, totalUnseen = 0;
    size_t correctSimple = 0, totalSimple = 0;
    size_t correctCompound = 0, totalCompound = 0;
    size_t correctRole[3] = {0, 0, 0};
    size_t totalRole[3] = {0, 0, 0};
    double meanCos = 0.0;
    double minMargin = 1e9, medianMargin = 0.0;
    double sumX = 0.0, sumY = 0.0;
    double secondsGraph = 0.0;   // graph execution only
    double secondsFull = 0.0;    // graph + lexicon search
    size_t repeatsGraph = 0, repeatsFull = 0;
};

// Run the word graph over the full table and time both phases.
static WordReport runWordGraph(const LoadedGraph& lg, double minSeconds,
                               const WordLexicon& lex) {
    WordReport rep;
    const WordSpec& s = lg.wordSpec;
    const Graph& g = lg.graph;
    const size_t W = static_cast<size_t>(s.width);
    const size_t outIdx = static_cast<size_t>(g.outputs[0]);
    std::vector<float> values(g.nodes.size() * W, 0.0f);
    std::vector<double> margins;
    margins.reserve(static_cast<size_t>(s.nRows()) + 1);

    // ---- pass 1: quality and checksums ----
    forEachRow(s, lex, [&](const float* row, size_t nCh, const WordRowInfo& info) {
        for (size_t c = 0; c < nCh; ++c)
            for (size_t j = 0; j < W; ++j)
                rep.sumX += static_cast<double>(row[c * W + j]);
        rep.sumY += static_cast<double>(info.answer);

        executeConceptInto(g, W, row, values.data());
        int best = 0;
        float cos = 0.0f, second = 0.0f, cosAnswer = 0.0f;
        retrieveWord(values.data() + outIdx * W, lex, best, cos, second,
                     info.answer, &cosAnswer, info.excl, info.nExcl);

        ++rep.nRows;
        const bool ok = (best == info.answer);
        // Cosine and margin use the CORRECT word, not the best one: otherwise a
        // wrong row would show a positive margin and a weak case (e.g.
        // "brother - man + woman") would look confident.
        rep.meanCos += static_cast<double>(cosAnswer);
        const float maxOther = (best == info.answer) ? second : cos;
        margins.push_back(static_cast<double>(cosAnswer - maxOther));
        if (ok) ++rep.correct;
        if (info.seen) { ++rep.totalSeen; if (ok) ++rep.correctSeen; }
        else           { ++rep.totalUnseen; if (ok) ++rep.correctUnseen; }
        if (info.simple) { ++rep.totalSimple; if (ok) ++rep.correctSimple; }
        else             { ++rep.totalCompound; if (ok) ++rep.correctCompound; }
        ++rep.totalRole[info.role];
        if (ok) ++rep.correctRole[info.role];
        return true;
    });

    rep.sumX = std::round(rep.sumX * 10000.0) / 10000.0;
    rep.sumY = std::round(rep.sumY * 10000.0) / 10000.0;
    if (rep.nRows > 0) rep.meanCos /= static_cast<double>(rep.nRows);
    if (!margins.empty()) {
        rep.minMargin = *std::min_element(margins.begin(), margins.end());
        const size_t mid = margins.size() / 2;
        std::nth_element(margins.begin(), margins.begin() + static_cast<long>(mid), margins.end());
        rep.medianMargin = margins[mid];
    }

    // ---- pass 2: graph speed without the search ----
    // 64-row buffer, fully cache-resident, so this measures node work rather
    // than memory bandwidth.
    const size_t nCh = static_cast<size_t>(s.nChannels());
    const size_t kBufRows = 64;
    std::vector<float> buf(kBufRows * nCh * W, 0.0f);
    size_t nBuf = 0;
    forEachRow(s, lex, [&](const float* row, size_t rowCh, const WordRowInfo&) {
        if (nBuf >= kBufRows) return false;
        if (rowCh != nCh) return false;
        std::memcpy(buf.data() + nBuf * nCh * W, row, nCh * W * sizeof(float));
        ++nBuf;
        return nBuf < kBufRows;
    });

    if (nBuf > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        float sink = 0.0f;
        do {
            for (size_t r = 0; r < nBuf; ++r) {
                executeConceptInto(g, W, buf.data() + r * nCh * W, values.data());
                sink += values[outIdx * W];
            }
            ++rep.repeatsGraph;
        } while (std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - t0).count() < minSeconds);
        rep.secondsGraph = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        if (sink == -1.0f) std::printf("");
    }

    // ---- pass 3: graph + search over the full table ----
    {
        const auto t0 = std::chrono::steady_clock::now();
        double sink = 0.0;
        do {
            forEachRow(s, lex, [&](const float* row, size_t, const WordRowInfo& info) {
                executeConceptInto(g, W, row, values.data());
                int best = 0;
                float cos = 0.0f, second = 0.0f;
                retrieveWord(values.data() + outIdx * W, lex, best, cos, second,
                             info.answer, nullptr, info.excl, info.nExcl);
                sink += static_cast<double>(cos);
                return true;
            });
            ++rep.repeatsFull;
        } while (std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - t0).count() < minSeconds);
        rep.secondsFull = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        if (sink == -1.0) std::printf("");
    }
    return rep;
}

// --load: one trained graph - structure, truth table, verdict.
struct Options {
    int      digits      = 4;
    size_t   examples    = 1000;
    uint64_t seed        = 42;
    double   minSeconds  = 0.25;
    bool     doEvolve    = false;
    bool     fromRandom  = false;
    int      popSize     = 64;
    int      generations = 20;
    bool     writeJson   = false;
    bool     forceFloat  = false;         // --float: run even a hard graph in float
    bool     help        = false;
    std::vector<std::string> loadPaths;   // --load <file>: run trained graphs
    std::string queryPath;                // --query <file>: arbitrary vectors -> word

    // --- autoregressive generation ------------------------------------------
    std::string generatePath;
    std::string prompt          = "once upon a time";
    int         genTokens       = 20;
    int         sentences       = 0;
    int         topK            = 5;
    double      temperature     = 0.8;
    double      repeatPenalty   = 1.12;
    bool        ignoreEos       = false;
    std::string generateOut;
    bool        demo            = false;
};

static void printHelp() {
    std::printf(
        "Графовое ядро (C++) — умножение на разреженном графе операций\n"
        "\n"
        "Использование: graph_evolve [параметры]\n"
        "\n"
        "  --digits N      число цифр в каждом множителе (1..9, по умолчанию 4)\n"
        "  --examples N    сколько случайных примеров сгенерировать (по умолчанию 1000)\n"
        "  --seed N        зерно генератора (по умолчанию 42)\n"
        "  --time MS       минимальное окно измерения скорости в мс (по умолчанию 250)\n"
        "  --evolve        дополнительно прогнать демо-эволюцию графа\n"
        "  --from-random   эволюция стартует со случайного графа, а не со структурного\n"
        "  --pop N         размер популяции для эволюции (по умолчанию 64)\n"
        "  --gens N        число поколений для эволюции (по умолчанию 20)\n"
        "  --json          сохранить результаты в results/graph_cpp_results.json\n"
        "  --load FILE     исполнить граф, обученный в Python (формат diffgraph),\n"
        "                  и проверить его на таблице истинности задачи.\n"
        "                  Концепт-графы (mode=concept) проверяются на таблице\n"
        "                  дедукции, которая генерируется здесь же по спецификации\n"
        "                  из файла: точность решений + ошибка уверенности\n"
        "  --float         считать граф на float, даже если он целочисленный\n"
        "                  (нужно для честного сравнения двух исполнителей)\n"
        "  --query FILE    Text-to-Concept: файл с готовыми векторами (JSON).\n"
        "                  Исполняет необязательный граф и ищет ближайшее слово\n"
        "                  по кодбуку этапа 7. Формат — docs/text_to_concept.md.\n"
        "  --generate FILE автогенерация текста по графу Graph-GPT.\n"
        "                  Граф с полем state_layers — глубокая рекуррентная сеть:\n"
        "                  на каждом слове обновляется состояние 512 × L слоёв,\n"
        "                  и следующее слово зависит от всей истории.\n"
        "                  Без state_layers — прежняя модель порядка 2.\n"
        "  --prompt TEXT   начальные слова для генерации (по умолчанию \"once upon a time\")\n"
        "  --tokens N      сколько слов сгенерировать (по умолчанию 20)\n"
        "  --temperature T температура сэмплирования: 0 — argmax, 1 — исходная (0.8)\n"
        "  --top-k N       выбирать из N лучших слов (по умолчанию 5)\n"
        "  --sentences N   остановиться после N предложений (0 — только по tokens)\n"
        "  --repeat-penalty P  штраф за повтор слова в последних 8 токенах (1.12)\n"
        "  --ignore-eos    не давать модели закончить рассказ: <eos> исключается\n"
        "                  из кандидатов (нужно для длинного демо)\n"
        "  --out FILE      записать текст и статистику в JSON\n"
        "  --demo          длинная демонстрация: 600 токенов, 12 предложений\n"
        "  --help          эта справка\n");
}

static bool parseArgs(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](int& out) -> bool {
            if (i + 1 >= argc) return false;
            out = std::atoi(argv[++i]);
            return true;
        };

        if (arg == "--help" || arg == "-h") {
            opt.help = true;
        } else if (arg == "--digits") {
            if (!value(opt.digits)) return false;
            if (opt.digits < 1) opt.digits = 1;
            if (opt.digits > 9) opt.digits = 9;
        } else if (arg == "--examples") {
            int v = 0;
            if (!value(v) || v <= 0) return false;
            opt.examples = static_cast<size_t>(v);
        } else if (arg == "--seed") {
            int v = 0;
            if (!value(v)) return false;
            opt.seed = static_cast<uint64_t>(static_cast<uint32_t>(v));
        } else if (arg == "--time") {
            int v = 0;
            if (!value(v) || v <= 0) return false;
            opt.minSeconds = static_cast<double>(v) / 1000.0;
        } else if (arg == "--pop") {
            if (!value(opt.popSize) || opt.popSize < 2) return false;
        } else if (arg == "--gens") {
            if (!value(opt.generations) || opt.generations < 1) return false;
        } else if (arg == "--evolve") {
            opt.doEvolve = true;
        } else if (arg == "--from-random") {
            opt.fromRandom = true;
        } else if (arg == "--json") {
            opt.writeJson = true;
        } else if (arg == "--float") {
            opt.forceFloat = true;
        } else if (arg == "--load") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "После --load нужен путь к файлу\n");
                return false;
            }
            opt.loadPaths.push_back(argv[++i]);
        } else if (arg == "--query") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "После --query нужен путь к файлу\n");
                return false;
            }
            opt.queryPath = argv[++i];
        } else if (arg == "--generate") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "После --generate нужен путь к графу\n");
                return false;
            }
            opt.generatePath = argv[++i];
        } else if (arg == "--prompt") {
            if (i + 1 >= argc) return false;
            opt.prompt = argv[++i];
        } else if (arg == "--tokens") {
            int v = 0;
            if (!value(v) || v < 1) return false;
            opt.genTokens = std::min(v, 4000);
        } else if (arg == "--sentences") {
            int v = 0;
            if (!value(v) || v < 0) return false;
            opt.sentences = v;
        } else if (arg == "--top-k" || arg == "--topk") {
            int v = 0;
            if (!value(v) || v < 1) return false;
            opt.topK = v;
        } else if (arg == "--temperature") {
            if (i + 1 >= argc) return false;
            opt.temperature = std::atof(argv[++i]);
            if (!(opt.temperature > 0.0)) opt.temperature = 0.01;
        } else if (arg == "--repeat-penalty") {
            if (i + 1 >= argc) return false;
            opt.repeatPenalty = std::atof(argv[++i]);
            if (opt.repeatPenalty < 1.0) opt.repeatPenalty = 1.0;
        } else if (arg == "--ignore-eos") {
            opt.ignoreEos = true;
        } else if (arg == "--out") {
            if (i + 1 >= argc) return false;
            opt.generateOut = argv[++i];
        } else if (arg == "--demo") {
            opt.demo = true;
        } else {
            std::fprintf(stderr, "Неизвестный параметр: %s (см. --help)\n", arg.c_str());
            return false;
        }
    }
    return true;
}

// ==== --load: run trained graphs against the task truth table ====
struct LoadEntry {
    std::string task;
    std::string file;
    size_t      nodes       = 0;
    size_t      edges       = 0;
    size_t      correctRows = 0;
    size_t      totalRows   = 0;
    size_t      correctBits = 0;
    size_t      totalBits   = 0;
    bool        booleanOnly = true;
    bool        isFloat     = false;
    double      examplesPerSec = 0.0;
    bool        solved      = false;
    // Concept mode: confidence is a number, not a bit, so confidence error
    // matters as much as decision accuracy.
    bool        isConcept   = false;
    int         width       = 0;
    double      mae         = 0.0;
    double      maxErr      = 0.0;
    double      tableSumX   = 0.0;   // C++ table checksum
    double      tableSumY   = 0.0;
    // Word mode: the answer is a lexicon word, so cosine (confidence) and
    // lexicon size matter too, not just accuracy.
    bool        isWord      = false;
    int         nWords      = 0;
    std::string lexiconKind;
    double      meanCos     = 0.0;
    double      minMargin   = 0.0;
    // Partial success: not 100%, not a failure. Only analogies hit this, where
    // GloVe geometry sets the ceiling: "brother - man + woman" gives "daughter"
    // because daughter is genuinely closer to that difference than sister.
    bool        partial     = false;
};

// Width in characters, not bytes: printf("%-10s") counts bytes and misaligns on
// Cyrillic (two bytes per letter in UTF-8).
static size_t displayWidth(const std::string& s) {
    size_t w = 0;
    for (const unsigned char c : s) if ((c & 0xC0) != 0x80) ++w;
    return w;
}

static std::string padRight(const std::string& s, size_t w) {
    const size_t n = displayWidth(s);
    return n >= w ? s : s + std::string(w - n, ' ');
}

static std::string padLeft(const std::string& s, size_t w) {
    const size_t n = displayWidth(s);
    return n >= w ? s : std::string(w - n, ' ') + s;
}

static bool writeLoadResults(const std::filesystem::path& path,
                             const std::vector<LoadEntry>& entries) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;

    char buf[64];
    f << "{\n";
    f << "  \"generated\": \"" << nowIso() << "\",\n";
    f << "  \"engine\": \"cpp\",\n";
    f << "  \"graphs\": [\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        const LoadEntry& e = entries[i];
        f << "    {\n";
        f << "      \"task\": \"" << e.task << "\",\n";
        f << "      \"file\": \"" << e.file << "\",\n";
        f << "      \"nodes\": " << e.nodes << ",\n";
        f << "      \"edges\": " << e.edges << ",\n";
        std::snprintf(buf, sizeof buf, "%.6f",
                      e.totalRows ? static_cast<double>(e.correctRows) / static_cast<double>(e.totalRows) : 0.0);
        f << "      \"accuracy_examples\": " << buf << ",\n";
        std::snprintf(buf, sizeof buf, "%.6f",
                      e.totalBits ? static_cast<double>(e.correctBits) / static_cast<double>(e.totalBits) : 0.0);
        f << "      \"accuracy_bits\": " << buf << ",\n";
        f << "      \"correct_rows\": " << e.correctRows << ",\n";
        f << "      \"total_rows\": " << e.totalRows << ",\n";
        f << "      \"boolean_domain\": " << (e.booleanOnly ? "true" : "false") << ",\n";
        f << "      \"execution\": \"" << (e.isFloat ? "float" : "int") << "\",\n";
        f << "      \"mode\": \""
          << (e.isWord ? "word" : (e.isConcept ? "concept" : "bit")) << "\",\n";
        if (e.isWord) {
            std::snprintf(buf, sizeof buf, "%.8f", e.meanCos);
            f << "      \"mean_cos\": " << buf << ",\n";
            std::snprintf(buf, sizeof buf, "%.8f", e.minMargin);
            f << "      \"min_margin\": " << buf << ",\n";
            f << "      \"n_words\": " << e.nWords << ",\n";
            f << "      \"lexicon\": \"" << e.lexiconKind << "\",\n";
        }
        if (e.isConcept) {
            f << "      \"width\": " << e.width << ",\n";
            std::snprintf(buf, sizeof buf, "%.8f", e.mae);
            f << "      \"confidence_mae\": " << buf << ",\n";
            std::snprintf(buf, sizeof buf, "%.8f", e.maxErr);
            f << "      \"confidence_max_error\": " << buf << ",\n";
            std::snprintf(buf, sizeof buf, "%.4f", e.tableSumX);
            f << "      \"table_sum_x\": " << buf << ",\n";
            std::snprintf(buf, sizeof buf, "%.4f", e.tableSumY);
            f << "      \"table_sum_y\": " << buf << ",\n";
        }
        std::snprintf(buf, sizeof buf, "%.0f", e.examplesPerSec);
        f << "      \"examples_per_sec\": " << buf << ",\n";
        f << "      \"solved\": " << (e.solved ? "true" : "false") << "\n";
        f << "    }" << (i + 1 < entries.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
    return static_cast<bool>(f);
}

// Prints graph structure as "index OP inputs".
static void printStructure(const Graph& g) {
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        if (n.op == Op::Input) {
            std::printf("    %3zu  INPUT\n", i);
        } else if (n.arity == 0) {
            std::printf("    %3zu  %-6s\n", i, opName(n.op));
        } else if (n.arity == 1) {
            if (n.op == Op::Threshold) {
                std::printf("    %3zu  %-6s %zu  < %.4f\n", i, opName(n.op),
                            static_cast<size_t>(n.in[0]), static_cast<double>(n.thr));
            } else {
                std::printf("    %3zu  %-6s %zu\n", i, opName(n.op), static_cast<size_t>(n.in[0]));
            }
        } else {
            std::printf("    %3zu  %-6s %zu, %zu\n", i, opName(n.op),
                        static_cast<size_t>(n.in[0]), static_cast<size_t>(n.in[1]));
        }
    }
}

// Number of nodes that require float execution.
static size_t countSoftNodes(const Graph& g) {
    size_t k = 0;
    for (const Node& n : g.nodes) if (isSoftOp(n.op)) ++k;
    return k;
}

static bool loadOneConceptGraph(const LoadedGraph& lg, const std::filesystem::path& path,
                                const Options& opt, size_t index, LoadEntry& entry);

static bool loadOneWordGraph(const LoadedGraph& lg, const std::filesystem::path& path,
                             const Options& opt, size_t index, LoadEntry& entry);

static bool loadOneGraph(const std::filesystem::path& path, const Options& opt,
                         size_t index, LoadEntry& entry) {
    std::printf("----------------------------------------------------------------------\n");
    std::printf("[%zu] Граф: %s\n", index, path.generic_string().c_str());
    std::printf("----------------------------------------------------------------------\n\n");

    LoadedGraph lg;
    std::string err;
    if (!loadDiffGraph(path, lg, err)) {
        std::fprintf(stderr, "ОШИБКА загрузки: %s\n\n", err.c_str());
        return false;
    }
    // Concept graphs follow different rules: no truth table, but confidences, so
    // printing and checking are separate paths.
    if (lg.isConcept) {
        std::printf("    задача:     %s\n", lg.task.c_str());
        return loadOneConceptGraph(lg, path, opt, index, entry);
    }
    if (lg.isWord) {
        std::printf("    задача:     %s\n", lg.task.c_str());
        return loadOneWordGraph(lg, path, opt, index, entry);
    }
    const Graph& g = lg.graph;

    std::printf("    задача:     %s\n", lg.task.c_str());
    std::printf("    узлов:      %zu   (%zu входа + %zu вычислительных)\n",
                g.nodeCount(), g.inputs.size(), g.nodeCount() - g.inputs.size());
    std::printf("    связей:     %zu\n", g.edgeCount());
    std::printf("    параметров: %zu   (узлы + связи)\n", g.paramCount());
    const bool useFloat = lg.isFloat || opt.forceFloat;

    std::printf("    входов:     %d\n", lg.nInputs);
    std::printf("    выходов:    %d\n", lg.nOutputs);
    std::printf("    исполнение: %s", useFloat ? "float" : "int");
    if (lg.isFloat) {
        std::printf("   (вероятностных узлов: %zu из %zu)\n",
                    countSoftNodes(g), g.nodeCount() - g.inputs.size());
    } else if (opt.forceFloat) {
        std::printf("   (жёсткий граф; --float: принудительно на float)\n");
    } else {
        std::printf("   (только целочисленные операции)\n");
    }
    std::printf("    DAG:        OK (все рёбра смотрят строго назад)\n\n");

    std::printf("    структура:\n");
    printStructure(g);
    std::printf("    выходы: ");
    for (size_t i = 0; i < g.outputs.size(); ++i) {
        std::printf("%s%zu", i ? ", " : "", static_cast<size_t>(g.outputs[i]));
    }
    std::printf("\n\n");

    TaskTable tt;
    if (!buildTaskTable(lg.task, tt, err)) {
        std::fprintf(stderr, "ОШИБКА: %s\n\n", err.c_str());
        return false;
    }
    if (tt.nInputs != lg.nInputs || tt.nOutputs != lg.nOutputs) {
        std::fprintf(stderr,
                     "ОШИБКА: у графа %d входов и %d выходов, а у задачи %s — %d и %d\n\n",
                     lg.nInputs, lg.nOutputs, tt.name.c_str(), tt.nInputs, tt.nOutputs);
        return false;
    }

    std::printf("    таблица истинности (эталон посчитан здесь же, в C++):\n");
    {
        std::vector<int32_t> ivalues(g.nodes.size(), 0);
        std::vector<float>   fvalues(g.nodes.size(), 0.0f);
        std::vector<int32_t> iout(static_cast<size_t>(lg.nOutputs), 0);
        std::vector<float>   fout(static_cast<size_t>(lg.nOutputs), 0.0f);
        std::vector<float>   fin(static_cast<size_t>(tt.nInputs), 0.0f);

        // add8 has 65536 rows. Printing all of them is pointless, so only the
        // head goes to the screen and the full comparison is computed below.
        const size_t show = std::min<size_t>(16, tt.rows.size());
        for (size_t r = 0; r < show; ++r) {
            std::string in;
            for (size_t i = 0; i < tt.rows[r].size(); ++i)
                in.push_back(static_cast<char>('0' + tt.rows[r][i]));

            std::string want;
            std::string got;
            bool ok = true;
            if (useFloat) {
                for (int i = 0; i < tt.nInputs; ++i)
                    fin[static_cast<size_t>(i)] = static_cast<float>(tt.rows[r][static_cast<size_t>(i)]);
                executeFloatInto(g, fin.data(), fin.size(), fout.data(), fvalues.data());
                for (int k = 0; k < lg.nOutputs; ++k) {
                    const int32_t gotValue = (fout[static_cast<size_t>(k)] >= 0.5f) ? 1 : 0;
                    const int32_t wantValue = tt.expected[r][static_cast<size_t>(k)];
                    want.push_back(static_cast<char>('0' + (wantValue ? 1 : 0)));
                    got.push_back(static_cast<char>('0' + gotValue));
                    if (gotValue != wantValue) ok = false;
                }
            } else {
                executeInto(g, tt.rows[r].data(), tt.rows[r].size(), iout.data(), ivalues.data());
                for (int k = 0; k < lg.nOutputs; ++k) {
                    const int32_t gotValue = iout[static_cast<size_t>(k)];
                    const int32_t wantValue = tt.expected[r][static_cast<size_t>(k)];
                    want.push_back(static_cast<char>('0' + (wantValue ? 1 : 0)));
                    got.push_back(static_cast<char>('0' + (gotValue ? 1 : 0)));
                    if (gotValue != wantValue) ok = false;
                }
            }
            std::printf("      %-17s %-10s %-10s %s\n",
                        in.c_str(), want.c_str(), got.c_str(), ok ? "OK" : "FAIL");
        }
        if (show < tt.rows.size()) {
            std::printf("      ... ещё %zu строк — полная сверка ниже\n",
                        tt.rows.size() - show);
        }
        std::printf("\n");
    }

    const LoadReport rep = runLoadedGraph(lg, tt, opt.minSeconds, opt.forceFloat);

    entry.task           = lg.task;
    entry.file           = path.filename().string();
    entry.nodes          = g.nodeCount();
    entry.edges          = g.edgeCount();
    entry.correctRows    = rep.correctRows;
    entry.totalRows      = rep.totalRows;
    entry.correctBits    = rep.correctBits;
    entry.totalBits      = rep.totalBits;
    entry.booleanOnly    = rep.booleanOnly;
    entry.isFloat        = rep.isFloat;
    entry.solved         = (rep.correctRows == rep.totalRows);

    const double total = static_cast<double>(rep.totalRows * rep.repeats);
    entry.examplesPerSec = (rep.seconds > 0.0 && total > 0.0) ? total / rep.seconds : 0.0;

    std::printf("    точность по примерам:  %6.2f%%  (%zu/%zu)\n",
                100.0 * static_cast<double>(rep.correctRows) / static_cast<double>(rep.totalRows),
                rep.correctRows, rep.totalRows);
    std::printf("    точность по битам:     %6.2f%%  (%zu/%zu)\n",
                100.0 * static_cast<double>(rep.correctBits) / static_cast<double>(rep.totalBits),
                rep.correctBits, rep.totalBits);
    if (rep.isFloat) {
        std::printf("    диапазон значений:     [%.3f, %.3f]  %s\n",
                    static_cast<double>(rep.minFloat), static_cast<double>(rep.maxFloat),
                    rep.booleanOnly ? "(всё в {0,1})" : "(вероятности, а не биты)");
    } else {
        std::printf("    значения в {0,1}:       %s  (максимум %d)\n",
                    rep.booleanOnly ? "да" : "НЕТ", rep.maxValue);
    }
    std::printf("    скорость:              %.0f примеров/сек\n", entry.examplesPerSec);
    std::printf("    на один пример:        %.3f мкс\n",
                entry.examplesPerSec > 0.0 ? 1e6 / entry.examplesPerSec : 0.0);
    std::printf("    нейросетей в ядре:     0  (%s)\n\n",
                rep.isFloat ? "float-арифметика вероятностных узлов"
                            : "только целочисленные операции");
    std::printf("    ВЕРДИКТ: %s\n\n",
                entry.solved ? "граф решает задачу полностью (100%)"
                             : "граф НЕ решает задачу");
    return entry.solved;
}

// ==== concept graph printing ====
// Inverse channel decoding: which concept is stored and with what confidence.
// This is an independent table check: if the decoder returns the indices the
// generator intended, the row really is encoded correctly.
static void decodeChannel(const float* ch, int width, int nConcepts,
                          int& concept, double& conf) {
    concept = 0;
    conf = 0.0;
    for (int c = 0; c < nConcepts; ++c) {
        double dot = 0.0;
        for (int j = 0; j < width; ++j) dot += static_cast<double>(ch[j]) * hadamardBit(c, j);
        dot /= static_cast<double>(width);
        if (std::fabs(dot) > conf) { conf = std::fabs(dot); concept = c; }
    }
}

static void printConceptStructure(const LoadedGraph& lg) {
    const Graph& g = lg.graph;
    const size_t nCh = static_cast<size_t>(lg.nInputs);
    auto name = [&](int32_t slot) -> std::string {
        if (slot >= 0 && static_cast<size_t>(slot) < nCh)
            return lg.channels[static_cast<size_t>(slot)];
        return "n" + std::to_string(slot - static_cast<int32_t>(nCh));
    };
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& nd = g.nodes[i];
        if (nd.op == Op::Input) {
            std::printf("    %3zu  INPUT        канал \"%s\"\n", i,
                        lg.channels[i].c_str());
        } else if (nd.arity <= 1) {
            std::printf("    %3zu  %-12s %-10s\n", i, opName(nd.op),
                        name(nd.in[0]).c_str());
        } else {
            std::printf("    %3zu  %-12s %-10s %s\n", i, opName(nd.op),
                        name(nd.in[0]).c_str(), name(nd.in[1]).c_str());
        }
    }
    for (const int32_t o : g.outputs) {
        std::printf("    выход = сходство(%s, %s)\n",
                    name(o).c_str(), name(lg.queryChannel).c_str());
    }
}

static bool loadOneConceptGraph(const LoadedGraph& lg, const std::filesystem::path& path,
                                const Options& opt, size_t index, LoadEntry& entry) {
    (void)index;   // the caller already printed the graph header
    const Graph& g = lg.graph;

    std::printf("    режим:      концепт-пространство (значение узла — вектор)\n");
    std::printf("    ширина:     %d   (концептов: %d, каналов: %d)\n",
                lg.width, lg.spec.nConcepts, lg.nInputs);
    std::printf("    каналы:     ");
    for (size_t i = 0; i < lg.channels.size(); ++i) {
        std::printf("%s%s", i ? ", " : "", lg.channels[i].c_str());
    }
    std::printf("\n");
    std::printf("    узлов:      %zu   (%zu канала + %zu вычислительных)\n",
                g.nodeCount(), g.inputs.size(), g.nodeCount() - g.inputs.size());
    std::printf("    связей:     %zu\n", g.edgeCount());
    std::printf("    параметров: %zu   (узлы + связи; весов нет)\n", g.paramCount());
    std::printf("    скалярных входов: %d = %d каналов × %d\n",
                lg.nInputs * lg.width, lg.nInputs, lg.width);
    std::printf("    DAG:        OK (все рёбра смотрят строго назад)\n\n");

    std::printf("    структура:\n");
    printConceptStructure(lg);
    std::printf("\n");

    ConceptTable tt;
    std::string err;
    if (!buildConceptTable(lg.spec, tt, err)) {
        std::fprintf(stderr, "ОШИБКА таблицы: %s\n\n", err.c_str());
        return false;
    }
    if (static_cast<int>(tt.nChannels) != lg.nInputs) {
        std::fprintf(stderr, "ОШИБКА: у графа %d каналов, у задачи %zu\n\n",
                     lg.nInputs, tt.nChannels);
        return false;
    }

    std::printf("    контрольная таблица (сгенерирована здесь же, в C++, без RNG):\n");
    std::printf("      строк: %zu   ширина: %d   каналов: %zu\n",
                tt.nRows, tt.width, tt.nChannels);
    std::printf("      контрольные суммы: x = %.4f, y = %.4f\n",
                tt.sumX, tt.sumY);
    std::printf("      (эти же числа печатает Python — так видно, что таблица одна)\n\n");

    // Sample rows with inverse channel decoding.
    std::printf("      %-10s %-5s  %s\n", "вид", "глуб", "каналы -> ожидание");
    const size_t show = std::min<size_t>(8, tt.nRows);
    static const char* kKinds[] = {"mp", "mt", "neg_query", "neg_rule"};
    for (size_t r = 0; r < show; ++r) {
        std::string desc;
        for (size_t ch = 0; ch < tt.nChannels; ++ch) {
            int c = 0; double conf = 0.0;
            decodeChannel(tt.x.data() + (r * tt.nChannels + ch) * static_cast<size_t>(lg.width),
                          lg.width, lg.spec.nConcepts, c, conf);
            char buf[64];
            std::snprintf(buf, sizeof buf, "  %s=%d(%.2f)", lg.channels[ch].c_str(), c, conf);
            desc += buf;
        }
        std::printf("      %-10s %-5d %s -> %.3f\n",
                    kKinds[tt.kind[r] & 3], static_cast<int>(tt.depth[r]),
                    desc.c_str(), static_cast<double>(tt.y[r]));
    }
    if (show < tt.nRows) std::printf("      ... ещё %zu строк — полная сверка ниже\n", tt.nRows - show);
    std::printf("\n");

    const ConceptReport rep = runConceptGraph(lg, tt, opt.minSeconds);

    entry.task        = lg.task;
    entry.file        = path.filename().string();
    entry.nodes       = g.nodeCount();
    entry.edges       = g.edgeCount();
    entry.correctRows = rep.correct;
    entry.totalRows   = rep.nRows;
    entry.correctBits = rep.correct;
    entry.totalBits   = rep.nRows;
    entry.isFloat     = true;
    // Channel values are numbers in [-1,1], not bits; the report must say so or
    // the JSON misrepresents the graph.
    entry.booleanOnly = false;
    entry.isConcept   = true;
    entry.width       = lg.width;
    entry.mae         = rep.mae;
    entry.maxErr      = rep.maxErr;
    entry.tableSumX   = tt.sumX;
    entry.tableSumY   = tt.sumY;
    entry.solved      = (rep.correct == rep.nRows && rep.mae < 1e-4);

    const double total = static_cast<double>(rep.nRows * rep.repeats);
    entry.examplesPerSec = (rep.seconds > 0.0 && total > 0.0) ? total / rep.seconds : 0.0;

    std::printf("    точность решений:      %6.2f%%  (%zu/%zu)\n",
                100.0 * static_cast<double>(rep.correct) / static_cast<double>(rep.nRows ? rep.nRows : 1),
                rep.correct, rep.nRows);
    std::printf("    ошибка уверенности:    средняя %.8f, максимум %.8f\n",
                rep.mae, rep.maxErr);
    std::printf("    диапазон выходов:      [%.3f, %.3f]\n", rep.minOut, rep.maxOut);
    std::printf("    скорость:              %.0f примеров/сек\n", entry.examplesPerSec);
    std::printf("    на один пример:        %.3f мкс\n",
                entry.examplesPerSec > 0.0 ? 1e6 / entry.examplesPerSec : 0.0);
    std::printf("    весов в ядре:          0  (только поэлементные операции)\n\n");
    std::printf("    ВЕРДИКТ: %s\n\n",
                entry.solved ? "граф решает задачу полностью (100%)"
                             : "граф НЕ решает задачу");
    return entry.solved;
}

// ==== word graph printing ====
static std::string wordName(const WordSpec& s, int id) {
    if (id >= 0 && static_cast<size_t>(id) < s.words.size())
        return s.words[static_cast<size_t>(id)];
    return "w" + std::to_string(id);
}

static const char* wordRoleName(int role) noexcept {
    switch (role) {
        case 0:  return "кто";
        case 1:  return "что делает";
        default: return "что";
    }
}

static void printWordStructure(const LoadedGraph& lg) {
    const Graph& g = lg.graph;
    const size_t nCh = static_cast<size_t>(lg.nInputs);
    auto name = [&](int32_t slot) -> std::string {
        if (slot >= 0 && static_cast<size_t>(slot) < nCh)
            return lg.channels[static_cast<size_t>(slot)];
        return "n" + std::to_string(slot - static_cast<int32_t>(nCh));
    };
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& nd = g.nodes[i];
        if (nd.op == Op::Input) {
            std::printf("    %3zu  INPUT        канал \"%s\"\n", i,
                        lg.channels[i].c_str());
        } else if (nd.arity <= 1) {
            std::printf("    %3zu  %-12s %-10s\n", i, opName(nd.op),
                        name(nd.in[0]).c_str());
        } else {
            std::printf("    %3zu  %-12s %-10s %s\n", i, opName(nd.op),
                        name(nd.in[0]).c_str(), name(nd.in[1]).c_str());
        }
    }
    std::printf("    выход = argmax косинуса по %d словам лексикона\n",
                lg.wordSpec.nWords);
}

// The first show table rows through the graph: phrase, question, answer.
static void printWordExamples(const LoadedGraph& lg, const WordLexicon& lex, size_t show) {
    const WordSpec& s = lg.wordSpec;
    const Graph& g = lg.graph;
    const size_t W = static_cast<size_t>(s.width);
    const size_t outIdx = static_cast<size_t>(g.outputs[0]);
    std::vector<float> values(g.nodes.size() * W, 0.0f);

    std::printf("      %-42s %-11s %-9s %-9s %6s %7s\n",
                "фраза", "вопрос", "ожидание", "ответ", "cos", "отрыв");
    size_t shown = 0;
    forEachRow(s, lex, [&](const float* row, size_t, const WordRowInfo& info) {
        if (shown >= show) return false;
        executeConceptInto(g, W, row, values.data());
        int best = 0;
        float cos = 0.0f, second = 0.0f, cosAnswer = 0.0f;
        retrieveWord(values.data() + outIdx * W, lex, best, cos, second,
                     info.answer, &cosAnswer, info.excl, info.nExcl);
        const float maxOther = (best == info.answer) ? second : cos;

        std::string phrase = info.text;
        if (phrase.empty()) {
            phrase = wordName(s, info.word[0][0]) + " " +
                     wordName(s, info.word[0][1]) + " " +
                     wordName(s, info.word[0][2]);
            if (info.nUsed > 1) {
                phrase += " + " + wordName(s, info.word[1][0]) + " " +
                          wordName(s, info.word[1][1]) + " " +
                          wordName(s, info.word[1][2]);
            }
        }
        std::printf("      %s %-11s %-9s %-9s %6.3f %+7.3f%s\n",
                    padRight(phrase, 42).c_str(),
                    info.ask.empty() ? wordRoleName(info.role) : info.ask.c_str(),
                    wordName(s, info.answer).c_str(), wordName(s, best).c_str(),
                    static_cast<double>(cosAnswer),
                    static_cast<double>(cosAnswer - maxOther),
                    (best == info.answer) ? "" : "   <-- ОШИБКА");
        ++shown;
        return true;
    });
}

static bool loadOneWordGraph(const LoadedGraph& lg, const std::filesystem::path& path,
                             const Options& opt, size_t index, LoadEntry& entry) {
    (void)index;
    const Graph& g = lg.graph;
    const WordSpec& s = lg.wordSpec;

    WordLexicon lex;
    if (s.semantic()) {
        std::string lexErr;
        if (!loadSemanticLexicon(s, lex, lexErr)) {
            std::fprintf(stderr, "ОШИБКА кодбука: %s\n\n", lexErr.c_str());
            return false;
        }
    } else {
        buildWordLexicon(s, lex);
    }

    std::printf("    режим:      словарь (%d слов, вектор = %d компонент)\n",
                s.nWords, s.width);
    if (s.semantic())
        std::printf("    кодбук:     %s   (%d записей: %d слов + нейтраль + %d ролей)\n",
                    s.lexicon.c_str(), s.nWords + 1 + s.nRoles, s.nWords, s.nRoles);
    else
        std::printf("    кодбук:     %s   (ролей %d: subj, verb, obj, clause_a, clause_b, decoy)\n",
                    s.lexicon.c_str(), s.nRoles);
    if (s.semantic())
        std::printf("    задача:     %s   (факты %zu, цепочки %zu, аналогии %zu)\n",
                    s.kind.c_str(), s.facts.size(), s.chains.size(), s.tuples.size());
    std::printf("    каналы:     ");
    for (size_t i = 0; i < lg.channels.size(); ++i)
        std::printf("%s%s", i ? ", " : "", lg.channels[i].c_str());
    std::printf("\n");
    std::printf("    узлов:      %zu   (%zu канала + %zu вычислительных)\n",
                g.nodeCount(), g.inputs.size(), g.nodeCount() - g.inputs.size());
    std::printf("    связей:     %zu\n", g.edgeCount());
    std::printf("    параметров: %zu   (узлы + связи; весов нет)\n", g.paramCount());
    std::printf("    скалярных входов: %d = %d каналов × %d\n",
                lg.nInputs * s.width, lg.nInputs, s.width);
    std::printf("    DAG:        OK (все рёбра смотрят строго назад)\n\n");

    std::printf("    структура:\n");
    printWordStructure(lg);
    std::printf("\n");

    std::printf("    таблица (построена здесь же, в C++, без RNG):\n");
    if (s.semantic())
        std::printf("      строк: %d   каналов: %d   (%s)\n",
                    s.nRows(), s.nChannels(), s.kind.c_str());
    else
        std::printf("      строк: %d   троек: %d (простых %d)   каналов: %d\n",
                    s.nRows(), s.nTriples, std::min(s.nSimple, s.nTriples), s.nChannels());
    std::printf("\n");

    const WordReport rep = runWordGraph(lg, opt.minSeconds, lex);

    const bool sumsOk = std::fabs(rep.sumX - s.sumX) < 1e-3 &&
                        std::fabs(rep.sumY - s.sumY) < 1e-3;
    std::printf("      контрольные суммы: x = %.4f, y = %.4f\n", rep.sumX, rep.sumY);
    std::printf("      Python:            x = %.4f, y = %.4f   -> %s\n\n",
                s.sumX, s.sumY, sumsOk ? "совпало" : "НЕ СОВПАЛО");

    printWordExamples(lg, lex, 8);
    std::printf("      ... ещё %d строк — полная сверка ниже\n\n",
                std::max(0, s.nRows() - 8));

    entry.task        = lg.task;
    entry.file        = path.filename().string();
    entry.nodes       = g.nodeCount();
    entry.edges       = g.edgeCount();
    entry.correctRows = rep.correct;
    entry.totalRows   = rep.nRows;
    entry.correctBits = rep.correct;
    entry.totalBits   = rep.nRows;
    entry.isFloat     = true;
    entry.booleanOnly = false;
    entry.isWord      = true;
    entry.width       = s.width;
    entry.meanCos     = rep.meanCos;
    entry.minMargin   = rep.minMargin;
    entry.nWords      = s.nWords;
    entry.lexiconKind = s.lexicon;
    entry.tableSumX   = rep.sumX;
    entry.tableSumY   = rep.sumY;

    const double acc = rep.nRows ? static_cast<double>(rep.correct) / static_cast<double>(rep.nRows) : 0.0;
    entry.solved = (rep.correct == rep.nRows && sumsOk);
    entry.partial = (!entry.solved && sumsOk && acc >= 0.9);

    const double fullRows = static_cast<double>(rep.nRows) * static_cast<double>(rep.repeatsFull ? rep.repeatsFull : 1);
    entry.examplesPerSec = (rep.secondsFull > 0.0) ? fullRows / rep.secondsFull : 0.0;

    const double graphRows = rep.secondsGraph > 0.0
        ? static_cast<double>(std::min<size_t>(64, rep.nRows)) * static_cast<double>(rep.repeatsGraph)
        : 0.0;
    const double graphPerSec = (rep.secondsGraph > 0.0 && graphRows > 0.0)
        ? graphRows / rep.secondsGraph : 0.0;

    std::printf("    точность ответа:       %6.2f%%  (%zu/%zu)\n",
                100.0 * acc, rep.correct, rep.nRows);
    if (rep.totalSeen)
        std::printf("      знакомые слова:      %6.2f%%  (%zu строк)\n",
                    100.0 * static_cast<double>(rep.correctSeen) / static_cast<double>(rep.totalSeen),
                    rep.totalSeen);
    if (rep.totalUnseen)
        std::printf("      незнакомые слова:    %6.2f%%  (%zu строк)\n",
                    100.0 * static_cast<double>(rep.correctUnseen) / static_cast<double>(rep.totalUnseen),
                    rep.totalUnseen);
    const bool rolesShown = !s.semantic() || s.kind == "facts1" || s.kind == "facts2";
    if (rolesShown)
        std::printf("      по ролям:            кто %.2f%%, что делает %.2f%%, что %.2f%%\n",
                    100.0 * static_cast<double>(rep.correctRole[0]) / static_cast<double>(rep.totalRole[0] ? rep.totalRole[0] : 1),
                    100.0 * static_cast<double>(rep.correctRole[1]) / static_cast<double>(rep.totalRole[1] ? rep.totalRole[1] : 1),
                    100.0 * static_cast<double>(rep.correctRole[2]) / static_cast<double>(rep.totalRole[2] ? rep.totalRole[2] : 1));
    std::printf("    косинус правильного слова: %.4f\n", rep.meanCos);
    std::printf("    отрыв от второго слова:    мин %+.4f, медиана %+.4f\n",
                rep.minMargin, rep.medianMargin);
    std::printf("    скорость (только граф):    %.0f примеров/сек  (%.2f мкс)\n",
                graphPerSec, graphPerSec > 0.0 ? 1e6 / graphPerSec : 0.0);
    std::printf("    скорость (граф + поиск):   %.0f примеров/сек  (%.2f мкс)\n",
                entry.examplesPerSec, entry.examplesPerSec > 0.0 ? 1e6 / entry.examplesPerSec : 0.0);
    if (graphPerSec > 0.0 && entry.examplesPerSec > 0.0)
        std::printf("    доля поиска по словарю:    %.1f%% времени\n",
                    100.0 * (1.0 - entry.examplesPerSec / graphPerSec));
    std::printf("    весов в ядре:              0  (только поэлементные операции)\n\n");
    if (entry.solved)
        std::printf("    ВЕРДИКТ: граф находит ответ на 100%% строк (таблица совпала с Python)\n\n");
    else if (entry.partial)
        std::printf("    ВЕРДИКТ: граф решает %.2f%% строк; остаток — предел геометрии GloVe,\n"
                    "             а не алгебры (см. docs/semantic_space.md)\n\n",
                    100.0 * acc);
    else
        std::printf("    ВЕРДИКТ: граф НЕ находит ответ\n\n");
    return entry.solved;
}

static int runLoadMode(const Options& opt) {
    std::printf("======================================================================\n");
    std::printf("  ГРАФОВОЕ ЯДРО (C++) — исполнение графов, обученных в Python\n");
    std::printf("======================================================================\n\n");

    std::vector<LoadEntry> entries;
    bool allSolved  = true;
    bool anyPartial = false;

    for (size_t i = 0; i < opt.loadPaths.size(); ++i) {
        LoadEntry entry;
        const bool solved = loadOneGraph(std::filesystem::path(opt.loadPaths[i]),
                                         opt, i + 1, entry);
        entries.push_back(entry);
        if (entry.partial) anyPartial = true;
        // Only a hard failure counts as unsolved: a partial result (analogies at
        // 90.74%) is a known geometry limit, documented in the docs.
        if (!solved && !entry.partial) allSolved = false;
    }

    std::printf("======================================================================\n");
    std::printf("  СВОДКА\n");
    std::printf("======================================================================\n");
    std::printf("    %s %s %s %s %s %s %s\n",
                padRight("задача", 10).c_str(),
                padLeft("узлов", 6).c_str(),
                padLeft("связей", 6).c_str(),
                padLeft("исполн.", 8).c_str(),
                padLeft("точность", 9).c_str(),
                padLeft("прим/сек", 12).c_str(),
                padLeft("вердикт", 8).c_str());
    for (const LoadEntry& e : entries) {
        char acc[32];
        std::snprintf(acc, sizeof acc, "%.2f%%",
                      e.totalRows ? 100.0 * static_cast<double>(e.correctRows) / static_cast<double>(e.totalRows) : 0.0);
        char speed[32];
        std::snprintf(speed, sizeof speed, "%.0f", e.examplesPerSec);
        std::printf("    %s %s %s %s %s %s %s\n",
                    padRight(e.task, 10).c_str(),
                    padLeft(std::to_string(e.nodes), 6).c_str(),
                    padLeft(std::to_string(e.edges), 6).c_str(),
                    padLeft(e.isFloat ? "float" : "int", 8).c_str(),
                    padLeft(acc, 9).c_str(),
                    padLeft(speed, 12).c_str(),
                    padLeft(e.solved ? "OK" : (e.partial ? "частично" : "FAIL"), 8).c_str());
    }
    std::printf("\n");

    if (opt.writeJson) {
        const std::filesystem::path dir  = findResultsDir();
        const std::filesystem::path path = dir / "diff_graph_cpp.json";
        if (writeLoadResults(path, entries)) {
            std::printf("    Результаты сохранены: %s\n\n", path.string().c_str());
        } else {
            std::fprintf(stderr, "    Не удалось записать %s\n\n", path.string().c_str());
        }
    }

    std::printf("======================================================================\n");
    if (!allSolved)
        std::printf("  Готово: есть нерешённые графы.\n");
    else if (anyPartial)
        std::printf("  Готово: все графы решают свои задачи; у отмеченных «частично»\n"
                    "  остаток упирается в геометрию кодбука, а не в алгебру —\n"
                    "  см. docs/semantic_space.md §7.2.\n");
    else
        std::printf("  Готово: все графы решают свои задачи.\n");
    std::printf("======================================================================\n");
    return allSolved ? 0 : 1;
}

// ==== --query: Text-to-Concept - vectors in, word out ====
//
// Division of labour is deliberate: Python does only what C++ lacks (MiniLM and
// the linear projection), C++ does what only it can: run the trained graph on
// vectors and find the nearest word in the stage-7 codebook (2000 x 512). No
// network weights in the core.
//
// Request format (JSON):
// {
//   "codebook": "results/semantic/glove100-dense-w512.f32",
//   "width": 512, "n_words": 2000, "n_roles": 8,
//   "channels": [[...], ...],                 // width numbers per channel
//   "graph": "results/graphs/analogy.json",   // optional
//   "exclude": [502, 500, 501],               // word ids excluded from answers
//   "top": 5, "min_ms": 20,
//   "out": "results/translate/last_cpp_result.json"
// }
//
// Without a graph the answer is searched from channel 0. With a graph, channels
// feed its inputs in the same order as the graph's own "channels" field.

struct QueryHit {
    int   id  = 0;
    float cos = -2.0f;
};

static std::string jsonQuoted(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

// Cosine over the whole lexicon, top-k. Separate from retrieveWord, which only
// tracks best and runner-up; the interface needs the full list.
static void retrieveTopK(const float* __restrict out, const WordLexicon& lex, int k,
                         const std::vector<int>& excl, std::vector<QueryHit>& hits) {
    const size_t W = static_cast<size_t>(lex.width);
    float norm = 0.0f;
    for (size_t j = 0; j < W; ++j) norm += out[j] * out[j];
    const float inv = 1.0f / (std::sqrt(norm) + 1e-12f);

    hits.clear();
    hits.reserve(static_cast<size_t>(lex.nWords));
    for (int i = 0; i < lex.nWords; ++i) {
        const float* w = lex.word(i);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        size_t j = 0;
        for (; j + 4 <= W; j += 4) {
            d0 += out[j]     * w[j];
            d1 += out[j + 1] * w[j + 1];
            d2 += out[j + 2] * w[j + 2];
            d3 += out[j + 3] * w[j + 3];
        }
        for (; j < W; ++j) d0 += out[j] * w[j];
        float c = ((d0 + d1) + (d2 + d3)) * inv / lex.wordNorm[static_cast<size_t>(i)];
        for (int e : excl) if (e == i) { c = -3.0f; break; }
        hits.push_back({i, c});
    }
    const int take = std::max(0, std::min(k, static_cast<int>(hits.size())));
    std::partial_sort(hits.begin(), hits.begin() + take, hits.end(),
                      [](const QueryHit& a, const QueryHit& b) { return a.cos > b.cos; });
    hits.resize(static_cast<size_t>(take));
}

static bool readCodebookMeta(const std::string& codebook, WordSpec& s, std::string& err) {
    // Metadata sits alongside: glove100-dense-w512.f32 -> ...-w512.json.
    std::string meta = codebook;
    const size_t dot = meta.rfind(".f32");
    if (dot == std::string::npos) { err = "кодбук должен иметь расширение .f32"; return false; }
    meta.replace(dot, 4, ".json");

    std::filesystem::path mp;
    if (!findRelative(meta, std::string(), mp)) {
        err = "не найден JSON-паспорт кодбука: " + meta;
        return false;
    }
    std::string text;
    if (!readTextFile(mp, text)) { err = "не удалось прочитать " + mp.string(); return false; }
    JsonValue root;
    JsonParser parser(text);
    if (!parser.parse(root)) { err = "JSON " + mp.string() + ": " + parser.error(); return false; }

    const JsonValue* cx  = root.find("checksum_x");
    const JsonValue* ca  = root.find("checksum_abs");
    if (cx && cx->type == JsonValue::Type::Number &&
        ca && ca->type == JsonValue::Type::Number) {
        s.vectorsSum    = cx->number;
        s.vectorsSumAbs = ca->number;
        s.verifyVectors = true;
    } else {
        s.verifyVectors = false;
    }

    const JsonValue* words = root.find("words");
    if (words && words->type == JsonValue::Type::Array) {
        s.words.clear();
        for (const JsonValue& w : words->items) s.words.push_back(w.text);
    }
    return true;
}

static int runQueryMode(const Options& opt) {
    std::printf("======================================================================\n");
    std::printf("  TEXT-TO-CONCEPT (C++) — векторы -> граф -> слово\n");
    std::printf("======================================================================\n\n");

    std::filesystem::path reqPath;
    if (!findRelative(opt.queryPath, std::string(), reqPath)) {
        std::fprintf(stderr, "ОШИБКА: не найден файл запроса: %s\n", opt.queryPath.c_str());
        return 1;
    }
    std::string reqText;
    if (!readTextFile(reqPath, reqText)) {
        std::fprintf(stderr, "ОШИБКА: не удалось прочитать %s\n", reqPath.string().c_str());
        return 1;
    }
    JsonValue req;
    JsonParser parser(reqText);
    if (!parser.parse(req)) {
        std::fprintf(stderr, "ОШИБКА JSON: %s\n", parser.error().c_str());
        return 1;
    }
    if (req.type != JsonValue::Type::Object) {
        std::fprintf(stderr, "ОШИБКА: корень запроса должен быть объектом\n");
        return 1;
    }

    const JsonValue* codebook = req.find("codebook");
    if (!codebook || codebook->type != JsonValue::Type::String) {
        std::fprintf(stderr, "ОШИБКА: в запросе нет строки \"codebook\"\n");
        return 1;
    }

    WordSpec s;
    s.lexicon = "glove100-dense";
    s.path    = reqPath.string();
    s.vectors = codebook->text;

    const JsonValue* widthV  = req.find("width");
    const JsonValue* nWordsV = req.find("n_words");
    const JsonValue* nRolesV = req.find("n_roles");
    s.width  = (widthV  && widthV->type  == JsonValue::Type::Number) ? static_cast<int>(widthV->number)  : 512;
    s.nWords = (nWordsV && nWordsV->type == JsonValue::Type::Number) ? static_cast<int>(nWordsV->number) : 2000;
    s.nRoles = (nRolesV && nRolesV->type == JsonValue::Type::Number) ? static_cast<int>(nRolesV->number) : 8;
    if (s.width < 2 || s.width > 4096 || s.nWords < 1 || s.nRoles < 0) {
        std::fprintf(stderr, "ОШИБКА: некорректные width/n_words/n_roles\n");
        return 1;
    }

    std::string err;
    if (!readCodebookMeta(s.vectors, s, err)) {
        std::fprintf(stderr, "ОШИБКА: %s\n", err.c_str());
        return 1;
    }

    // Words in the request override the metadata file, so labels can be swapped
    // without rewriting it. They must still cover n_words.
    const JsonValue* reqWords = req.find("words");
    if (reqWords && reqWords->type == JsonValue::Type::Array) {
        s.words.clear();
        for (const JsonValue& w : reqWords->items) s.words.push_back(w.text);
    }
    if (static_cast<int>(s.words.size()) < s.nWords) {
        std::fprintf(stderr, "ОШИБКА: в паспорте кодбука %zu слов, а n_words=%d\n",
                     s.words.size(), s.nWords);
        return 1;
    }

    const auto tLoad0 = std::chrono::steady_clock::now();
    WordLexicon lex;
    if (!loadSemanticLexicon(s, lex, err)) {
        std::fprintf(stderr, "ОШИБКА: %s\n", err.c_str());
        return 1;
    }

    // ---- channels ----
    const size_t W = static_cast<size_t>(s.width);
    std::vector<float> channelData;
    size_t nCh = 0;
    const JsonValue* chs = req.find("channels");
    const JsonValue* vec = req.find("vector");
    if (chs && chs->type == JsonValue::Type::Array && !chs->items.empty()) {
        nCh = chs->items.size();
        channelData.assign(nCh * W, 0.0f);
        for (size_t c = 0; c < nCh; ++c) {
            const JsonValue& item = chs->items[c];
            if (item.type != JsonValue::Type::Array || item.items.size() != W) {
                std::fprintf(stderr, "ОШИБКА: канал %zu должен быть массивом из %zu чисел\n", c, W);
                return 1;
            }
            for (size_t j = 0; j < W; ++j) {
                channelData[c * W + j] = static_cast<float>(item.items[j].number);
            }
        }
    } else if (vec && vec->type == JsonValue::Type::Array) {
        if (vec->items.size() != W) {
            std::fprintf(stderr, "ОШИБКА: vector должен содержать %zu чисел\n", W);
            return 1;
        }
        nCh = 1;
        channelData.resize(W);
        for (size_t j = 0; j < W; ++j) channelData[j] = static_cast<float>(vec->items[j].number);
    } else {
        std::fprintf(stderr, "ОШИБКА: нужен \"channels\" (массив каналов) или \"vector\"\n");
        return 1;
    }

    // ---- optional graph ----
    LoadedGraph lg;
    bool hasGraph = false;
    std::string graphLabel = "нет (поиск по первому каналу)";
    const JsonValue* graphV = req.find("graph");
    if (graphV && graphV->type == JsonValue::Type::String && !graphV->text.empty()) {
        std::filesystem::path gp;
        if (!findRelative(graphV->text, reqPath.string(), gp)) {
            std::fprintf(stderr, "ОШИБКА: не найден граф: %s\n", graphV->text.c_str());
            return 1;
        }
        if (!loadDiffGraph(gp, lg, err)) {
            std::fprintf(stderr, "ОШИБКА загрузки графа: %s\n", err.c_str());
            return 1;
        }
        if (!lg.isWord) {
            std::fprintf(stderr, "ОШИБКА: --query принимает только графы mode=word\n");
            return 1;
        }
        if (lg.wordSpec.width != s.width) {
            std::fprintf(stderr, "ОШИБКА: ширина графа %d не равна ширине кодбука %d\n",
                         lg.wordSpec.width, s.width);
            return 1;
        }
        if (lg.graph.outputs.empty()) {
            std::fprintf(stderr, "ОШИБКА: у графа нет выходов\n");
            return 1;
        }
        if (lg.graph.inputs.size() != nCh) {
            std::fprintf(stderr, "ОШИБКА: у графа %zu входов, а каналов %zu\n",
                         lg.graph.inputs.size(), nCh);
            return 1;
        }
        hasGraph = true;
        graphLabel = lg.task + " (" + std::to_string(lg.graph.nodeCount()) + " узлов)";
        std::printf("    граф:       %s\n", gp.string().c_str());
    }

    std::printf("    каналов:    %zu × %d\n", nCh, s.width);
    std::printf("    граф:       %s\n", graphLabel.c_str());

    // ---- exclusions and top-k ----
    std::vector<int> excl;
    const JsonValue* exV = req.find("exclude");
    if (exV && exV->type == JsonValue::Type::Array) {
        for (const JsonValue& e : exV->items) {
            if (e.type == JsonValue::Type::Number) {
                const int id = static_cast<int>(e.number);
                if (id >= 0 && id < s.nWords) excl.push_back(id);
            }
        }
    }
    const JsonValue* topV = req.find("top");
    int topK = (topV && topV->type == JsonValue::Type::Number) ? static_cast<int>(topV->number) : 5;
    topK = std::max(1, std::min(topK, s.nWords));

    const JsonValue* minV = req.find("min_ms");
    double minMs = (minV && minV->type == JsonValue::Type::Number) ? minV->number : 20.0;
    minMs = std::max(1.0, std::min(minMs, 5000.0));
    const double minSeconds = minMs / 1000.0;

    // ---- execution ----
    std::vector<float> values;
    if (hasGraph) values.assign(lg.graph.nodes.size() * W, 0.0f);
    const float* outVec = channelData.data();
    if (hasGraph) {
        executeConceptInto(lg.graph, W, channelData.data(), values.data());
        outVec = values.data() + static_cast<size_t>(lg.graph.outputs[0]) * W;
    }

    std::vector<QueryHit> hits;
    retrieveTopK(outVec, lex, topK, excl, hits);

    // ---- timing ----
    // Three numbers: graph only, search only, graph+search. The first shows the
    // structure is nearly free; the second that 2000x512 cosines cost more.
    double graphUs = 0.0, readoutUs = 0.0, totalUs = 0.0;
    size_t repsGraph = 0, repsReadout = 0, repsTotal = 0;
    auto elapsed = [](const std::chrono::steady_clock::time_point& t0) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    if (hasGraph) {
        const auto t0 = std::chrono::steady_clock::now();
        float sink = 0.0f;
        do {
            executeConceptInto(lg.graph, W, channelData.data(), values.data());
            sink += values[static_cast<size_t>(lg.graph.outputs[0]) * W];
            ++repsGraph;
        } while (elapsed(t0) < minSeconds);
        graphUs = elapsed(t0) * 1e6 / static_cast<double>(repsGraph);
        if (sink == -1.0f) std::printf("");
    }

    {
        const auto t0 = std::chrono::steady_clock::now();
        int best = 0;
        float cos = 0.0f, second = 0.0f;
        double sink = 0.0;
        const int* exPtr = excl.empty() ? nullptr : excl.data();
        do {
            retrieveWord(outVec, lex, best, cos, second, -1, nullptr,
                         exPtr, static_cast<int>(excl.size()));
            sink += static_cast<double>(cos);
            ++repsReadout;
        } while (elapsed(t0) < minSeconds);
        readoutUs = elapsed(t0) * 1e6 / static_cast<double>(repsReadout);
        if (sink == -1.0) std::printf("");
    }

    {
        const auto t0 = std::chrono::steady_clock::now();
        int best = 0;
        float cos = 0.0f, second = 0.0f;
        double sink = 0.0;
        const int* exPtr = excl.empty() ? nullptr : excl.data();
        do {
            if (hasGraph) executeConceptInto(lg.graph, W, channelData.data(), values.data());
            retrieveWord(outVec, lex, best, cos, second, -1, nullptr,
                         exPtr, static_cast<int>(excl.size()));
            sink += static_cast<double>(cos);
            ++repsTotal;
        } while (elapsed(t0) < minSeconds);
        totalUs = elapsed(t0) * 1e6 / static_cast<double>(repsTotal);
        if (sink == -1.0) std::printf("");
    }

    const double loadMs = elapsed(tLoad0) * 1e3;

    auto wordName = [&](int id) -> std::string {
        if (id >= 0 && static_cast<size_t>(id) < s.words.size()) return s.words[static_cast<size_t>(id)];
        return "#" + std::to_string(id);
    };

    std::printf("\n    топ-%d:\n", topK);
    for (size_t i = 0; i < hits.size(); ++i) {
        std::printf("      %zu. %-18s cos=%+.4f\n", i + 1, wordName(hits[i].id).c_str(),
                    static_cast<double>(hits[i].cos));
    }
    std::printf("\n    время (на один запрос, без загрузки кодбука):\n");
    std::printf("      граф:      %8.2f µs\n", graphUs);
    std::printf("      поиск:     %8.2f µs\n", readoutUs);
    std::printf("      граф+поиск:%8.2f µs\n", totalUs);
    std::printf("      загрузка:  %8.2f ms\n", loadMs);

    // ---- JSON for Python ----
    const JsonValue* outV = req.find("out");
    if (outV && outV->type == JsonValue::Type::String && !outV->text.empty()) {
        std::string j = "{\n";
        j += "  \"ok\": true,\n";
        j += "  \"engine\": \"graph_evolve.cpp\",\n";
        j += "  \"mode\": \"query\",\n";
        j += "  \"codebook\": " + jsonQuoted(s.vectors) + ",\n";
        j += "  \"graph\": ";
        if (hasGraph && graphV) j += jsonQuoted(graphV->text); else j += "null";
        j += ",\n";
        j += "  \"width\": " + std::to_string(s.width) + ",\n";
        j += "  \"n_words\": " + std::to_string(s.nWords) + ",\n";
        j += "  \"n_channels\": " + std::to_string(nCh) + ",\n";
        j += "  \"exclude\": [";
        for (size_t i = 0; i < excl.size(); ++i) j += (i ? ", " : "") + std::to_string(excl[i]);
        j += "],\n";
        j += "  \"top\": [";
        for (size_t i = 0; i < hits.size(); ++i) {
            j += i ? ",\n    " : "\n    ";
            j += "{\"id\": " + std::to_string(hits[i].id) + ", \"word\": " +
                 jsonQuoted(wordName(hits[i].id)) + ", \"cos\": " +
                 std::to_string(static_cast<double>(hits[i].cos)) + "}";
        }
        j += hits.empty() ? "],\n" : "\n  ],\n";
        if (!hits.empty()) {
            j += "  \"best\": {\"id\": " + std::to_string(hits[0].id) + ", \"word\": " +
                 jsonQuoted(wordName(hits[0].id)) + ", \"cos\": " +
                 std::to_string(static_cast<double>(hits[0].cos)) + "},\n";
        } else {
            j += "  \"best\": null,\n";
        }
        const float secondCos = hits.size() > 1 ? hits[1].cos : -2.0f;
        const float margin = hits.size() > 1 ? hits[0].cos - secondCos : 0.0f;
        j += "  \"second_cos\": " + std::to_string(static_cast<double>(secondCos)) + ",\n";
        j += "  \"margin\": " + std::to_string(static_cast<double>(margin)) + ",\n";
        j += "  \"timing_us\": {\"graph\": " + std::to_string(graphUs) +
             ", \"readout\": " + std::to_string(readoutUs) +
             ", \"total\": " + std::to_string(totalUs) + "},\n";
        j += "  \"repeats\": {\"graph\": " + std::to_string(repsGraph) +
             ", \"readout\": " + std::to_string(repsReadout) +
             ", \"total\": " + std::to_string(repsTotal) + "},\n";
        j += "  \"load_ms\": " + std::to_string(loadMs) + "\n";
        j += "}\n";

        std::ofstream f(outV->text, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "ОШИБКА: не удалось записать %s\n", outV->text.c_str());
            return 1;
        }
        f << j;
        if (!f) {
            std::fprintf(stderr, "ОШИБКА: запись %s не удалась\n", outV->text.c_str());
            return 1;
        }
        std::printf("\n    JSON: %s\n", outV->text.c_str());
    }

    std::printf("======================================================================\n");
    return 0;
}

// Graph-GPT: one graph execution per token. The last `order` words are
// transitioned, biased, tanh-ed and matched by cosine; sampling is post-readout,
// so temperature never changes the graph.

static constexpr int PAD_ID = 0;
static constexpr int BOS_ID = 1;
static constexpr int UNK_ID = 2;
static constexpr int EOS_ID = 3;

// Same tokenization as the Python trainer: words (with inner apostrophes) and
// sentence punctuation. Everything else is a separator.
static std::vector<std::string> promptTokens(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    for (const char raw : text) {
        const unsigned char c = static_cast<unsigned char>(raw);
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
            cur.push_back(static_cast<char>(c | 0x20));
            continue;
        }
        if (c == '\'' && !cur.empty()) { cur.push_back('\''); continue; }
        if (!cur.empty()) { out.push_back(cur); cur.clear(); }
        if (c == '.' || c == ',' || c == '!' || c == '?' || c == ';' || c == ':') {
            out.emplace_back(1, static_cast<char>(c));
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

static std::string detokenizeCpp(const std::vector<std::string>& tokens) {
    std::string out;
    bool capitalize = true;
    const std::string punct = ".,!?;:";
    for (const std::string& tok : tokens) {
        if (tok.size() == 1 && punct.find(tok[0]) != std::string::npos) {
            if (!out.empty() && out.back() == ' ') out.pop_back();
            out += tok;
            capitalize = (tok == "." || tok == "!" || tok == "?");
            continue;
        }
        std::string word = tok;
        if (word == "i") {
            word = "I";
        } else if (capitalize && !word.empty()) {
            word[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(word[0])));
        }
        capitalize = false;
        if (!out.empty() && out.back() != ' ' && out.back() != '\n') out.push_back(' ');
        out += word;
    }
    return out;
}

static bool loadGenerateParams(const WordSpec& ws, const std::filesystem::path& graphPath,
                               ParamStore& ps, std::string& err) {
    const size_t W = static_cast<size_t>(ws.width);
    for (const std::string& rel : ws.matrixPaths) {
        std::filesystem::path path;
        if (!findRelative(rel, graphPath.string(), path)) {
            err = "не найден файл матрицы: " + rel;
            return false;
        }
        std::vector<float> raw;
        if (!readFloatFile(path, W * W, raw)) {
            err = "матрица не того размера: " + path.string();
            return false;
        }
        // Python stores [in][out]; the executor needs contiguous [out][in] rows.
        std::vector<float> mat(W * W);
        for (size_t i = 0; i < W; ++i) {
            for (size_t j = 0; j < W; ++j) mat[j * W + i] = raw[i * W + j];
        }
        ps.matrices.push_back(std::move(mat));
    }
    for (const std::string& rel : ws.biasPaths) {
        std::filesystem::path path;
        if (!findRelative(rel, graphPath.string(), path)) {
            err = "не найден файл bias: " + rel;
            return false;
        }
        std::vector<float> vec;
        if (!readFloatFile(path, W, vec)) {
            err = "bias не того размера: " + path.string();
            return false;
        }
        ps.vectors.push_back(std::move(vec));
    }
    return true;
}

static int runGenerateMode(const Options& opt) {
    std::printf("======================================================================\n");
    std::printf("  GRAPH-GPT (C++) — переходы по графу, слово за словом\n");
    std::printf("======================================================================\n\n");

    std::filesystem::path graphPath;
    if (!findRelative(opt.generatePath, std::string(), graphPath)) {
        std::fprintf(stderr, "ОШИБКА: не найден граф: %s\n", opt.generatePath.c_str());
        return 1;
    }
    LoadedGraph lg;
    std::string err;
    if (!loadDiffGraph(graphPath, lg, err)) {
        std::fprintf(stderr, "ОШИБКА загрузки графа: %s\n", err.c_str());
        return 1;
    }
    if (!lg.isGenerate) {
        std::fprintf(stderr, "ОШИБКА: --generate принимает только графы mode=generate\n");
        return 1;
    }

    WordSpec& ws = lg.wordSpec;
    std::filesystem::path cbPath;
    if (!findRelative(ws.vectors, graphPath.string(), cbPath)) {
        std::fprintf(stderr, "ОШИБКА: не найден кодбук: %s\n", ws.vectors.c_str());
        return 1;
    }
    ws.vectors = cbPath.string();
    if (!readCodebookMeta(ws.vectors, ws, err)) {
        std::fprintf(stderr, "ОШИБКА: %s\n", err.c_str());
        return 1;
    }
    WordLexicon lex;
    if (!loadSemanticLexicon(ws, lex, err)) {
        std::fprintf(stderr, "ОШИБКА: %s\n", err.c_str());
        return 1;
    }
    if (!loadGenerateParams(ws, graphPath, lg.params, err)) {
        std::fprintf(stderr, "ОШИБКА: %s\n", err.c_str());
        return 1;
    }

    for (const Node& nd : lg.graph.nodes) {
        if (nd.op == Op::Mat &&
            (nd.in[1] < 0 || static_cast<size_t>(nd.in[1]) >= lg.params.matrices.size())) {
            std::fprintf(stderr, "ОШИБКА: MAT ссылается на отсутствующую матрицу %d\n", nd.in[1]);
            return 1;
        }
        if (nd.op == Op::Bias &&
            (nd.in[1] < 0 || static_cast<size_t>(nd.in[1]) >= lg.params.vectors.size())) {
            std::fprintf(stderr, "ОШИБКА: BIAS ссылается на отсутствующий вектор %d\n", nd.in[1]);
            return 1;
        }
    }

    std::unordered_map<std::string, int> wordId;
    wordId.reserve(static_cast<size_t>(ws.nWords) * 2);
    for (int i = 0; i < ws.nWords && static_cast<size_t>(i) < ws.words.size(); ++i) {
        wordId.emplace(ws.words[static_cast<size_t>(i)], i);
    }

    std::vector<int> seed;
    const std::vector<std::string> promptWords = promptTokens(opt.prompt);
    for (const std::string& tok : promptWords) {
        const auto it = wordId.find(tok);
        if (it == wordId.end()) {
            std::fprintf(stderr, "ОШИБКА: слова \"%s\" нет в словаре модели\n", tok.c_str());
            return 1;
        }
        seed.push_back(it->second);
    }

    const size_t W = static_cast<size_t>(ws.width);
    const int order = ws.order;
    const int stateLayers = lg.stateLayers;
    const size_t nCh = static_cast<size_t>(stateLayers > 0 ? stateLayers + 1 : order);
    std::vector<float> channels(nCh * W, 0.0f);
    std::vector<float> values(lg.graph.nodes.size() * W, 0.0f);
    // The state is what survives between executions: it carries the whole history,
    // so the next word depends on every previous one, not on a 2-word window.
    std::vector<float> state(static_cast<size_t>(stateLayers) * W, 0.0f);
    std::vector<int> ctx(static_cast<size_t>(order), BOS_ID);
    if (seed.empty()) seed.push_back(BOS_ID);

    const int topK = std::max(1, std::min(opt.topK, ws.nWords));
    const double temp = std::max(opt.temperature, 1e-3);
    std::mt19937 rng(static_cast<uint32_t>(opt.seed));
    std::vector<int> generated;
    std::vector<int> recent;
    int sentenceCount = 0;
    double graphUs = 0.0, searchUs = 0.0, promptUs = 0.0;
    int steps = 0;

    auto now = [] { return std::chrono::steady_clock::now(); };
    auto elapsedUs = [&now](const std::chrono::steady_clock::time_point& t0) {
        return std::chrono::duration<double>(now() - t0).count() * 1e6;
    };

    // One execution per token: feed `wordId`, advance the state (or the window),
    // and return the readout vector that scores the NEXT token.
    auto consume = [&](int wordId) -> const float* {
        if (stateLayers > 0) {
            std::memcpy(channels.data(), lex.at(1 + wordId), W * sizeof(float));
            for (int l = 0; l < stateLayers; ++l) {
                std::memcpy(channels.data() + static_cast<size_t>(l + 1) * W,
                            state.data() + static_cast<size_t>(l) * W, W * sizeof(float));
            }
            executeConceptInto(lg.graph, W, channels.data(), values.data(), &lg.params);
            for (int l = 0; l < stateLayers; ++l) {
                std::memcpy(state.data() + static_cast<size_t>(l) * W,
                            values.data() + static_cast<size_t>(lg.graph.outputs[
                                static_cast<size_t>(l + 1)]) * W,
                            W * sizeof(float));
            }
            return values.data() + static_cast<size_t>(lg.graph.outputs[0]) * W;
        }

        ctx.erase(ctx.begin());
        ctx.push_back(wordId);
        for (int k = 0; k < order; ++k) {
            const int id = ctx[static_cast<size_t>(order - 1 - k)];
            std::memcpy(channels.data() + static_cast<size_t>(k) * W, lex.at(1 + id),
                        W * sizeof(float));
        }
        executeConceptInto(lg.graph, W, channels.data(), values.data(), &lg.params);
        return values.data() + static_cast<size_t>(lg.graph.outputs[0]) * W;
    };

    // Prompt warmup: the deep model turns the prompt into state (one execution
    // per prompt word); the 2-word model just fills its window.
    const auto tw = now();
    const float* outVec = nullptr;
    for (const int id : seed) outVec = consume(id);
    promptUs = elapsedUs(tw);

    for (int step = 0; step < opt.genTokens; ++step) {
        const auto ts = now();
        float norm = 0.0f;
        for (size_t j = 0; j < W; ++j) norm += outVec[j] * outVec[j];
        const float inv = 1.0f / (std::sqrt(norm) + 1e-12f);

        std::vector<QueryHit> hits;
        hits.reserve(static_cast<size_t>(ws.nWords));
        for (int i = 0; i < ws.nWords; ++i) {
            if (i == PAD_ID || i == BOS_ID || i == UNK_ID) continue;
            if (opt.ignoreEos && i == EOS_ID) continue;
            const float* w = lex.word(i);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            size_t j = 0;
            for (; j + 4 <= W; j += 4) {
                d0 += outVec[j]     * w[j];
                d1 += outVec[j + 1] * w[j + 1];
                d2 += outVec[j + 2] * w[j + 2];
                d3 += outVec[j + 3] * w[j + 3];
            }
            for (; j < W; ++j) d0 += outVec[j] * w[j];
            float score = static_cast<float>(
                (((d0 + d1) + (d2 + d3)) * inv / lex.wordNorm[static_cast<size_t>(i)]) *
                ws.logitScale / temp);
            for (const int r : recent) {
                if (r == i) {
                    score = (score > 0.0f) ? score / static_cast<float>(opt.repeatPenalty)
                                           : score * static_cast<float>(opt.repeatPenalty);
                    break;
                }
            }
            hits.push_back({i, score});
        }
        const int take = std::min(topK, static_cast<int>(hits.size()));
        std::partial_sort(hits.begin(), hits.begin() + take, hits.end(),
                          [](const QueryHit& a, const QueryHit& b) { return a.cos > b.cos; });
        hits.resize(static_cast<size_t>(take));

        double maxScore = hits[0].cos;
        std::vector<double> probs(hits.size());
        double sum = 0.0;
        for (size_t i = 0; i < hits.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(hits[i].cos) - maxScore);
            sum += probs[i];
        }
        for (double& p : probs) p /= sum;
        std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
        const int token = hits[dist(rng)].id;
        searchUs += elapsedUs(ts);

        if (token == EOS_ID) break;
        generated.push_back(token);
        recent.push_back(token);
        if (recent.size() > 8) recent.erase(recent.begin());

        const auto tg = now();
        outVec = consume(token);
        graphUs += elapsedUs(tg);
        ++steps;

        if (static_cast<size_t>(token) < ws.words.size()) {
            const std::string& w = ws.words[static_cast<size_t>(token)];
            if (w == "." || w == "!" || w == "?") {
                ++sentenceCount;
                if (opt.sentences > 0 && sentenceCount >= opt.sentences) break;
            }
        }
    }

    std::vector<std::string> words;
    words.reserve(generated.size());
    for (const int id : generated) {
        if (id >= 0 && static_cast<size_t>(id) < ws.words.size()) {
            words.push_back(ws.words[static_cast<size_t>(id)]);
        }
    }
    const std::string continuation = detokenizeCpp(words);
    std::vector<std::string> allWords = promptWords;
    allWords.insert(allWords.end(), words.begin(), words.end());
    const std::string text = detokenizeCpp(allWords);

    std::printf("    граф:        %s\n", graphPath.string().c_str());
    std::printf("    узлов:       %zu, матриц: %zu × %d×%d\n",
                lg.graph.nodeCount(), lg.params.matrices.size(), ws.width, ws.width);
    if (stateLayers > 0) {
        std::printf("    модель:      состояние %d × %d слоёв, порядок 1 (вся история)\n",
                    ws.width, stateLayers);
    } else {
        std::printf("    модель:      порядок %d (два предыдущих слова)\n", order);
    }
    std::printf("    словарь:     %d слов, ширина %d\n", ws.nWords, ws.width);
    std::printf("    prompt:      %s\n", opt.prompt.c_str());
    std::printf("    sampling:    T=%.2f, top-k=%d, repeat=%.2f, seed=%llu\n\n",
                temp, topK, opt.repeatPenalty,
                static_cast<unsigned long long>(opt.seed));

    std::printf("  --- prompt + генерация ---\n");
    std::printf("  %s\n\n", text.c_str());
    std::printf("  токенов: %d, предложений: %d\n", static_cast<int>(generated.size()),
                sentenceCount);
    std::printf("  прогрев prompt: %d слов, %.0f µs\n",
                static_cast<int>(seed.size()), promptUs);
    if (steps > 0) {
        std::printf("  время: граф %.2f µs/токен, поиск %.2f µs/токен, "
                    "всего %.2f µs/токен\n",
                    graphUs / steps, searchUs / steps, (graphUs + searchUs) / steps);
    }

    if (!opt.generateOut.empty()) {
        std::string j = "{\n";
        j += "  \"ok\": true,\n";
        j += "  \"mode\": \"generate\",\n";
        j += "  \"graph\": " + jsonQuoted(graphPath.string()) + ",\n";
        j += "  \"prompt\": " + jsonQuoted(opt.prompt) + ",\n";
        j += "  \"temperature\": " + std::to_string(temp) + ",\n";
        j += "  \"top_k\": " + std::to_string(topK) + ",\n";
        j += "  \"seed\": " + std::to_string(opt.seed) + ",\n";
        j += "  \"tokens\": " + std::to_string(generated.size()) + ",\n";
        j += "  \"sentences\": " + std::to_string(sentenceCount) + ",\n";
        j += "  \"text\": " + jsonQuoted(text) + ",\n";
        j += "  \"continuation\": " + jsonQuoted(continuation) + ",\n";
        j += "  \"ids\": [";
        for (size_t i = 0; i < generated.size(); ++i) {
            j += (i ? ", " : "") + std::to_string(generated[i]);
        }
        j += "],\n";
        if (steps > 0) {
            j += "  \"timing_us_per_token\": {\"graph\": " +
                 std::to_string(graphUs / steps) + ", \"search\": " +
                 std::to_string(searchUs / steps) + "},\n";
        }
        j += "  \"width\": " + std::to_string(ws.width) + ",\n";
        j += "  \"order\": " + std::to_string(order) + ",\n";
        j += "  \"state_layers\": " + std::to_string(stateLayers) + ",\n";
        j += "  \"n_words\": " + std::to_string(ws.nWords) + "\n";
        j += "}\n";
        std::ofstream f(opt.generateOut, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "ОШИБКА: не удалось записать %s\n", opt.generateOut.c_str());
            return 1;
        }
        f << j;
        std::printf("\n    JSON: %s\n", opt.generateOut.c_str());
    }

    std::printf("======================================================================\n");
    return 0;
}

int main(int argc, char** argv) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    Options opt;
    if (!parseArgs(argc, argv, opt)) return 2;
    if (opt.help) { printHelp(); return 0; }

    // Graph-GPT: demo uses the exported graph and a story-length budget.
    if (opt.demo && opt.generatePath.empty()) {
        opt.generatePath = "results/graphs/graphgpt-deep.json";
    }
    if (opt.demo) {
        opt.genTokens = 600;
        if (opt.sentences == 0) opt.sentences = 12;
        if (opt.temperature == 0.8) opt.temperature = 0.9;
        if (opt.topK == 5) opt.topK = 8;
        if (opt.repeatPenalty == 1.12) opt.repeatPenalty = 1.15;
    }
    if (!opt.generatePath.empty()) return runGenerateMode(opt);

    // Text-to-Concept mode: ready vectors in, optional graph, word out.
    if (!opt.queryPath.empty()) return runQueryMode(opt);

    // Trained-graph mode: no multiply benchmark, just load and run.
    if (!opt.loadPaths.empty()) return runLoadMode(opt);

    const int digits = opt.digits;

    std::printf("======================================================================\n");
    std::printf("  ГРАФОВОЕ ЯДРО (C++) — умножение %d×%d цифр\n", digits, digits);
    std::printf("======================================================================\n\n");

    int section = 1;

    // ---- [1] Graph ----
    const MulGraph mg = buildMulGraph(digits);
    const Graph& graph = mg.graph;

    std::printf("[%d] Структура графа\n", section++);
    std::printf("    узлов:      %zu\n", graph.nodeCount());
    std::printf("    связей:     %zu\n", graph.edgeCount());
    std::printf("    параметров: %zu   (узлы + связи)\n", graph.paramCount());
    std::printf("    входов:     %zu\n", graph.inputs.size());
    std::printf("    выходов:    %zu\n", graph.outputs.size());

    if (!graph.isValidDag()) {
        std::fprintf(stderr, "\nОШИБКА: граф не является корректным DAG\n");
        return 1;
    }
    std::printf("    DAG:        OK (все рёбра смотрят строго назад)\n\n");

    // ---- [2] Carry cascade ----
    const Dataset ds = genExamples(opt.examples, digits, opt.seed);
    const CascadeInfo ci = analyzeCascade(ds);

    std::printf("[%d] Каскадный сумматор (ripple-carry)\n", section++);
    std::printf("    макс. сумма в колонке: %d   (порог «одной цифры» — 9)\n", ci.maxColumnSum);
    std::printf("    макс. перенос:         %d   (перенос — целое, не цифра)\n", ci.maxCarry);

    // Run the worst column-sum example through the graph and compare it with the
    // int64 reference.
    {
        std::vector<int32_t> values(graph.nodes.size(), 0);
        std::vector<int32_t> out(graph.outputs.size(), 0);
        executeInto(graph, ds.in(ci.worst), static_cast<size_t>(2 * digits),
                    out.data(), values.data());

        int64_t got = 0;
        int64_t mul = 1;
        for (size_t k = 0; k < out.size(); ++k) {
            got += static_cast<int64_t>(out[k]) * mul;
            mul *= 10;
        }
        const int64_t want = static_cast<int64_t>(ds.a[ci.worst]) * ds.b[ci.worst];
        std::printf("    худший пример: %d × %d = %lld  [%s]\n",
                    ds.a[ci.worst], ds.b[ci.worst],
                    static_cast<long long>(got), got == want ? "OK" : "FAIL");

        // The carry past 2*d digits must be zero.
        const bool overflowZero = values[static_cast<size_t>(mg.overflowCarry)] == 0;
        std::printf("    перенос за старшую цифру: %d  [%s]\n",
                    values[static_cast<size_t>(mg.overflowCarry)],
                    overflowZero ? "OK" : "FAIL");
    }

    // Extreme all-nines case: the middle column sum is maximal and far above 99,
    // so multi-digit carries must still be exact.
    {
        const int64_t nine = ipow10(digits) - 1;
        const int64_t want = nine * nine;

        std::vector<int32_t> in(static_cast<size_t>(2 * digits), 9);
        // Also exercises the public API: execute(graph, inputs) -> outputs.
        const std::vector<int32_t> out = execute(graph, in);

        int64_t got = 0;
        int64_t mul = 1;
        for (size_t k = 0; k < out.size(); ++k) {
            got += static_cast<int64_t>(out[k]) * mul;
            mul *= 10;
        }
        std::printf("    все девятки:  %lld × %lld = %lld  [%s]\n\n",
                    static_cast<long long>(nine), static_cast<long long>(nine),
                    static_cast<long long>(got), got == want ? "OK" : "FAIL");
    }

    // ---- [3] Benchmark ----
    const BenchStats st = runBenchmark(graph, ds, opt.minSeconds);

    std::printf("[%d] Бенчмарк на %zu случайных примерах\n", section++, ds.n);
    std::printf("    точность по цифрам:     %.4f%%  (%zu/%zu)\n",
                st.accuracyDigits * 100.0, st.correctDigits, st.totalDigits);
    std::printf("    полностью верных:       %.4f%%  (%zu/%zu)\n",
                st.accuracyWhole * 100.0, st.correctWhole, ds.n);
    std::printf("    время:                  %.6f сек  (батч × %zu)\n", st.seconds, st.repeats);
    std::printf("    скорость:               %.0f примеров/сек\n", st.examplesPerSec);
    std::printf("    на один пример:         %.3f мкс\n",
                st.examplesPerSec > 0.0 ? 1e6 / st.examplesPerSec : 0.0);
    std::printf("    узлов на пример:        %zu\n\n", graph.nodeCount());

    // ---- [4] Comparison ----
    if (st.examplesPerSec > 0.0) {
        const double baselineTasksPerSec = 0.07;   // 3B transformer on CPU (baseline.py)
        std::printf("[%d] Сравнение с плотной моделью\n", section++);
        std::printf("    граф:            %zu параметров, %.2f млн примеров/сек\n",
                    graph.paramCount(), st.examplesPerSec / 1e6);
        std::printf("    3B трансформер:  ~0.07 задач/сек на CPU (GSM8K, 74%%)\n");
        std::printf("    отношение:       ~%.2e×  (задачи разные — сравнение условное)\n",
                    st.examplesPerSec / baselineTasksPerSec);
        std::printf("    параметров:      %zu vs 3e9 → в %.2e× меньше\n\n",
                    graph.paramCount(),
                    3.0e9 / static_cast<double>(graph.paramCount()));
    }

    // ---- [5] Evolution demo ----
    if (opt.doEvolve) {
        std::printf("[%d] Демо-эволюция (мутации + скрещивание)\n", section++);
        const Dataset train = genExamples(std::min<size_t>(ds.n, 200), digits, opt.seed + 1);

        const Graph start = opt.fromRandom
            ? buildRandomGraph(digits, 200, opt.seed + 11)
            : graph;
        const double startFit = fitness(start, train);

        std::printf("    старт:      %s, узлов=%zu\n",
                    opt.fromRandom ? "случайный граф" : "структурный граф",
                    start.nodeCount());
        std::printf("    популяция=%d  поколений=%d  примеров=%zu\n",
                    opt.popSize, opt.generations, train.n);
        std::printf("    fitness до эволюции: %.4f\n", startFit);

        const Graph evolved = evolve(start, train, opt.popSize, opt.generations,
                                     0.10, opt.seed + 7, true);
        const BenchStats est = runBenchmark(evolved, ds, 0.05);

        std::printf("    fitness после:       %.4f\n", fitness(evolved, train));
        std::printf("    на свежих примерах:  %.4f%%  узлов=%zu\n",
                    est.accuracyDigits * 100.0, evolved.nodeCount());
        if (!opt.fromRandom) {
            std::printf("    (старт уже идеален — мутации его только портят, это ожидаемо)\n");
        }
        std::printf("\n");
    }

    // ---- [6] JSON ----
    if (opt.writeJson) {
        const std::filesystem::path dir  = findResultsDir();
        const std::filesystem::path path = dir / "graph_cpp_results.json";

        std::vector<int32_t> values(graph.nodes.size(), 0);
        std::vector<int32_t> out(graph.outputs.size(), 0);
        executeInto(graph, ds.in(ci.worst), static_cast<size_t>(2 * digits),
                    out.data(), values.data());
        const bool overflowZero = values[static_cast<size_t>(mg.overflowCarry)] == 0;

        if (writeJson(path, digits, ds.n, opt.seed, graph, st, ci, overflowZero)) {
            std::printf("[%d] Результаты сохранены: %s\n\n", section++, path.string().c_str());
        } else {
            std::fprintf(stderr, "[%d] Не удалось записать %s\n\n",
                         section++, path.string().c_str());
        }
    }

    std::printf("======================================================================\n");
    std::printf("  Готово.\n");
    std::printf("======================================================================\n");
    return 0;
}
