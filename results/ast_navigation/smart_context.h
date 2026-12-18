
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// used type: Op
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

// used function: arityOf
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

// used type: Node
struct Node {
    Op      op    = Op::Const;
    uint8_t arity = 0;
    int32_t in[2] = {0, 0};   // input node indices; Const keeps its value in in[0]
    float   thr   = 0.5f;     // Threshold cutoff, unused by other ops
};

// used type: Graph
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

// used function: executeInto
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

// target function: execute
inline std::vector<int32_t> execute(const Graph& g, const std::vector<int32_t>& inputs) {
    std::vector<int32_t> values(g.nodes.size(), 0);
    std::vector<int32_t> out(g.outputs.size(), 0);
    executeInto(g, inputs.data(), inputs.size(), out.data(), values.data());
    return out;
}
