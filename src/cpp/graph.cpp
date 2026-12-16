// Structural multiply graph, dataset generation and benchmark.

#include "graph.h"

#include <algorithm>
#include <chrono>
#include <random>

// Balanced add tree: lower dependency depth and more instruction-level
// parallelism than a chain of adds.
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

MulGraph buildMulGraph(int digits) {
    MulGraph res;
    Graph& g = res.graph;

    const int d     = digits;
    const int nCols = 2 * d;

    g.nodes.reserve(static_cast<size_t>(2 * d + d * d + 2 * nCols + nCols));

    // Inputs: a0..a_{d-1}, then b0..b_{d-1}.
    std::vector<int32_t> a(static_cast<size_t>(d));
    std::vector<int32_t> b(static_cast<size_t>(d));
    for (int i = 0; i < d; ++i) a[static_cast<size_t>(i)] = g.addInput();
    for (int j = 0; j < d; ++j) b[static_cast<size_t>(j)] = g.addInput();

    // Partial products p[i][j] = a_i * b_j.
    std::vector<int32_t> p(static_cast<size_t>(d) * static_cast<size_t>(d), -1);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            p[static_cast<size_t>(i * d + j)] =
                g.addNode(Op::Mul, a[static_cast<size_t>(i)], b[static_cast<size_t>(j)]);
        }
    }

    // Per-column cascade adder.
    std::vector<int32_t> digitIdx(static_cast<size_t>(nCols), -1);
    std::vector<int32_t> terms;
    terms.reserve(static_cast<size_t>(d));

    int32_t carry  = -1;   // carry_{k-1}; -1 means none
    for (int k = 0; k < nCols; ++k) {
        // 1. Partial products of column k.
        terms.clear();
        for (int i = 0; i < d; ++i) {
            const int j = k - i;
            if (j >= 0 && j < d) {
                terms.push_back(p[static_cast<size_t>(i * d + j)]);
            }
        }

        // 2. Column sum.
        bool hasSum = false;
        int32_t sum = -1;
        if (!terms.empty()) {
            sum    = addTree(g, terms);
            hasSum = true;
        }

        // 3. Carry from the previous column.
        if (carry >= 0) {
            sum    = hasSum ? g.addNode(Op::Add, sum, carry) : carry;
            hasSum = true;
        }

        // 4. A column with no terms and no carry is zero.
        if (!hasSum) sum = g.addConst(0);

        // 5. digit = s_k % 10, new carry = s_k / 10.
        digitIdx[static_cast<size_t>(k)] = g.addNode(Op::Mod10, sum);
        carry = g.addNode(Op::Div10, sum);
    }

    res.overflowCarry = carry;
    g.outputs = digitIdx;
    return res;
}

int64_t ipow10(int e) {
    int64_t r = 1;
    while (e-- > 0) r *= 10;
    return r;
}

Dataset genExamples(size_t n, int digits, uint64_t seed) {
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

BenchStats runBenchmark(const Graph& g, const Dataset& ds, double minSeconds) {
    using clock = std::chrono::steady_clock;

    BenchStats st;
    st.examples = ds.n;

    std::vector<int32_t> values(g.nodes.size(), 0);
    std::vector<int32_t> out(g.outputs.size(), 0);
    const int cols = 2 * ds.digits;

    // Accuracy: one full pass over all examples.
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

    // Throughput: repeat the batch until the timing window elapses.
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

CascadeInfo analyzeCascade(const Dataset& ds) {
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
