// Reference truth tables and concept-space tables.
//
// Both are computed here from the same rules the Python generator used, so a
// verdict about a trained graph is checked against a table that was built
// independently of it. Nothing here uses RNG: enumeration order and the
// confidence grid are fixed, so the checksums must match row for row.

#include "tasks.h"

#include "json.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

// Terminates a timed loop without console output: the volatile store cannot be
// elided, and this module never writes to the console.
void sinkGuard(float value) noexcept {
    volatile float keep = value;
    (void)keep;
}

}   // namespace

bool buildTaskTable(const std::string& name, TaskTable& t, std::string& err) {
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
        err = "unknown task: " + name + " (known: parity4, add2, add8, maj4)";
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

// Run the graph over the whole task table and time it.
//
// forceFloat runs the float path even for a hard graph, so both executors can be
// compared on identical work; otherwise the mode follows the op set.
LoadReport runLoadedGraph(const LoadedGraph& lg, const TaskTable& tt,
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

// Population count, SWAR: no <bitset> and no intrinsics; four steps at width 16.
int popcount32(uint32_t v) noexcept {
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    v = (v + (v >> 4)) & 0x0F0F0F0Fu;
    return static_cast<int>((v * 0x01010101u) >> 24);
}

// Hadamard row: h_c[j] = (-1)^popcount(c & j). Exactly orthogonal, so binding
// concepts is an index xor and distinct concepts have similarity exactly 0.
float hadamardBit(int c, int j) noexcept {
    return (popcount32(static_cast<uint32_t>(c & j)) & 1) ? -1.0f : 1.0f;
}

namespace {

// Write a channel: conf*sign * h_c.
void conceptPut(std::vector<float>& row, size_t channel, int width,
                int c, double conf, double sign) {
    const float w = static_cast<float>(conf * sign);
    float* dst = row.data() + channel * static_cast<size_t>(width);
    for (int j = 0; j < width; ++j) dst[j] = w * hadamardBit(c, j);
}

}   // namespace

// Build the control table from the JSON spec.
bool buildConceptTable(const ConceptSpec& spec, ConceptTable& t, std::string& err) {
    const int width = spec.width;
    const int n = spec.nConcepts;
    const std::vector<double>& grid = spec.confGrid;
    if (width < 4 || (width & (width - 1)) != 0) {
        err = "concept width must be a power of two"; return false;
    }
    if (n < 2 || n > width) { err = "invalid concept count"; return false; }
    if (grid.size() < 1) { err = "empty confidence grid"; return false; }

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

// Run the concept graph over the whole table and time it.
ConceptReport runConceptGraph(const LoadedGraph& lg, const ConceptTable& tt,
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
        if (sink == -1.0f) sinkGuard(sink);
        ++repeats;
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < minSeconds);

    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    rep.repeats = repeats;
    return rep;
}

// Inverse channel decoding: which concept is stored and with what confidence.
// This is an independent table check: if the decoder returns the indices the
// generator intended, the row really is encoded correctly.
void decodeChannel(const float* ch, int width, int nConcepts,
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
