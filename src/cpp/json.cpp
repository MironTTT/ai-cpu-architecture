// JSON parser, diffgraph loader and result writers.
//
// Readers take the format the Python trainers emit; writers keep the exact key
// names and numeric formats that the Python report tools parse, so the file
// layout is not a free choice here.

#include "json.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

const JsonValue* JsonValue::find(const std::string& key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& f : fields) if (f.first == key) return &f.second;
    return nullptr;
}

JsonParser::JsonParser(const std::string& src)
    : begin_(src.data()), p_(src.data()), end_(src.data() + src.size()) {}

bool JsonParser::parse(JsonValue& out) {
    skipWs();
    if (!parseValue(out)) return false;
    skipWs();
    if (p_ != end_) return fail("trailing data after JSON");
    return true;
}

bool JsonParser::fail(const char* msg) {
    // Byte offset so a hand-edited JSON can be located.
    if (err_.empty())
        err_ = std::string(msg) + " (offset " + std::to_string(p_ - begin_) + ")";
    return false;
}

void JsonParser::skipWs() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
}

bool JsonParser::literal(const char* s) {
    const size_t n = std::strlen(s);
    if (static_cast<size_t>(end_ - p_) < n || std::strncmp(p_, s, n) != 0)
        return fail("invalid literal");
    p_ += n;
    return true;
}

bool JsonParser::parseValue(JsonValue& v) {
    skipWs();
    if (p_ >= end_) return fail("unexpected end of file");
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

bool JsonParser::parseNumber(JsonValue& v) {
    char* stop = nullptr;
    const double d = std::strtod(p_, &stop);
    if (stop == p_) return fail("expected a number");
    p_ = stop;
    v.type = JsonValue::Type::Number;
    v.number = d;
    return true;
}

bool JsonParser::parseString(std::string& out) {
    if (p_ >= end_ || *p_ != '"') return fail("expected a string");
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
                if (end_ - p_ < 4) return fail("truncated \\u escape");
                unsigned cp = 0;
                for (int i = 0; i < 4; ++i) {
                    const char h = *p_++;
                    cp <<= 4;
                    if (h >= '0' && h <= '9')      cp |= static_cast<unsigned>(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                    else return fail("bad \\u escape");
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
                return fail("unknown escape sequence");
        }
    }
    return fail("unterminated string");
}

bool JsonParser::parseArray(JsonValue& v) {
    v.type = JsonValue::Type::Array;
    ++p_;                                   // '['
    skipWs();
    if (p_ < end_ && *p_ == ']') { ++p_; return true; }
    for (;;) {
        JsonValue item;
        if (!parseValue(item)) return false;
        v.items.push_back(std::move(item));
        skipWs();
        if (p_ >= end_) return fail("unterminated array");
        if (*p_ == ',') { ++p_; continue; }
        if (*p_ == ']') { ++p_; return true; }
        return fail("expected ',' or ']'");
    }
}

bool JsonParser::parseObject(JsonValue& v) {
    v.type = JsonValue::Type::Object;
    ++p_;                                   // '{'
    skipWs();
    if (p_ < end_ && *p_ == '}') { ++p_; return true; }
    for (;;) {
        skipWs();
        std::string key;
        if (!parseString(key)) return false;
        skipWs();
        if (p_ >= end_ || *p_ != ':') return fail("expected ':'");
        ++p_;
        JsonValue val;
        if (!parseValue(val)) return false;
        v.fields.emplace_back(std::move(key), std::move(val));
        skipWs();
        if (p_ >= end_) return fail("unterminated object");
        if (*p_ == ',') { ++p_; continue; }
        if (*p_ == '}') { ++p_; return true; }
        return fail("expected ',' or '}'");
    }
}

bool readTextFile(const std::filesystem::path& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    if (size < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(size));
    if (size > 0) f.read(out.data(), size);

    // Notepad and PowerShell save UTF-8 with a BOM. Left in place, the parser
    // sees a junk byte instead of '{' and reports "expected a number".
    if (out.size() >= 3 &&
        static_cast<unsigned char>(out[0]) == 0xEF &&
        static_cast<unsigned char>(out[1]) == 0xBB &&
        static_cast<unsigned char>(out[2]) == 0xBF) {
        out.erase(0, 3);
    }
    return true;
}

bool readFloatFile(const std::filesystem::path& path, size_t expect, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff bytes = f.tellg();
    if (bytes < 0 || static_cast<size_t>(bytes) != expect * sizeof(float)) return false;
    f.seekg(0, std::ios::beg);
    out.resize(expect);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    return static_cast<bool>(f);
}

// Resolve a path from the JSON: first relative to the cwd, then next to the
// graph file and two levels above, so --load works both from the project root
// and from src/cpp.
bool findRelative(const std::string& rel, const std::string& baseFile,
                  std::filesystem::path& found) {
    if (rel.empty()) return false;
    std::error_code ec;
    const std::filesystem::path p(rel);
    if (std::filesystem::exists(p, ec)) { found = p; return true; }
    if (!baseFile.empty()) {
        const std::filesystem::path dir = std::filesystem::path(baseFile).parent_path();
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

std::string nowIso() {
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

// error_code overload: probing a missing path during the search must not throw.
static bool dirExists(const std::filesystem::path& p) {
    std::error_code ec;
    return std::filesystem::is_directory(p, ec);
}

// Find results/ near the cwd: ./results, ../results, ../../results.
std::filesystem::path findResultsDir() {
    namespace fs = std::filesystem;
    for (const char* rel : {"results", "../results", "../../results"}) {
        if (dirExists(rel)) return fs::path(rel);
    }
    std::error_code ec;
    fs::create_directories("results", ec);
    return fs::path("results");
}

std::string jsonQuoted(const std::string& s) {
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

// Row count of the table. Formula-defined, so this must match Python exactly:
// the checksums in the JSON are only meaningful when the row count agrees.
int WordSpec::nRows() const {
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

int WordSpec::nChannels() const {
    if (semantic()) {
        if (kind == "facts2") return 5;
        if (kind == "chain")  return 7;
        return 4;
    }
    return nClauses == 1 ? 4 : 5;
}

// Reads diffgraph JSON and builds a plain engine Graph from it.
//
// Indices in the file are global: 0..n_inputs-1 are inputs, then compute nodes.
// Node::in[] uses the same numbering, so no remapping is needed.
bool loadDiffGraph(const std::filesystem::path& path, LoadedGraph& out, std::string& err) {
    std::string text;
    if (!readTextFile(path, text)) { err = "failed to read file"; return false; }

    JsonValue root;
    JsonParser parser(text);
    if (!parser.parse(root)) { err = "JSON: " + parser.error(); return false; }
    if (root.type != JsonValue::Type::Object) { err = "JSON root must be an object"; return false; }

    const JsonValue* format = root.find("format");
    if (!format || format->type != JsonValue::Type::String || format->text != "diffgraph") {
        err = "not a diffgraph file";
        return false;
    }

    const JsonValue* task = root.find("task");
    if (!task || task->type != JsonValue::Type::String) { err = "missing field task"; return false; }
    out.task = task->text;

    const JsonValue* nIn  = root.find("n_inputs");
    const JsonValue* nOut = root.find("n_outputs");
    if (!nIn || !nOut) { err = "missing fields n_inputs/n_outputs"; return false; }
    out.nInputs  = static_cast<int>(nIn->number);
    out.nOutputs = static_cast<int>(nOut->number);

    // mode is optional; when absent the graph is a bit/probability graph, as in
    // every file trained before.
    const JsonValue* mode = root.find("mode");
    if (mode && mode->type == JsonValue::Type::String && mode->text == "concept") {
        out.isConcept = true;

        const JsonValue* width = root.find("width");
        if (!width || width->type != JsonValue::Type::Number) {
            err = "concept graph without field width"; return false;
        }
        out.width = static_cast<int>(width->number);
        if (out.width < 2 || out.width > 1024) { err = "invalid width"; return false; }

        const JsonValue* channels = root.find("channels");
        if (!channels || channels->type != JsonValue::Type::Array ||
            static_cast<int>(channels->items.size()) != out.nInputs) {
            err = "channels does not match n_inputs"; return false;
        }
        for (const JsonValue& c : channels->items) out.channels.push_back(c.text);

        const JsonValue* readout = root.find("readout");
        if (!readout || readout->type != JsonValue::Type::Object) {
            err = "concept graph without readout object"; return false;
        }
        const JsonValue* q = readout->find("query_channel");
        if (!q || q->type != JsonValue::Type::Number) {
            err = "missing readout.query_channel"; return false;
        }
        out.queryChannel = static_cast<int>(q->number);
        if (out.queryChannel < 0 || out.queryChannel >= out.nInputs) {
            err = "query_channel out of channel range"; return false;
        }

        const JsonValue* ds = root.find("dataset");
        if (!ds || ds->type != JsonValue::Type::Object) {
            err = "concept graph without dataset object"; return false;
        }
        const JsonValue* dsTask = ds->find("task");
        if (!dsTask || dsTask->type != JsonValue::Type::String) {
            err = "dataset has no field task"; return false;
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
            err = "dataset has no conf_grid"; return false;
        }
        for (const JsonValue& g : grid->items) out.spec.confGrid.push_back(g.number);

        if (out.spec.width != out.width) {
            err = "dataset width does not match graph width"; return false;
        }
        if (out.spec.task != out.task) {
            err = "dataset task does not match task"; return false;
        }
    }

    if (mode && mode->type == JsonValue::Type::String && mode->text == "word") {
        out.isWord = true;
        WordSpec& ws = out.wordSpec;

        const JsonValue* width = root.find("width");
        if (!width || width->type != JsonValue::Type::Number) {
            err = "word graph without field width"; return false;
        }
        ws.width = static_cast<int>(width->number);
        out.width = ws.width;
        if (ws.width < 16 || ws.width > 8192 || (ws.width & (ws.width - 1)) != 0) {
            err = "width must be a power of two (16..8192)"; return false;
        }

        const JsonValue* channels = root.find("channels");
        if (!channels || channels->type != JsonValue::Type::Array ||
            static_cast<int>(channels->items.size()) != out.nInputs) {
            err = "channels does not match n_inputs"; return false;
        }
        for (const JsonValue& c : channels->items) out.channels.push_back(c.text);

        const JsonValue* ds = root.find("dataset");
        if (!ds || ds->type != JsonValue::Type::Object) {
            err = "word graph without dataset object"; return false;
        }
        const JsonValue* dsTask = ds->find("task");
        if (!dsTask || dsTask->type != JsonValue::Type::String) {
            err = "dataset has no field task"; return false;
        }
        if (dsTask->text != out.task) {
            err = "dataset task does not match task"; return false;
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

        // Semantic mode marker: the codebook lives in a file rather than being
        // computed, so n_nouns/n_verbs/n_triples are not required.
        const JsonValue* vpath = ds->find("vectors");
        const bool semantic = (vpath && vpath->type == JsonValue::Type::String);

        if (!numField("n_words", ws.nWords) || !numField("n_clauses", ws.nClauses)) {
            err = "dataset has no fields n_words/n_clauses"; return false;
        }
        if (!semantic &&
            (!numField("n_nouns", ws.nNouns) || !numField("n_verbs", ws.nVerbs) ||
             !numField("n_triples", ws.nTriples))) {
            err = "dataset has no fields n_nouns/n_verbs/n_triples"; return false;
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
            err = "dataset has no checksums sum_x/sum_y"; return false;
        }
        const JsonValue* lexName = ds->find("lexicon");
        if (lexName && lexName->type == JsonValue::Type::String) ws.lexicon = lexName->text;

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
            if (!intArray("facts", 3, rows, 0)) { err = "bad array facts"; return false; }
            for (const auto& v : rows) ws.facts.push_back({v[0], v[1], v[2]});
            rows.clear();
            if (!intArray("chains", 3, rows, 0)) { err = "bad array chains"; return false; }
            for (const auto& v : rows) ws.chains.push_back({v[0], v[1], v[2]});
            rows.clear();
            if (!intArray("tuples", 4, rows, 0)) { err = "bad array tuples"; return false; }
            for (const auto& v : rows) ws.tuples.push_back({v[0], v[1], v[2], v[3]});

            const JsonValue* excl = ds->find("exclude_channels");
            if (excl && excl->type == JsonValue::Type::Array) {
                for (const JsonValue& c : excl->items)
                    ws.excludeChannels.push_back(static_cast<int>(c.number));
            }
            if (ws.kind != "facts1" && ws.kind != "facts2" && ws.kind != "chain" &&
                ws.kind != "analogy") {
                err = "unknown semantic task: " + ws.kind; return false;
            }
            if (out.nInputs != ws.nChannels()) {
                err = "channel count does not match semantic task kind"; return false;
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
                err = "unknown codebook: " + ws.lexicon; return false;
            }
            if (ws.nWords + 7 > ws.width) {
                err = "codebook does not fit the words at this width"; return false;
            }
        }

        const JsonValue* names = ds->find("words");
        if (names && names->type == JsonValue::Type::Array) {
            ws.words.clear();
            for (const JsonValue& w : names->items) ws.words.push_back(w.text);
        }

        if (ws.nClauses != 1 && ws.nClauses != 2) {
            err = "n_clauses must be 1 or 2"; return false;
        }
        if (out.nOutputs != 1) {
            err = "word graph must have exactly one output"; return false;
        }
        if (!ws.words.empty() && static_cast<int>(ws.words.size()) != ws.nWords) {
            err = "dataset.words has the wrong number of words"; return false;
        }
    }

    // Graph-GPT: word vectors plus transition matrices.
    if (mode && mode->type == JsonValue::Type::String && mode->text == "generate") {
        out.isGenerate = true;
        out.isConcept  = true;
        WordSpec& ws = out.wordSpec;

        const JsonValue* width = root.find("width");
        if (!width || width->type != JsonValue::Type::Number) {
            err = "generate graph without field width"; return false;
        }
        ws.width = static_cast<int>(width->number);
        out.width = ws.width;
        if (ws.width < 16 || ws.width > 4096) { err = "invalid width"; return false; }

        const JsonValue* channels = root.find("channels");
        if (!channels || channels->type != JsonValue::Type::Array ||
            static_cast<int>(channels->items.size()) != out.nInputs) {
            err = "channels does not match n_inputs"; return false;
        }
        for (const JsonValue& c : channels->items) out.channels.push_back(c.text);

        const JsonValue* ds = root.find("dataset");
        if (!ds || ds->type != JsonValue::Type::Object) {
            err = "generate graph without dataset object"; return false;
        }
        const JsonValue* vec = ds->find("vectors");
        const JsonValue* nw  = ds->find("n_words");
        if (!vec || vec->type != JsonValue::Type::String ||
            !nw  || nw->type  != JsonValue::Type::Number) {
            err = "dataset has no vectors/n_words"; return false;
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
            err = "generate graph has no matrices array"; return false;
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
                err = "state_layers does not match n_inputs/n_outputs"; return false;
            }
            if (declared != 1) { err = "state graph must have order 1"; return false; }
            ws.order = 1;
        } else {
            ws.order = declared;
            if (ws.order != out.nInputs) { err = "order does not match n_inputs"; return false; }
            if (out.nOutputs != 1) { err = "generate graph must have exactly one output"; return false; }
        }
        const int maxInputs = out.stateLayers > 0 ? 16 : 8;
        if (out.nInputs < 1 || out.nInputs > maxInputs) {
            err = "generate graph has too many inputs"; return false;
        }
    }

    const JsonValue* nodes = root.find("nodes");
    if (!nodes || nodes->type != JsonValue::Type::Array) { err = "missing nodes array"; return false; }

    out.graph.clear();
    for (size_t i = 0; i < nodes->items.size(); ++i) {
        const JsonValue& item = nodes->items[i];
        if (item.type != JsonValue::Type::Object) { err = "node must be an object"; return false; }

        const JsonValue* name = item.find("op");
        if (!name || name->type != JsonValue::Type::String) { err = "node has no field op"; return false; }

        Op op = Op::Const;
        if (!opFromName(name->text, op)) {
            err = "unknown op: " + name->text;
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
                err = "input nodes must come first";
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
            err = "field execution=\"" + exec->text + "\" does not match the op set";
            return false;
        }
    }

    const JsonValue* outs = root.find("outputs");
    if (!outs || outs->type != JsonValue::Type::Array) { err = "missing outputs array"; return false; }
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
                err = "op " + std::string(opName(nd.op)) + " is not allowed in a concept graph";
                return false;
            }
        }
        if (!out.isFloat) {
            err = "concept graph without float ops cannot be executed";
            return false;
        }
    }

    if (static_cast<int>(out.graph.inputs.size()) != out.nInputs) {
        err = "input count does not match n_inputs";
        return false;
    }
    if (static_cast<int>(out.graph.outputs.size()) != out.nOutputs) {
        err = "output count does not match n_outputs";
        return false;
    }
    if (!out.graph.isValidDag()) { err = "graph is not a valid DAG"; return false; }
    return true;
}

bool readCodebookMeta(const std::string& codebook, WordSpec& s, std::string& err) {
    // Metadata sits alongside: glove100-dense-w512.f32 -> ...-w512.json.
    std::string meta = codebook;
    const size_t dot = meta.rfind(".f32");
    if (dot == std::string::npos) { err = "codebook must have the .f32 extension"; return false; }
    meta.replace(dot, 4, ".json");

    std::filesystem::path mp;
    if (!findRelative(meta, std::string(), mp)) {
        err = "codebook JSON metadata not found: " + meta;
        return false;
    }
    std::string text;
    if (!readTextFile(mp, text)) { err = "failed to read " + mp.string(); return false; }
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

bool loadGenerateParams(const WordSpec& ws, const std::filesystem::path& graphPath,
                        ParamStore& ps, std::string& err) {
    const size_t W = static_cast<size_t>(ws.width);
    for (const std::string& rel : ws.matrixPaths) {
        std::filesystem::path path;
        if (!findRelative(rel, graphPath.string(), path)) {
            err = "matrix file not found: " + rel;
            return false;
        }
        std::vector<float> raw;
        if (!readFloatFile(path, W * W, raw)) {
            err = "matrix has the wrong size: " + path.string();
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
            err = "bias file not found: " + rel;
            return false;
        }
        std::vector<float> vec;
        if (!readFloatFile(path, W, vec)) {
            err = "bias has the wrong size: " + path.string();
            return false;
        }
        ps.vectors.push_back(std::move(vec));
    }
    return true;
}

bool writeGraphResults(const std::filesystem::path& path,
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

bool writeLoadResults(const std::filesystem::path& path,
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

bool writeQueryResult(const std::filesystem::path& path, const QueryResultJson& r) {
    // names[] carries the word text per hit; an id without a name falls back to
    // the "#id" form the console printer uses.
    auto wordText = [&r](size_t i) -> std::string {
        if (i < r.names.size()) return r.names[i];
        return "#" + std::to_string(r.top[i].id);
    };

    std::string j = "{\n";
    j += "  \"ok\": true,\n";
    // Stable protocol tag from the original monolith: Python clients may log it,
    // so it is not renamed when the C++ sources move between files.
    j += "  \"engine\": \"graph_evolve.cpp\",\n";
    j += "  \"mode\": \"query\",\n";
    j += "  \"codebook\": " + jsonQuoted(r.codebook) + ",\n";
    j += "  \"graph\": ";
    if (!r.graph.empty()) j += jsonQuoted(r.graph); else j += "null";
    j += ",\n";
    j += "  \"width\": " + std::to_string(r.width) + ",\n";
    j += "  \"n_words\": " + std::to_string(r.nWords) + ",\n";
    j += "  \"n_channels\": " + std::to_string(r.nChannels) + ",\n";
    j += "  \"exclude\": [";
    for (size_t i = 0; i < r.exclude.size(); ++i) j += (i ? ", " : "") + std::to_string(r.exclude[i]);
    j += "],\n";
    j += "  \"top\": [";
    for (size_t i = 0; i < r.top.size(); ++i) {
        j += (i ? ",\n    " : "\n    ");
        j += "{\"id\": " + std::to_string(r.top[i].id) + ", \"word\": " +
             jsonQuoted(wordText(i)) + ", \"cos\": " +
             std::to_string(static_cast<double>(r.top[i].cos)) + "}";
    }
    j += (r.top.empty() ? "],\n" : "\n  ],\n");
    if (!r.top.empty()) {
        j += "  \"best\": {\"id\": " + std::to_string(r.top[0].id) + ", \"word\": " +
             jsonQuoted(wordText(0)) + ", \"cos\": " +
             std::to_string(static_cast<double>(r.top[0].cos)) + "},\n";
    } else {
        j += "  \"best\": null,\n";
    }
    const float secondCos = r.top.size() > 1 ? r.top[1].cos : -2.0f;
    const float margin = r.top.size() > 1 ? r.top[0].cos - secondCos : 0.0f;
    j += "  \"second_cos\": " + std::to_string(static_cast<double>(secondCos)) + ",\n";
    j += "  \"margin\": " + std::to_string(static_cast<double>(margin)) + ",\n";
    j += "  \"timing_us\": {\"graph\": " + std::to_string(r.graphUs) +
         ", \"readout\": " + std::to_string(r.readoutUs) +
         ", \"total\": " + std::to_string(r.totalUs) + "},\n";
    j += "  \"repeats\": {\"graph\": " + std::to_string(r.repsGraph) +
         ", \"readout\": " + std::to_string(r.repsReadout) +
         ", \"total\": " + std::to_string(r.repsTotal) + "},\n";
    j += "  \"load_ms\": " + std::to_string(r.loadMs) + "\n";
    j += "}\n";

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << j;
    return static_cast<bool>(f);
}

bool writeGenerateResult(const std::filesystem::path& path, const GenerateResultJson& r) {
    std::string j = "{\n";
    j += "  \"ok\": true,\n";
    j += "  \"mode\": \"generate\",\n";
    j += "  \"graph\": " + jsonQuoted(r.graph) + ",\n";
    j += "  \"backend\": " + jsonQuoted(r.backend) + ",\n";
    j += "  \"prompt\": " + jsonQuoted(r.prompt) + ",\n";
    j += "  \"temperature\": " + std::to_string(r.temperature) + ",\n";
    j += "  \"top_k\": " + std::to_string(r.topK) + ",\n";
    j += "  \"seed\": " + std::to_string(r.seed) + ",\n";
    j += "  \"tokens\": " + std::to_string(r.tokens) + ",\n";
    j += "  \"sentences\": " + std::to_string(r.sentences) + ",\n";
    j += "  \"text\": " + jsonQuoted(r.text) + ",\n";
    j += "  \"continuation\": " + jsonQuoted(r.continuation) + ",\n";
    j += "  \"ids\": [";
    for (size_t i = 0; i < r.ids.size(); ++i) {
        j += (i ? ", " : "") + std::to_string(r.ids[i]);
    }
    j += "],\n";
    if (r.hasTiming) {
        j += "  \"timing_us_per_token\": {\"graph\": " +
             std::to_string(r.graphUsPerToken) + ", \"search\": " +
             std::to_string(r.searchUsPerToken) + "},\n";
    }
    j += "  \"width\": " + std::to_string(r.width) + ",\n";
    j += "  \"order\": " + std::to_string(r.order) + ",\n";
    j += "  \"state_layers\": " + std::to_string(r.stateLayers) + ",\n";
    j += "  \"n_words\": " + std::to_string(r.nWords) + "\n";
    j += "}\n";

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << j;
    return static_cast<bool>(f);
}
