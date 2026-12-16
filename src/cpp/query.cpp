// --query: ready vectors in, top-k words out.
//
// The request carries its own channels, so no table is built here: the optional
// graph transforms the channels and the search scans the codebook. Graph and
// search are timed in separate loops because the graph is nearly free while the
// cosine scan dominates on a 2000 x 512 codebook.

#include "query.h"

#include "graph.h"
#include "json.h"
#include "print.h"
#include "words.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

QueryReport runQueryMode(const Options& opt) {
    QueryReport rep;

    console::banner("TEXT-TO-CONCEPT (C++) - vectors -> graph -> word");

    std::filesystem::path reqPath;
    if (!findRelative(opt.queryPath, std::string(), reqPath)) {
        console::error("query request not found: " + opt.queryPath);
        rep.exitCode = 1;
        return rep;
    }

    std::string reqText;
    if (!readTextFile(reqPath, reqText)) {
        console::error("cannot read " + reqPath.string());
        rep.exitCode = 1;
        return rep;
    }

    JsonValue req;
    JsonParser parser(reqText);
    if (!parser.parse(req)) {
        console::error("JSON " + reqPath.string() + ": " + parser.error());
        rep.exitCode = 1;
        return rep;
    }
    if (req.type != JsonValue::Type::Object) {
        console::error("query root must be an object");
        rep.exitCode = 1;
        return rep;
    }

    const JsonValue* codebook = req.find("codebook");
    if (!codebook || codebook->type != JsonValue::Type::String) {
        console::error("query object has no \"codebook\" string");
        rep.exitCode = 1;
        return rep;
    }

    // The codebook is semantic by definition: the request only points at a raw
    // float32 file, so the formula-built hash lexicons do not apply here.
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
        console::error("invalid width/n_words/n_roles");
        rep.exitCode = 1;
        return rep;
    }

    std::string err;
    if (!readCodebookMeta(s.vectors, s, err)) {
        console::error(err);
        rep.exitCode = 1;
        return rep;
    }

    // Words in the request override the metadata file, so labels can be swapped
    // without rewriting it. They must still cover n_words.
    const JsonValue* reqWords = req.find("words");
    if (reqWords && reqWords->type == JsonValue::Type::Array) {
        s.words.clear();
        for (const JsonValue& w : reqWords->items) s.words.push_back(w.text);
    }
    if (static_cast<int>(s.words.size()) < s.nWords) {
        console::error("codebook supplies " + std::to_string(s.words.size()) +
                       " words but n_words is " + std::to_string(s.nWords));
        rep.exitCode = 1;
        return rep;
    }

    const auto tLoad0 = std::chrono::steady_clock::now();
    WordLexicon lex;
    CodebookInfo cbInfo;
    if (!loadSemanticLexicon(s, lex, err, &cbInfo)) {
        console::error(err);
        rep.exitCode = 1;
        return rep;
    }

    // Filled as soon as the values exist, so an error later still reports what
    // was already established (the caller gets a partial record, never a throw).
    rep.codebook = cbInfo.path.empty() ? s.vectors : cbInfo.path;
    rep.width    = s.width;
    rep.nWords   = s.nWords;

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
                console::error("channel " + std::to_string(c) + " must be an array of " +
                               std::to_string(W) + " numbers");
                rep.exitCode = 1;
                return rep;
            }
            for (size_t j = 0; j < W; ++j) {
                channelData[c * W + j] = static_cast<float>(item.items[j].number);
            }
        }
    } else if (vec && vec->type == JsonValue::Type::Array) {
        if (vec->items.size() != W) {
            console::error("vector must contain " + std::to_string(W) + " numbers");
            rep.exitCode = 1;
            return rep;
        }
        nCh = 1;
        channelData.resize(W);
        for (size_t j = 0; j < W; ++j) channelData[j] = static_cast<float>(vec->items[j].number);
    } else {
        console::error("query needs \"channels\" (array of channels) or \"vector\"");
        rep.exitCode = 1;
        return rep;
    }
    rep.channels = nCh;

    // Without a graph the first channel is the search vector.
    LoadedGraph lg;
    bool hasGraph = false;
    std::string graphLabel = "none (search on the first channel)";
    std::string graphRel;
    const JsonValue* graphV = req.find("graph");
    if (graphV && graphV->type == JsonValue::Type::String && !graphV->text.empty()) {
        std::filesystem::path gp;
        if (!findRelative(graphV->text, reqPath.string(), gp)) {
            console::error("graph not found: " + graphV->text);
            rep.exitCode = 1;
            return rep;
        }
        if (!loadDiffGraph(gp, lg, err)) {
            console::error("graph load failed: " + err);
            rep.exitCode = 1;
            return rep;
        }
        if (!lg.isWord) {
            console::error("query mode accepts only mode=word graphs");
            rep.exitCode = 1;
            return rep;
        }
        if (lg.wordSpec.width != s.width) {
            console::error("graph width " + std::to_string(lg.wordSpec.width) +
                           " does not match codebook width " + std::to_string(s.width));
            rep.exitCode = 1;
            return rep;
        }
        if (lg.graph.outputs.empty()) {
            console::error("graph has no outputs");
            rep.exitCode = 1;
            return rep;
        }
        if (lg.graph.inputs.size() != nCh) {
            console::error("graph has " + std::to_string(lg.graph.inputs.size()) +
                           " inputs but the request has " + std::to_string(nCh) + " channels");
            rep.exitCode = 1;
            return rep;
        }
        hasGraph = true;
        graphRel = graphV->text;
        rep.graphPath = gp.string();
        graphLabel = lg.task + " (" + std::to_string(lg.graph.nodeCount()) + " nodes)";
    }

    rep.graphLabel = graphLabel;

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

    std::vector<float> values;
    if (hasGraph) values.assign(lg.graph.nodes.size() * W, 0.0f);
    const float* outVec = channelData.data();
    if (hasGraph) {
        executeConceptInto(lg.graph, W, channelData.data(), values.data());
        outVec = values.data() + static_cast<size_t>(lg.graph.outputs[0]) * W;
    }

    std::vector<QueryHit> hits;
    retrieveTopK(outVec, lex, topK, excl, hits);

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
        if (sink == -1.0f) console::raw("");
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
        if (sink == -1.0) console::raw("");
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
        if (sink == -1.0) console::raw("");
    }

    const double loadMs = elapsed(tLoad0) * 1e3;

    auto wordName = [&s](int id) -> std::string {
        if (id >= 0 && static_cast<size_t>(id) < s.words.size()) {
            return s.words[static_cast<size_t>(id)];
        }
        return "#" + std::to_string(id);
    };

    rep.topK = topK;
    rep.hits = hits;
    rep.names.reserve(hits.size());
    for (const QueryHit& h : hits) rep.names.push_back(wordName(h.id));
    rep.graphUs   = graphUs;
    rep.readoutUs = readoutUs;
    rep.totalUs   = totalUs;
    rep.loadMs    = loadMs;

    // Machine-readable answer for the Python CLI; same numbers as the console.
    const JsonValue* outV = req.find("out");
    if (outV && outV->type == JsonValue::Type::String && !outV->text.empty()) {
        QueryResultJson q;
        q.codebook    = s.vectors;
        q.graph       = graphRel;   // empty -> null in the writer
        q.width       = s.width;
        q.nWords      = s.nWords;
        q.nChannels   = static_cast<int>(nCh);
        q.exclude     = excl;
        q.top         = hits;
        q.names       = rep.names;
        q.graphUs     = graphUs;
        q.readoutUs   = readoutUs;
        q.totalUs     = totalUs;
        q.loadMs      = loadMs;
        q.repsGraph   = repsGraph;
        q.repsReadout = repsReadout;
        q.repsTotal   = repsTotal;
        if (!writeQueryResult(std::filesystem::path(outV->text), q)) {
            console::error("cannot write " + outV->text);
            rep.exitCode = 1;
        } else {
            rep.jsonOut = outV->text;
        }
    }

    printQueryReport(rep);
    return rep;
}
