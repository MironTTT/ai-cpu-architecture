#include "blackboard.h"

#include <algorithm>
#include <unordered_set>
#include <utility>

namespace scc {

namespace {

constexpr uint64_t popcount64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (x * 0x0101010101010101ULL) >> 56;
}

}  // namespace

uint32_t Hypervector::hamming(const Hypervector& other) const {
    uint32_t distance = 0;
    for (size_t i = 0; i < kWords; ++i) {
        distance += static_cast<uint32_t>(popcount64(words[i] ^ other.words[i]));
    }
    return distance;
}

NodeId Blackboard::add_node(NodeType type, Value value, bool hot) {
    const NodeId id = next_id_++;
    if (hot) {
        hot_index_.emplace(id, static_cast<uint32_t>(hot_.size()));
        hot_.push_back(Node{id, type, std::move(value)});
    } else {
        cold_.emplace(id, Node{id, type, std::move(value)});
    }
    return id;
}

NodeId Blackboard::add_string_node(NodeType type, const std::string& value, bool hot) {
    return add_node(type, Value{value}, hot);
}

NodeId Blackboard::add_hypervector_node(NodeType type, const Hypervector& value, bool hot) {
    return add_node(type, Value{value}, hot);
}

const Node* Blackboard::get(NodeId id) const {
    const auto hit = hot_index_.find(id);
    if (hit != hot_index_.end()) {
        return &hot_[hit->second];
    }
    const auto cit = cold_.find(id);
    return cit == cold_.end() ? nullptr : &cit->second;
}

Node* Blackboard::get(NodeId id) {
    const auto hit = hot_index_.find(id);
    if (hit != hot_index_.end()) {
        return &hot_[hit->second];
    }
    const auto cit = cold_.find(id);
    return cit == cold_.end() ? nullptr : &cit->second;
}

bool Blackboard::contains(NodeId id) const {
    return get(id) != nullptr;
}

bool Blackboard::set_value(NodeId id, Value value) {
    Node* node = get(id);
    if (node == nullptr) {
        return false;
    }
    node->value = std::move(value);
    return true;
}

bool Blackboard::is_hot(NodeId id) const {
    return hot_index_.find(id) != hot_index_.end();
}

bool Blackboard::mark_hot(NodeId id) {
    if (is_hot(id)) {
        return true;
    }
    const auto it = cold_.find(id);
    if (it == cold_.end()) {
        return false;
    }
    Node node = std::move(it->second);
    cold_.erase(it);
    hot_index_.emplace(id, static_cast<uint32_t>(hot_.size()));
    hot_.push_back(std::move(node));
    return true;
}

bool Blackboard::mark_cold(NodeId id) {
    const auto it = hot_index_.find(id);
    if (it == hot_index_.end()) {
        return cold_.find(id) != cold_.end();
    }
    const uint32_t slot = it->second;
    Node node = std::move(hot_[slot]);
    hot_index_.erase(it);
    if (slot != hot_.size() - 1) {
        hot_[slot] = std::move(hot_.back());
        hot_index_[hot_[slot].id] = slot;
    }
    hot_.pop_back();
    cold_.emplace(id, std::move(node));
    return true;
}

std::vector<NodeId> Blackboard::get_neighbors(NodeId id, Direction direction,
                                              std::optional<EdgeType> type) const {
    std::vector<NodeId> neighbors;
    if (!contains(id)) {
        return neighbors;
    }
    const auto& adjacency = (direction == Direction::Out) ? out_ : in_;
    const auto it = adjacency.find(id);
    if (it == adjacency.end()) {
        return neighbors;
    }
    neighbors.reserve(it->second.size());
    for (const EdgeId edge_id : it->second) {
        if (edge_id >= edges_.size()) {
            continue;
        }
        const Edge& edge = edges_[edge_id];
        if (!edge.alive || (type.has_value() && edge.type != *type)) {
            continue;
        }
        const NodeId candidate = (direction == Direction::Out) ? edge.to : edge.from;
        if (std::find(neighbors.begin(), neighbors.end(), candidate) == neighbors.end()) {
            neighbors.push_back(candidate);
        }
    }
    std::sort(neighbors.begin(), neighbors.end());
    return neighbors;
}

EdgeId Blackboard::add_edge(NodeId from, NodeId to, EdgeType type) {
    if (!contains(from) || !contains(to)) {
        return kInvalidEdge;
    }
    for (const EdgeId edge_id : out_[from]) {
        const Edge& edge = edges_[edge_id];
        if (edge.alive && edge.to == to && edge.type == type) {
            return kInvalidEdge;
        }
    }
    const EdgeId id = static_cast<EdgeId>(edges_.size());
    edges_.push_back(Edge{id, from, to, type, true});
    out_[from].push_back(id);
    in_[to].push_back(id);
    return id;
}

bool Blackboard::remove_edge(EdgeId id) {
    if (id >= edges_.size() || !edges_[id].alive) {
        return false;
    }
    Edge& edge = edges_[id];
    edge.alive = false;
    auto erase_id = [id](std::vector<EdgeId>& ids) {
        ids.erase(std::remove(ids.begin(), ids.end(), id), ids.end());
    };
    const auto out_it = out_.find(edge.from);
    if (out_it != out_.end()) {
        erase_id(out_it->second);
    }
    const auto in_it = in_.find(edge.to);
    if (in_it != in_.end()) {
        erase_id(in_it->second);
    }
    return true;
}

bool Blackboard::remove_edge(NodeId from, NodeId to, EdgeType type) {
    const auto it = out_.find(from);
    if (it == out_.end()) {
        return false;
    }
    std::vector<EdgeId> matches;
    for (const EdgeId edge_id : it->second) {
        if (edge_id >= edges_.size()) {
            continue;
        }
        const Edge& edge = edges_[edge_id];
        if (edge.alive && edge.to == to && edge.type == type) {
            matches.push_back(edge_id);
        }
    }
    for (const EdgeId edge_id : matches) {
        remove_edge(edge_id);
    }
    return !matches.empty();
}

bool Blackboard::has_edge(NodeId from, NodeId to, EdgeType type) const {
    const auto it = out_.find(from);
    if (it == out_.end()) {
        return false;
    }
    for (const EdgeId edge_id : it->second) {
        if (edge_id >= edges_.size()) {
            continue;
        }
        const Edge& edge = edges_[edge_id];
        if (edge.alive && edge.to == to && edge.type == type) {
            return true;
        }
    }
    return false;
}

bool Blackboard::remove_node(NodeId id) {
    if (!contains(id)) {
        return false;
    }
    std::vector<EdgeId> incident;
    const auto out_it = out_.find(id);
    if (out_it != out_.end()) {
        incident.insert(incident.end(), out_it->second.begin(), out_it->second.end());
    }
    const auto in_it = in_.find(id);
    if (in_it != in_.end()) {
        incident.insert(incident.end(), in_it->second.begin(), in_it->second.end());
    }
    std::sort(incident.begin(), incident.end());
    incident.erase(std::unique(incident.begin(), incident.end()), incident.end());
    for (const EdgeId edge_id : incident) {
        remove_edge(edge_id);
    }
    out_.erase(id);
    in_.erase(id);

    const auto hit = hot_index_.find(id);
    if (hit != hot_index_.end()) {
        const uint32_t slot = hit->second;
        hot_index_.erase(hit);
        if (slot != hot_.size() - 1) {
            hot_[slot] = std::move(hot_.back());
            hot_index_[hot_[slot].id] = slot;
        }
        hot_.pop_back();
    } else {
        cold_.erase(id);
    }
    return true;
}

std::vector<NodeId> Blackboard::find_nodes(NodeType type) const {
    std::vector<NodeId> ids;
    for (const Node& node : hot_) {
        if (node.type == type) {
            ids.push_back(node.id);
        }
    }
    for (const auto& entry : cold_) {
        if (entry.second.type == type) {
            ids.push_back(entry.first);
        }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

Blackboard Blackboard::snapshot() const {
    return *this;
}

size_t Blackboard::edge_count() const {
    size_t count = 0;
    for (const Edge& edge : edges_) {
        if (edge.alive) {
            ++count;
        }
    }
    return count;
}

size_t Blackboard::working_set_bytes() const {
    size_t bytes = hot_.capacity() * sizeof(Node);
    bytes += hot_index_.bucket_count() * sizeof(void*);
    for (const Node& node : hot_) {
        bytes += value_payload_bytes(node.value);
    }
    for (const Node& node : hot_) {
        const auto out_it = out_.find(node.id);
        if (out_it != out_.end()) {
            bytes += out_it->second.capacity() * sizeof(EdgeId);
        }
        const auto in_it = in_.find(node.id);
        if (in_it != in_.end()) {
            bytes += in_it->second.capacity() * sizeof(EdgeId);
        }
    }
    for (const Edge& edge : edges_) {
        if (edge.alive && (is_hot(edge.from) || is_hot(edge.to))) {
            bytes += sizeof(Edge);
        }
    }
    return bytes;
}

size_t Blackboard::total_bytes() const {
    size_t bytes = (hot_.capacity() + cold_.size()) * sizeof(Node);
    bytes += hot_index_.bucket_count() * sizeof(void*);
    bytes += cold_.bucket_count() * sizeof(void*);
    for (const Node& node : hot_) {
        bytes += value_payload_bytes(node.value);
    }
    for (const auto& entry : cold_) {
        bytes += value_payload_bytes(entry.second.value);
    }
    bytes += edges_.capacity() * sizeof(Edge);
    for (const auto& entry : out_) {
        bytes += entry.second.capacity() * sizeof(EdgeId);
    }
    for (const auto& entry : in_) {
        bytes += entry.second.capacity() * sizeof(EdgeId);
    }
    return bytes;
}

const char* to_string(NodeType type) {
    switch (type) {
        case NodeType::Concept: return "concept";
        case NodeType::Var: return "var";
        case NodeType::Fact: return "fact";
        case NodeType::Role: return "role";
        case NodeType::Ast: return "ast";
        case NodeType::Rule: return "rule";
        case NodeType::Token: return "token";
        case NodeType::Goal: return "goal";
        case NodeType::Answer: return "answer";
        case NodeType::Tool: return "tool";
        case NodeType::State: return "state";
        case NodeType::Question: return "question";
    }
    return "unknown";
}

const char* to_string(EdgeType type) {
    switch (type) {
        case EdgeType::IsA: return "is_a";
        case EdgeType::Role: return "role";
        case EdgeType::Calls: return "calls";
        case EdgeType::Equals: return "equals";
        case EdgeType::Next: return "next";
    }
    return "unknown";
}

const char* to_string(Direction direction) {
    return direction == Direction::Out ? "out" : "in";
}

const char* value_kind(const Value& value) {
    if (std::holds_alternative<std::string>(value)) {
        return "string";
    }
    if (std::holds_alternative<Hypervector>(value)) {
        return "hypervector";
    }
    if (std::holds_alternative<const void*>(value)) {
        return "pointer";
    }
    return "none";
}

bool value_as_string(const Value& value, std::string& out) {
    const auto* text = std::get_if<std::string>(&value);
    if (text == nullptr) {
        return false;
    }
    out = *text;
    return true;
}

size_t value_payload_bytes(const Value& value) {
    if (const auto* text = std::get_if<std::string>(&value)) {
        return text->capacity();
    }
    if (std::holds_alternative<Hypervector>(value)) {
        return sizeof(Hypervector);
    }
    if (std::holds_alternative<const void*>(value)) {
        return sizeof(const void*);
    }
    return 0;
}

}  // namespace scc
