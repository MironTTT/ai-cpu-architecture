#pragma once
// SCC blackboard: typed nodes and edges with a dense hot pool over an
// unordered cold store. Node ids are stable across hot/cold moves.
//
// Values are strings, 512-bit hypervectors, or borrowed pointers. A pointer
// value is stored as an address; the blackboard never owns the pointee.
//
// The hot pool holds the active working set as contiguous Node records. The
// cold store keeps dormant rules, templates, and facts out of that set. Edges
// live in one vector plus out/in adjacency maps keyed by node id.

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace scc {

using NodeId = uint32_t;
using EdgeId = uint32_t;

inline constexpr NodeId kInvalidNode = 0xFFFFFFFFu;
inline constexpr EdgeId kInvalidEdge = 0xFFFFFFFFu;

struct Hypervector {
    static constexpr size_t kBits = 512;
    static constexpr size_t kWords = kBits / 64;

    std::array<uint64_t, kWords> words{};

    bool operator==(const Hypervector& other) const { return words == other.words; }
    bool operator!=(const Hypervector& other) const { return !(*this == other); }
    uint32_t hamming(const Hypervector& other) const;
};

// Node type list starts with the five core kinds; the rest are auxiliary
// records used by the hand-written demos (dialogue tokens, tool results, ...).
enum class NodeType : uint8_t {
    Concept = 0,
    Var,
    Fact,
    Role,
    Ast,
    Rule,
    Token,
    Goal,
    Answer,
    Tool,
    State,
    Question,
};

enum class EdgeType : uint8_t {
    IsA = 0,
    Role,
    Calls,
    Equals,
    Next,
};

enum class Direction : uint8_t {
    Out = 0,
    In,
};

using Value = std::variant<std::monostate, std::string, Hypervector, const void*>;

struct Node {
    NodeId id = kInvalidNode;
    NodeType type = NodeType::Concept;
    Value value;
};

struct Edge {
    EdgeId id = kInvalidEdge;
    NodeId from = kInvalidNode;
    NodeId to = kInvalidNode;
    EdgeType type = EdgeType::IsA;
    bool alive = true;
};

class Blackboard {
public:
    // Adds a node with a fresh id. New nodes are hot by default; pass
    // hot=false to place dormant data directly into the cold store.
    NodeId add_node(NodeType type, Value value, bool hot = true);
    NodeId add_string_node(NodeType type, const std::string& value, bool hot = true);
    NodeId add_hypervector_node(NodeType type, const Hypervector& value, bool hot = true);

    bool remove_node(NodeId id);
    bool remove(NodeId id) { return remove_node(id); }
    bool set_value(NodeId id, Value value);

    EdgeId add_edge(NodeId from, NodeId to, EdgeType type);
    bool remove_edge(EdgeId id);
    bool remove_edge(NodeId from, NodeId to, EdgeType type);
    bool has_edge(NodeId from, NodeId to, EdgeType type) const;

    // Neighbors are returned sorted and unique. With no type filter every
    // edge type participates.
    std::vector<NodeId> get_neighbors(NodeId id, Direction direction = Direction::Out,
                                      std::optional<EdgeType> type = std::nullopt) const;

    const Node* get(NodeId id) const;
    Node* get(NodeId id);
    bool contains(NodeId id) const;
    std::vector<NodeId> find_nodes(NodeType type) const;

    // Hot/cold transfer. Edges and ids do not change.
    bool mark_hot(NodeId id);
    bool mark_cold(NodeId id);
    bool is_hot(NodeId id) const;

    Blackboard snapshot() const;
    void restore(const Blackboard& other) { *this = other; }

    size_t node_count() const { return hot_.size() + cold_.size(); }
    size_t hot_count() const { return hot_.size(); }
    size_t cold_count() const { return cold_.size(); }
    size_t edge_count() const;
    size_t working_set_bytes() const;
    size_t total_bytes() const;

private:
    NodeId next_id_ = 1;
    std::vector<Node> hot_;
    std::unordered_map<NodeId, uint32_t> hot_index_;
    std::unordered_map<NodeId, Node> cold_;

    std::vector<Edge> edges_;
    std::unordered_map<NodeId, std::vector<EdgeId>> out_;
    std::unordered_map<NodeId, std::vector<EdgeId>> in_;
};

const char* to_string(NodeType type);
const char* to_string(EdgeType type);
const char* to_string(Direction direction);
const char* value_kind(const Value& value);
bool value_as_string(const Value& value, std::string& out);
size_t value_payload_bytes(const Value& value);

}  // namespace scc
