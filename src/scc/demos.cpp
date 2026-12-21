#include "demos.h"

#include "protocol.h"

#include <algorithm>
#include <initializer_list>
#include <utility>

namespace scc {

namespace {

void remove_answers(Blackboard& board) {
    for (const NodeId id : board.find_nodes(NodeType::Answer)) {
        board.remove_node(id);
    }
}

void remove_states(Blackboard& board, std::initializer_list<std::string_view> kinds) {
    for (const NodeId id : board.find_nodes(NodeType::State)) {
        const Node* node = board.get(id);
        if (node == nullptr) {
            continue;
        }
        std::string value;
        if (!value_as_string(node->value, value)) {
            continue;
        }
        for (const std::string_view kind : kinds) {
            if (proto::is_kind(value, kind)) {
                board.remove_node(id);
                break;
            }
        }
    }
}

std::vector<NodeId> add_token_chain(Blackboard& board, const std::vector<std::string>& tokens) {
    std::vector<NodeId> ids;
    ids.reserve(tokens.size());
    for (const std::string& token : tokens) {
        ids.push_back(board.add_string_node(NodeType::Token, token, false));
    }
    for (size_t i = 1; i < ids.size(); ++i) {
        board.add_edge(ids[i - 1], ids[i], EdgeType::Next);
    }
    return ids;
}

DemoTask run_dialog_demo(ToolRunner* tools, const Router* router) {
    DemoTask task;
    task.id = "dialog";
    task.kind = TaskKind::Dialog;
    Blackboard board;
    board.add_string_node(NodeType::Goal, "dialog", false);

    struct Turn {
        std::string user;
        std::string reply;
        std::vector<std::string> reply_tokens;
    };
    const std::vector<Turn> turns = {
        {"Hello", "Hello! What's new?",
         {"Hello", "!", " ", "What's", " ", "new", "?"}},
        {"Fine, and you?", "Great.", {"Great", "."}},
    };

    std::vector<NodeId> user_nodes;
    for (const Turn& turn : turns) {
        std::vector<std::string> chain;
        chain.push_back(turn.user);
        for (const std::string& token : turn.reply_tokens) {
            chain.push_back(token);
        }
        chain.push_back("<eos>");
        user_nodes.push_back(add_token_chain(board, chain).front());

        std::string fact = proto::make_field(proto::kKind, proto::kDialogReply);
        proto::set(fact, "user", turn.user);
        proto::set(fact, "reply", turn.reply);
        board.add_string_node(NodeType::Fact, fact, false);
    }

    Engine engine(board, tools, nullptr, router);
    task.solved = true;
    bool all_turns = true;
    for (size_t i = 0; i < turns.size(); ++i) {
        const NodeId role = board.add_string_node(
            NodeType::Role, proto::make_field(proto::kRoleLabel, "cursor"));
        SolveResult result = engine.solve(TaskKind::Dialog, user_nodes[i], 64);
        for (StepRecord& step : result.steps) {
            step.turn = i + 1;
            step.index = task.steps.size() + 1;
            task.steps.push_back(std::move(step));
        }
        task.turn_answers.push_back(result.answer);
        task.seconds += result.seconds;
        task.max_active_bytes = std::max(task.max_active_bytes, result.max_active_bytes);
        if (!result.solved) {
            all_turns = false;
            task.detail = "turn " + std::to_string(i + 1) + " failed: " + result.detail;
        }

        // Reply text is archived in the result; clear per-turn working nodes so
        // the next turn starts from the same dormant template board.
        remove_answers(board);
        remove_states(board, {proto::kDialogDone, proto::kVerified});
        board.remove_node(role);
        for (const NodeId id : board.find_nodes(NodeType::Token)) {
            board.mark_cold(id);
        }
    }
    task.solved = all_turns;
    if (task.solved) {
        std::string transcript;
        for (size_t i = 0; i < turns.size(); ++i) {
            if (i != 0) {
                transcript += " | ";
            }
            transcript += turns[i].user + " -> " + task.turn_answers[i];
        }
        task.answer = transcript;
        task.detail = std::to_string(turns.size()) + " turns verified through NEXT_TOKEN chains";
    }
    task.final_active_bytes = board.working_set_bytes();
    task.hot_nodes = board.hot_count();
    task.cold_nodes = board.cold_count();
    task.edges = board.edge_count();
    return task;
}

DemoTask run_logic_demo(const Router* router) {
    DemoTask task;
    task.id = "logic";
    task.kind = TaskKind::Logic;
    Blackboard board;
    board.add_string_node(NodeType::Goal, "mortal(socrates)?");
    const NodeId rule = board.add_string_node(NodeType::Rule, "mortal(X) :- human(X)", false);
    board.add_string_node(NodeType::Fact, "human(socrates)", false);

    Engine engine(board, nullptr, nullptr, router);
    const SolveResult result = engine.solve(TaskKind::Logic, rule, 32);
    task.solved = result.solved;
    task.answer = result.answer;
    task.detail = result.detail;
    task.steps = result.steps;
    task.seconds = result.seconds;
    task.max_active_bytes = result.max_active_bytes;
    task.final_active_bytes = board.working_set_bytes();
    task.hot_nodes = board.hot_count();
    task.cold_nodes = board.cold_count();
    task.edges = board.edge_count();
    return task;
}

DemoTask run_code_demo(ToolRunner* tools, const Router* router) {
    DemoTask task;
    task.id = "code";
    task.kind = TaskKind::Code;
    Blackboard board;
    board.add_string_node(NodeType::Goal, "add_log(execute)");
    std::string code_task = proto::make_field(proto::kKind, proto::kCodeTask);
    proto::set(code_task, "file", "src/cpp/graph.h");
    proto::set(code_task, "target", "execute");
    const NodeId state = board.add_string_node(NodeType::State, code_task);

    Engine engine(board, tools, nullptr, router);
    const SolveResult result = engine.solve(TaskKind::Code, state, 32);
    task.solved = result.solved;
    task.answer = result.answer;
    task.detail = result.detail;
    task.steps = result.steps;
    task.seconds = result.seconds;
    task.max_active_bytes = result.max_active_bytes;
    task.final_active_bytes = board.working_set_bytes();
    task.hot_nodes = board.hot_count();
    task.cold_nodes = board.cold_count();
    task.edges = board.edge_count();
    return task;
}

DemoTask run_fact_demo(FactMemory* facts, const Router* router) {
    DemoTask task;
    task.id = "facts";
    task.kind = TaskKind::Fact;
    if (facts == nullptr || facts->size() == 0) {
        task.detail = "fact memory is unavailable";
        return task;
    }
    const std::vector<std::string> questions = {
        "What vitamins are in an apple?",
        "How much fiber is in an apple?",
        "What nutrients are in a banana?",
    };
    task.solved = true;
    bool all_solved = true;
    for (size_t i = 0; i < questions.size(); ++i) {
        Blackboard board;
        facts->attach_to_board(board, false);
        const NodeId question = board.add_string_node(NodeType::Question, questions[i]);
        Engine engine(board, nullptr, facts, router);
        SolveResult result = engine.solve(TaskKind::Fact, question, 32);
        for (StepRecord& step : result.steps) {
            step.turn = i + 1;
            step.index = task.steps.size() + 1;
            task.steps.push_back(std::move(step));
        }
        task.turn_answers.push_back(result.answer);
        task.seconds += result.seconds;
        task.max_active_bytes = std::max(task.max_active_bytes, result.max_active_bytes);
        if (!result.solved) {
            all_solved = false;
            task.detail = "question " + std::to_string(i + 1) + " failed: " + result.detail;
        }
        task.final_active_bytes = board.working_set_bytes();
        task.hot_nodes = board.hot_count();
        task.cold_nodes = board.cold_count();
        task.edges = board.edge_count();
    }
    task.solved = all_solved;
    if (task.solved) {
        std::string transcript;
        for (size_t i = 0; i < questions.size(); ++i) {
            if (i != 0) {
                transcript += " | ";
            }
            transcript += questions[i] + " -> " + task.turn_answers[i];
        }
        task.answer = transcript;
        task.detail = std::to_string(questions.size()) +
                      " fact questions answered via RETRIEVE_ASSOC and COMPOSE_ANSWER";
    }
    return task;
}

}  // namespace

std::vector<DemoTask> run_demos(const std::filesystem::path& root, const Router* router,
                                FactMemory* facts) {
    ToolRunner tools(root);
    FactMemory local_facts;
    std::string error;
    FactMemory* store = facts;
    if (store == nullptr &&
        local_facts.load_csv((root / "data" / "scc" / "facts.csv").string(), error)) {
        store = &local_facts;
    }
    std::vector<DemoTask> tasks;
    tasks.push_back(run_dialog_demo(&tools, router));
    tasks.push_back(run_logic_demo(router));
    tasks.push_back(run_code_demo(&tools, router));
    tasks.push_back(run_fact_demo(store, router));
    return tasks;
}

}  // namespace scc
