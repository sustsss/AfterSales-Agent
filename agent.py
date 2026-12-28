"""LangGraph demonstration. No network orders, payments or external write tools."""
from dataclasses import dataclass
from typing import TypedDict
import re

from langgraph.graph import StateGraph, START, END
from retrieval import LocalModels, POLICIES, PolicyIndex

# In this simulation, scenarios are deliberately small and mutually exclusive.
ORDERS = {"A101": ("demo", "取消订单"), "B202": ("demo", "退货"),
          "C303": ("demo", "退款"), "D404": ("other", "退款")}
ALIASES = {
    "取消订单": ("取消订单", "撤单", "取消这单"),
    "退货": ("退货", "寄回商品", "退掉商品"),
    "退款": ("退款", "退钱", "退回货款"),
}
QUESTION = re.compile(r"吗|么|如何|怎么|能否|能不能|可以|多久|何时|哪里|流程|政策|进度|运费|到账|[?？]")
NEGATIVE = re.compile(r"别|不要|不用|不想|不再|暂不|先不|算了|放弃|撤回|停止|无需|不退|不取消|取消退款|取消退货")
REQUEST = re.compile(r"^(?:请)?(?:帮我|给我|我要|我想|办理|申请|请|现在|麻烦|直接|改为|改成)")


@dataclass(frozen=True)
class Pending:
    order: str
    action: str


class State(TypedDict, total=False):
    user: str
    text: str
    pending: Pending | None
    done: set[Pending]
    route: str
    answer: str


def classify(text):
    """Look only at the current turn. On uncertainty prefer clarification."""
    current = re.split(r"改为|改成|还是帮我|改口为", text.strip())[-1].strip()
    intent = [a for a, terms in ALIASES.items() if any(t in current for t in terms)]
    if QUESTION.search(current):
        return "policy", None
    if NEGATIVE.search(current):
        return "stop", None
    if len(intent) != 1:
        return "clarify", None
    compact = re.sub(r"[A-Za-z]\d+|订单号|[\s，。！,!.：:]", "", current)
    if not REQUEST.match(compact) and compact not in ALIASES[intent[0]]:
        return "clarify", None
    return "prepare", intent[0]


def route(state):
    text = state["text"].strip()
    old = state.get("pending")
    if old and text == f"确认 {old.order} {old.action}":
        return {"route": "simulate"}
    # Every non-confirmation turn expires the prior proposal.
    kind, action = classify(text)
    if kind == "prepare":
        orders = set(re.findall(r"[A-Za-z]\d+", text.upper()))
        if len(orders) == 1:
            return {"route": kind, "pending": Pending(orders.pop(), action)}
        kind = "clarify"
    return {"route": kind, "pending": None}


def valid(state):
    p = state["pending"]
    return (p is not None and ORDERS.get(p.order) == (state["user"], p.action)
            and p not in state["done"])


def prepare(state):
    if not valid(state):
        return {"pending": None, "answer": "订单不可办理或已提交，未执行。"}
    p = state["pending"]
    return {"answer": f"如需模拟办理，请回复：确认 {p.order} {p.action}"}


def simulate(state):
    if not valid(state):
        return {"pending": None, "answer": "复核未通过，未执行。"}
    p = state["pending"]
    return {"done": state["done"] | {p}, "pending": None,
            "answer": f"模拟提交成功：{p.order} {p.action}"}


def build_graph(index):
    def policy(state):
        query = state["text"]
        for canonical, variants in ALIASES.items():
            for alias in variants[1:]:
                query = query.replace(alias, canonical)
        hits = index.search(query)
        answer = "\n".join(f"[{key}] {POLICIES[key]}" for key in hits)
        return {"answer": answer or "未找到匹配的示例条款，请补充问题。"}

    graph = StateGraph(State)
    graph.add_node("route_turn", route)
    graph.add_edge(START, "route_turn")
    nodes = {
        "policy": policy, "prepare": prepare, "simulate": simulate,
        "stop": lambda s: {"answer": "已停止，未执行。"},
        "clarify": lambda s: {"answer": "请提供一个订单号和明确操作，未执行。"},
    }
    for name, handler in nodes.items():
        graph.add_node(name, handler)
        graph.add_edge(name, END)
    graph.add_conditional_edges("route_turn", lambda s: s["route"], list(nodes))
    return graph.compile()


class Session:
    """One instance per local conversation. Never accept client-supplied state."""
    def __init__(self, user="demo", index=None):
        self.graph = build_graph(index or PolicyIndex())
        self.state = {"user": user, "done": set(), "pending": None}

    def ask(self, text):
        self.state = self.graph.invoke({**self.state, "text": text})
        return self.state["answer"]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs=2, metavar=("ENCODER_DIR", "RERANKER_DIR"))
    args = parser.parse_args()
    models = LocalModels(*args.models) if args.models else None
    chat = Session(index=PolicyIndex(models))
    print("模拟订单：A101 取消订单 | B202 退货 | C303 退款。输入 /quit 退出。")
    while True:
        try:
            line = input("> ")
        except EOFError:
            break
        if line == "/quit":
            break
        print(chat.ask(line))
