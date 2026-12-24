"""调用层：怎么用 agent 问一句话。

agent.py 只负责「把 agent 造出来」，这里负责「怎么用它」。分开的原因是有两条路：

    页面（pages/app.py）走 stream()，要一个字一个字往外吐，中途还要显示「正在检索」，
    所以它自己处理上限提示，不走这里；
    脚本、评测、以后的 API 走同步 invoke，只关心最后那句话，从这里进来。

ask() 目前只有测试脚本在调（tests/ 下），但它是正式代码，不是测试辅助工具，
所以放在项目里，不塞进测试文件。
"""
from langchain.messages import HumanMessage

from app.agent.agent import main_agent
from app.rag.permission import DEFAULT_USER_LEVEL
from app.rag.search_budget import LIMIT_NOTICE, is_refusal


def ask(question, thread_id, use_web=False, user_level=DEFAULT_USER_LEVEL):
    """非流式问答的唯一入口：跑一轮，把「撞上限」的原文换成人话。

    页面走的是 stream()，自己做了同样的替换（见 pages/app.py 里 is_refusal 那一行）。
    但脚本、接口、评测这些都是直接 invoke，拿到的就是中间件那句英文：
        'local_search' tool call limit reached: run limit exceeded (7/6 calls)
    实测 C3（否定式问题）就是这样把英文刷成了最终答案。这里收口，只做这一件事：
    认得出「没真的答出来」就把提示换掉，别的一律原样返回，不吞异常。

    question：这一次问的话。
    thread_id：会话 id。同一个 id 会带上之前的对话记忆（存在 sqlite.db）。
    use_web：传给 pick_prompt，决定这一轮用哪套提示词（联网 / 只查库）。
    user_level：提问者的访问权限（public / member / internal，默认 public），
                经 context 传给意图路由、检索工具和输出校验。
    """
    result = main_agent.invoke(
        {"messages": [HumanMessage(question)]},
        config={"configurable": {"thread_id": thread_id}},
        context={"use_web": use_web, "user_level": user_level},
    )
    text = result["messages"][-1].content
    if not isinstance(text, str):
        # 有的模型把 content 返回成分段列表，统一转成字符串
        text = str(text)
    # is_refusal 同时认两种：over_budget 的中文拒绝前缀，和中间件的英文提示
    if is_refusal(text):
        return LIMIT_NOTICE
    return text


if __name__ == "__main__":
    # 冒烟测试：在项目目录下跑 python qa.py
    # 只验证「能问通、能拿回一句话」，不做断言——要断言的在 tests/ 里。
    # 会真的调一次模型（要 .env 里的 key，会产生 token 费用）。
    print(ask("Transformer 是哪一年提出的？", "smoke-test"))
