from typing import Callable

from langchain.agents import AgentState
from langchain.agents.middleware import wrap_tool_call, before_model
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command
from utils.logger_handler import logger


# 工具执行监控
@wrap_tool_call
def monitor_tool(
        # 请求的数据封装
        request: ToolCallRequest,
        # 执行的函数本身
        handler: Callable[[ToolCallRequest], ToolMessage | Command]
) -> ToolMessage | Command:
    """
    工具调用中间件，用于监控工具的执行过程。
    在工具执行前后记录日志。

    :param request: 工具调用请求对象
    :param handler: 工具执行函数
    :return: 工具执行结果
    """
    logger.info(f"[tool monitor]执行工具：{request.tool_call['name']}")
    logger.info(f"[tool monitor]传入参数：{request.tool_call['args']}")

    try:
        result = handler(request)

        logger.info(f"[tool monitor]工具{request.tool_call['name']}调用成功")
        return result
    except Exception as e:
        logger.error(f"工具{request.tool_call['name']}调用失败，原因：{str(e)}")
        raise e


# 在模型执行前输出日志
@before_model
def log_before_model(
        # 整个Agent智能体中的状态记录
        state: AgentState,
        # 记录了整个执行过程中的上下文信息
        runtime: Runtime
):
    """
    模型调用前置中间件，用于记录即将发送给模型的消息。

    :param state: 智能体当前状态
    :param runtime: 运行时上下文
    """
    logger.info(f"[log_before_model]即将调用模型，带有{len(state['messages'])}条消息")

    if state['messages']:
        logger.debug(
            f"[log_before_model]{type(state['messages'][-1]).__name__} | {state['messages'][-1].content.strip()}")

    return None
