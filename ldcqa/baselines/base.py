"""基线的共同约定：接收文档和预算，返回处理后的文本及诊断记录。"""
from typing import Protocol


class BudgetError(ValueError):
    """无法满足预算时使用的异常；trace 保存已尝试的压缩比例等信息。"""
    def __init__(self, message, trace):
        super().__init__(message)
        self.trace = trace



class Baseline(Protocol):
    """说明三个基线都应提供哪些参数，方便 run.py 用相同方式调用。"""
    def select(self, document_id: str, context: str, question: str, budget: int, paragraphs=None) -> dict:
        """返回含 text 的字典；question 可以不用，但参考答案不能传入。"""
        ...
