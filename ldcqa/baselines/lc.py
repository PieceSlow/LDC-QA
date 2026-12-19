"""全文长上下文基线：保留文档原文，交给后续统一问答流程。"""
from .base import BudgetError
from ..evidence import render_blocks


class LC:
    """全文输入只检查预算，不做检索、压缩或截断。"""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def select(self, document_id, context, question, budget, paragraphs=None):
        """保持统一调用接口，实际只需要文档内容和长度预算。"""
        text = render_blocks(paragraphs) if paragraphs is not None else context
        if self.tokenizer.count(text) > budget:
            raise BudgetError('Full document exceeds budget; LC never truncates', [])
        return {'text': text, 'visible_blocks': paragraphs or []}
