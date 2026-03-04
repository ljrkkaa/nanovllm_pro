from dataclasses import dataclass
import torch


@dataclass
class Context:
    # 是否处于预填充阶段（prefill）
    is_prefill: bool = False
    # Query 累积序列长度（前缀和） 序列长度 = [5, 3, 7] cu_seqlens_q = [0, 5, 8, 15]
    cu_seqlens_q: torch.Tensor | None = None
    # Key 累积序列长度（前缀和）
    cu_seqlens_k: torch.Tensor | None = None
    # Query 最大序列长度
    max_seqlen_q: int = 0
    # Key 最大序列长度
    max_seqlen_k: int = 0
    # slot 映射表（token 到 KV 缓存槽位）这是 Paged / Blocked KV Cache 的关键
    slot_mapping: torch.Tensor | None = None
    # 每条序列的上下文长度
    context_lens: torch.Tensor | None = None
    # block table（序列到块的映射）block_tables 记录每条序列用了哪些 block
    block_tables: torch.Tensor | None = None

_CONTEXT = Context()

def get_context():
    # 获取当前上下文
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    # 设置全局上下文
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context():
    # 重置为默认上下文
    global _CONTEXT
    _CONTEXT = Context()
