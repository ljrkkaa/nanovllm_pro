import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,              # 指向待写入的 key 张量的指针
    key_stride,           # key 张量第一个维度的跨度（每个 token 的步长）
    value_ptr,            # 指向待写入的 value 张量的指针
    value_stride,         # value 张量第一个维度的跨度
    k_cache_ptr,          # 全局 k_cache 张量的指针
    v_cache_ptr,          # 全局 v_cache 张量的指针
    slot_mapping_ptr,     # slot_mapping 张量的指针（每个 token 写入 KV cache 的物理位置）
    D: tl.constexpr,      # 单个 token 的 KV 向量长度（num_heads * head_dim）
):
    """
    将 key 和 value 写入分页式（paged）KV Cache。
    每个 token 通过 slot_mapping 映射到一个物理 slot。
    Grid 组织方式：
      - program_id(0): token 维度
    """
    # 当前线程处理的 token 索引 每个 Triton program 负责一个 token
    idx = tl.program_id(0)
    # 其实就是 key[idx, :]
    key_offsets = idx * key_stride + tl.arange(0, D)      # 计算当前 token 的 key 数据在 key 张量中的偏移
    value_offsets = idx * value_stride + tl.arange(0, D)  # 计算当前 token 的 value 数据在 value 张量中的偏移
    key = tl.load(key_ptr + key_offsets)                  # 加载当前 token 的 key 向量
    value = tl.load(value_ptr + value_offsets)            # 从 slot_mapping 中读取该 token 对应的物理 slot
    slot = tl.load(slot_mapping_ptr + idx)                # 读取当前 token 应写入 KV cache 的 slot 位置
    # 把 token 的 KV 向量写入 k_cache[slot, :] 跳过了KV 向量长度（num_heads * head_dim）个元素
    cache_offsets = slot * D + tl.arange(0, D)            # 计算当前 token 在全局 KV cache 中的写入偏移
    tl.store(k_cache_ptr + cache_offsets, key)            # 将 key 向量写入全局 k_cache 的对应 slot
    tl.store(v_cache_ptr + cache_offsets, value)          # 将 value 向量写入全局 v_cache 的对应 slot


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    # 示例：key/value 形状为 (num_tokens, num_kv_heads, head_dim)
    # slot_mapping[i] 指向第 i 个 token 在 KV cache 中的物理 slot
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1         # 保证最后一维连续
    # key.stride(1) 就是当第二个维度的索引从 j 变为 j+1 时，内存中要跳过的元素数量
    assert key.stride(1) == head_dim and value.stride(1) == head_dim  # 保证 head 维度步长正确
    assert k_cache.stride(1) == D and v_cache.stride(1) == D     # 保证 KV cache 步长正确
    assert slot_mapping.numel() == N                             # slot_mapping 数量等于 token 数
    # (N,) 表示一维 grid，总共有 N 个 program。每个 program 负责处理一个 token 的 KV 写入。
    store_kvcache_kernel[(N,)](                                  
        key, key.stride(0),                                      # 传入 key 张量和步长（GPU本地）
        value, value.stride(0),                                  # 传入 value 张量和步长（GPU本地）
        k_cache, v_cache,                                        # 传入全局 KV cache（GPU全局）
        slot_mapping, D                                          # 传入 slot_mapping 和每个 token 的 KV 向量长度（GPU本地）
    )



class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        o: torch.Tensor
        # 示例：输入 q/k/v 可为 (B, N, num_heads*head_dim)，这里统一展平为 token 维度
        # 统一为 (num_tokens, num_heads, head_dim) 形状
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        # numel()返回张量中元素的总数
        if k_cache.numel() and v_cache.numel(): 
            # 将当前 K/V 写入 KV cache（按 slot_mapping 对应位置）
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            # Prefill：处理变长序列（支持 prefix cache）
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            # Decode：从 KV cache 中做增量注意力
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        o = o.view(-1, self.num_heads * self.head_dim)
        return o
