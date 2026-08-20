"""PagedAttention implementation in pure PyTorch.

This is an educational implementation that demonstrates the core concepts
of PagedAttention without requiring custom CUDA kernels.
"""

import math
from typing import List, Optional, TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from nano_vllm.core.block import BlockTable


def paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: List["BlockTable"],
    context_lens: List[int],
    block_size: int,
    num_kv_heads: int,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Compute attention with paged KV cache.

    This function gathers K and V from non-contiguous blocks based on
    each sequence's block table, then computes standard scaled dot-product
    attention.

    Args:
        query: Query tensor [batch_size, num_heads, seq_len, head_dim]
        key_cache: Global key cache [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: Global value cache [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: List of BlockTable, one per sequence in batch
        context_lens: List of context lengths (total tokens including new ones)
        block_size: Tokens per block
        num_kv_heads: Number of KV heads (for GQA)
        scale: Attention scale factor (default: 1/sqrt(head_dim))

    Returns:
        Attention output [batch_size, num_heads, seq_len, head_dim]
    """
    batch_size, num_heads, seq_len, head_dim = query.shape
    device = query.device
    dtype = query.dtype

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    # Number of query heads per KV head (for GQA)
    num_kv_groups = num_heads // num_kv_heads

    # Find max context length for padding
    max_context_len = max(context_lens)

    # Gather K and V from blocks for each sequence using vectorized advanced
    # indexing instead of a per-token Python loop. A per-token loop launches
    # batch_size * max_context_len tiny CUDA kernels per call (one per
    # element copy) — on GPU each launch carries fixed dispatch overhead
    # that dwarfs the actual data movement, making this loop ~50x slower
    # on GPU than the equivalent vectorized gather (only ~10x slower on
    # CPU, where there's no per-op device-dispatch tax).
    max_blocks_needed = (max_context_len + block_size - 1) // block_size

    # Pad each sequence's block_ids to max_blocks_needed (padding index 0 is
    # always a valid block; padded positions are masked out below anyway).
    padded_block_ids = torch.zeros(
        (batch_size, max_blocks_needed), device=device, dtype=torch.long
    )
    for batch_idx, block_table in enumerate(block_tables):
        ids = block_table.block_ids
        padded_block_ids[batch_idx, : len(ids)] = torch.tensor(
            ids, device=device, dtype=torch.long
        )

    pos_idx = torch.arange(max_context_len, device=device)
    logical_block = pos_idx // block_size  # [max_context_len]
    slot_in_block = pos_idx % block_size  # [max_context_len]

    # [batch_size, max_context_len]
    physical_block = padded_block_ids[:, logical_block]
    slot_in_block = slot_in_block.unsqueeze(0).expand(batch_size, -1)

    # key_cache: [num_blocks, block_size, num_kv_heads, head_dim]
    # -> [batch_size, max_context_len, num_kv_heads, head_dim]
    gathered_keys = key_cache[physical_block, slot_in_block]
    gathered_values = value_cache[physical_block, slot_in_block]
    # -> [batch_size, num_kv_heads, max_context_len, head_dim]
    gathered_keys = gathered_keys.permute(0, 2, 1, 3)
    gathered_values = gathered_values.permute(0, 2, 1, 3)

    # Expand KV heads for GQA if needed
    # [batch, num_kv_heads, ctx_len, head_dim] -> [batch, num_heads, ctx_len, head_dim]
    if num_kv_groups > 1:
        gathered_keys = gathered_keys.repeat_interleave(num_kv_groups, dim=1)
        gathered_values = gathered_values.repeat_interleave(num_kv_groups, dim=1)

    # Compute attention scores: Q @ K^T
    # query: [batch, num_heads, seq_len, head_dim]
    # gathered_keys: [batch, num_heads, max_ctx_len, head_dim]
    attn_weights = torch.matmul(query, gathered_keys.transpose(-2, -1)) * scale
    # attn_weights: [batch, num_heads, seq_len, max_ctx_len]

    # Create attention mask for padding AND causal masking, vectorized across
    # the batch (previously a per-sequence Python loop).
    # q_idx: [1, seq_len, 1], ctx_idx: [1, 1, max_context_len]
    q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    ctx_idx = torch.arange(max_context_len, device=device).view(1, 1, max_context_len)
    context_lens_t = torch.tensor(context_lens, device=device).view(batch_size, 1, 1)

    # Query positions start at (context_len - seq_len) in the full context
    start_pos = context_lens_t - seq_len

    # Causal mask: query at position q can attend to context positions <= (start_pos + q)
    causal_valid = ctx_idx <= (start_pos + q_idx)
    # Mask padding positions: ctx_idx >= context_len
    padding_valid = ctx_idx < context_lens_t
    valid_mask = (causal_valid & padding_valid).unsqueeze(1)  # [batch, 1, seq_len, max_ctx_len]

    attn_mask = torch.where(
        valid_mask,
        torch.tensor(0.0, device=device, dtype=dtype),
        torch.tensor(float("-inf"), device=device, dtype=dtype),
    )

    attn_weights = attn_weights + attn_mask

    # Softmax
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(dtype)

    # Apply attention to values
    # attn_weights: [batch, num_heads, seq_len, max_ctx_len]
    # gathered_values: [batch, num_heads, max_ctx_len, head_dim]
    output = torch.matmul(attn_weights, gathered_values)
    # output: [batch, num_heads, seq_len, head_dim]

    return output


def write_to_paged_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: "BlockTable",
    start_pos: int,
) -> None:
    """Write new K and V to the paged cache.

    Args:
        key: New key states [1, num_kv_heads, seq_len, head_dim]
        value: New value states [1, num_kv_heads, seq_len, head_dim]
        key_cache: Global key cache [num_blocks, block_size, num_kv_heads, head_dim]
        value_cache: Global value cache [num_blocks, block_size, num_kv_heads, head_dim]
        block_table: BlockTable for this sequence
        start_pos: Starting position in the sequence for these tokens
    """
    seq_len = key.shape[2]
    block_size = block_table.block_size
    device = key.device

    # Vectorized write: compute all (physical_block, slot) targets at once
    # instead of writing one token at a time in a Python loop.
    positions = torch.arange(start_pos, start_pos + seq_len)
    logical_blocks = (positions // block_size).tolist()
    slot_in_block = (positions % block_size).to(device)
    physical_block = torch.tensor(
        [block_table.block_ids[lb] for lb in logical_blocks], device=device
    )

    # key/value: [1, num_kv_heads, seq_len, head_dim] -> [seq_len, num_kv_heads, head_dim]
    key_cache[physical_block, slot_in_block] = key[0].transpose(0, 1)
    value_cache[physical_block, slot_in_block] = value[0].transpose(0, 1)
