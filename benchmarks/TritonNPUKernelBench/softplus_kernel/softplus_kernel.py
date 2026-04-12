import triton
import triton.language as tl
import torch
from packaging import version

TRITON3 = (version.parse(triton.__version__) >= version.parse("3.0.0"))

if TRITON3:
    @triton.jit
    def softplus(dt):
        dt = tl.where(dt <= 20.0, tl.math.log(tl.math.exp(dt) + 1), dt)
        return dt
else:
    @triton.jit
    def softplus(dt):
        dt = tl.where(dt <= 20.0, tl.math.log1p(tl.exp(dt)), dt)
        return dt
    
@triton.jit
def softplus_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    input_block = tl.load(input_ptr + offsets, mask=mask)
    output_block = softplus(input_block)
    tl.store(output_ptr + offsets, output_block, mask=mask)

@triton.jit
def softplus(dt):
    dt = tl.where(dt <= 20.0, tl.math.log1p(tl.exp(dt)), dt)
    return dt