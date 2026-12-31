import torch
from einops import rearrange, einsum
import math


class FlashAttn_Pytorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        _device, _dtype = Q.device, Q.dtype
        batch, N_q, dim = Q.shape
        _, N_k, _ = K.shape

        B_q, B_k = 16, 16
        ctx.B_q, ctx.B_k = B_q, B_k
    
        O = torch.empty((batch, N_q, dim), device=_device, dtype=torch.float32)
        L = torch.empty((batch, N_q), device=_device, dtype=torch.float32)

        for i in range(0, N_q, B_q):
            Q_i = Q[:, i:i+B_q, :]
            O_i = torch.zeros((B_q, dim), device=_device, dtype=torch.float32)
            m = torch.full((batch, B_q), -float("inf"), device=_device, dtype=torch.float32)
            l = torch.zeros((batch, B_q), device=_device, dtype=torch.float32)

            for j in range(0, N_k, B_k):
                K_j = K[:, j:j+B_k, :]
                V_j = V[:, j:j+B_k, :]
        
                S = einsum(Q_i, K_j, "... query d_k, ... key d_k -> ... query key") / math.sqrt(dim)
                if is_causal:
                    offset_Q = i * B_q + torch.arange(0, B_q)
                    offset_Q = offset_Q.to(_device)
                    offset_K = j * B_k + torch.arange(0, B_k)
                    offset_K = offset_K.to(_device)
                    S = torch.where(offset_Q[:,None] >= offset_K[None,:], S, -1.0e6)

                m_i = torch.maximum(m, S.max(dim=-1).values)

                P_i = torch.exp(S - m_i.unsqueeze(-1))
                l_i = torch.exp(m - m_i) * l + P_i.sum(dim=-1)

                O_i = (torch.exp(m - m_i)).unsqueeze(-1) * O_i + torch.matmul(P_i, V_j)

                m, l = m_i, l_i

            O_i = O_i / l.unsqueeze(-1)
            O[:, i : i + B_q, :] = O_i.to(_dtype)

            L[:, i : i + B_q] = m + torch.log(l)

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal

        return O

    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        B_q, B_k = ctx.B_q, ctx.B_k

        _device, _dtype = Q.device, Q.dtype
        batch, N_q, dim = Q.shape
        _, N_k, _ = K.shape

        D = (dO * O).sum(dim=-1)

        dQ = torch.zeros((batch, N_q, dim), device=_device, dtype=torch.float32)
        dK = torch.zeros((batch, N_k, dim), device=_device, dtype=torch.float32)
        dV = torch.zeros((batch, N_k, dim), device=_device, dtype=torch.float32)

        for j in range(0, N_k, B_k):
            K_j = K[:, j:j+B_k, :]
            V_j = V[:, j:j+B_k, :]

            dK_j = dK[:, j:j+B_k, :]
            dV_j = dV[:, j:j+B_k, :]

            for i in range(0, N_q, B_q):
                Q_i = Q[:, i:i+B_q, :]
                O_i = O[:, i:i+B_q, :]
                dO_i = dO[:, i:i+B_q, :]
                dQ_i = dQ[:, i:i+B_q, :]

                L_i = L[:, i:i+B_q]
                D_i = D[:, i:i+B_q]
        
                S = torch.matmul(Q_i, K_j.transpose(-1, -2)) / math.sqrt(dim)
                if ctx.is_causal:
                    offset_Q = i * B_q + torch.arange(0, B_q)
                    offset_Q = offset_Q.to(_device)
                    offset_K = j * B_k + torch.arange(0, B_k)
                    offset_K = offset_K.to(_device)
                    S = torch.where(offset_Q[:,None] >= offset_K[None,:], S, -1.0e6)

                # 卡了一个下午，才发现是维度搞错了，看来用索引不一定比unsqueeze好，[:,None] 等价于 unsqueeze(1)，根本不会报错！！！
                P_i = torch.exp(S - L_i[:, :, None])
                dV_j += torch.matmul(P_i.transpose(-1, -2), dO_i)
                dP = torch.matmul(dO_i, V_j.transpose(-1, -2))

                dS = P_i * (dP - D_i[:, :, None]) / math.sqrt(dim)
                dQ_i += torch.matmul(dS, K_j)
                dK_j += torch.matmul(dS.transpose(-1, -2), Q_i)

        return dQ, dK, dV, None


import triton
import triton.language as tl

# triton中不能用pytorch
# _fwd_configs = [
#     triton.Config({"Q_TILE_SIZE": 32,  "K_TILE_SIZE": 32}),
#     triton.Config({"Q_TILE_SIZE": 64,  "K_TILE_SIZE": 32}),
#     triton.Config({"Q_TILE_SIZE": 64,  "K_TILE_SIZE": 64}),
#     triton.Config({"Q_TILE_SIZE": 128, "K_TILE_SIZE": 32}),
#     triton.Config({"Q_TILE_SIZE": 128, "K_TILE_SIZE": 64}),
#     triton.Config({"Q_TILE_SIZE": 32,  "K_TILE_SIZE": 32}),
#     triton.Config({"Q_TILE_SIZE": 64,  "K_TILE_SIZE": 32}),
#     triton.Config({"Q_TILE_SIZE": 64,  "K_TILE_SIZE": 64}),
#     triton.Config({"Q_TILE_SIZE": 128, "K_TILE_SIZE": 32}),
#     triton.Config({"Q_TILE_SIZE": 128, "K_TILE_SIZE": 64}),
# ]
# autotune会在调用 kernel 的时候自动运行
# @triton.autotune(
#     configs=_fwd_configs,
#     key=["N_QUERIES", "N_KEYS", "D"],  # key 的值发生了变化, configs 会解析并更新
# )
@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES: tl.constexpr, 
    N_KEYS: tl.constexpr,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    # tl.program_id() 提供了一种查询当前运行的是哪个线程块的方式
    # tl.num_programs() 返回在给定 axis（轴）上启动的程序实例数量，也就是 launch 时的实际值 总batch
    row_tile_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    B = tl.num_programs(1)

    # block pointer 提供了一种从内存的 ND 区域中选择数据并移动选择区域的方式
    # 更改 base pointer 来把 block pointer 降为二维
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_idx * stride_qb,
        shape=(N_QUERIES, D,),
        strides=(stride_qq, stride_qd,),
        offsets=(row_tile_idx * Q_TILE_SIZE, 0,),
        block_shape=(Q_TILE_SIZE, D,),
        order=(1, 0),
    )
    
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_idx * stride_kb,
        shape=(N_KEYS, D,),
        strides=(stride_kk, stride_kd,),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D,),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_idx * stride_vb,
        shape=(N_KEYS, D,),
        strides=(stride_vk, stride_vd,),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D,),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_idx * stride_ob,
        shape=(N_QUERIES, D,),
        strides=(stride_oq, stride_od,),
        offsets=(row_tile_idx * Q_TILE_SIZE, 0,),
        block_shape=(Q_TILE_SIZE, D,),
        order=(1, 0),
    )

    # ---- L 注意没有 D 维 ----
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_idx * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(row_tile_idx * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    Q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")

    acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)

    l_j_1 = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m_j_1 =  tl.full((Q_TILE_SIZE,), -float("inf"), tl.float32)

    #------------------------------causal 优化 Ver2-------------------------------------
    # triton不支持continue和break
    Q_start = row_tile_idx * Q_TILE_SIZE
    Q_end = Q_start + Q_TILE_SIZE

    if is_causal:
        non_mask = min(N_KEYS, Q_start)
        for j in tl.range(tl.cdiv(non_mask, K_TILE_SIZE)):
            K_start = j * K_TILE_SIZE
            K_end = K_start + K_TILE_SIZE

            K = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
            V = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero") 

            S_j = tl.dot(Q, tl.trans(K)) * scale

            # online softmax
            # pytorch: .max(dim=-1).values ,triton: .max(axis=-1)
            m_j = tl.maximum(m_j_1, tl.max(S_j, axis=1))

            P_j = tl.exp(S_j - m_j[:, None])
            l_j = tl.exp(m_j_1 - m_j) * l_j_1 + tl.sum(P_j, axis=1)

            acc = (tl.exp(m_j_1 - m_j))[:, None] * acc
            acc = tl.dot(P_j.to(V.dtype), V, acc=acc)

            m_j_1, l_j_1 = m_j, l_j

            K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
            V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

        if Q_start < N_KEYS:
            K = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
            V = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero") 

            S_j = tl.dot(Q, tl.trans(K)) * scale

            offset_Q = Q_start + tl.arange(0, Q_TILE_SIZE)
            offset_K = Q_start + tl.arange(0, K_TILE_SIZE)
            S_j = tl.where(offset_Q[:,None] >= offset_K[None,:], S_j, -1.0e6)

            m_j = tl.maximum(m_j_1, tl.max(S_j, axis=1))

            P_j = tl.exp(S_j - m_j[:, None])
            l_j = tl.exp(m_j_1 - m_j) * l_j_1 + tl.sum(P_j, axis=1)

            acc = (tl.exp(m_j_1 - m_j))[:, None] * acc
            acc = tl.dot(P_j.to(V.dtype), V, acc=acc)

            m_j_1, l_j_1 = m_j, l_j

    else:
        for j in tl.range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
            K = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
            V = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero") 

            S_j = tl.dot(Q, tl.trans(K)) * scale
            m_j = tl.maximum(m_j_1, tl.max(S_j, axis=1))

            P_j = tl.exp(S_j - m_j[:, None])
            l_j = tl.exp(m_j_1 - m_j) * l_j_1 + tl.sum(P_j, axis=1)

            acc = (tl.exp(m_j_1 - m_j))[:, None] * acc
            acc = tl.dot(P_j.to(V.dtype), V, acc=acc)

            m_j_1, l_j_1 = m_j, l_j

            K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
            V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    acc = acc / l_j_1[:, None]
    l_j_1 = m_j_1 + tl.log(l_j_1)

    tl.store(O_block_ptr, acc.to(O_ptr.type.element_ty), boundary_check=(0, 1))

    # make_block_ptr的 L_block_ptr 已经自带边界检查
    tl.store(L_block_ptr, l_j_1, boundary_check=(0,))
    # pos = row_tile_idx * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
    # tl.store(L_block_ptr, l_j_1, mask=(pos < N_QUERIES))


@triton.jit
def flash_bwd_dq_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    DO_ptr, DQ_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    stride_dob, stride_doq, stride_dod,
    stride_dqb, stride_dqq, stride_dqd,
    N_QUERIES: tl.constexpr,
    N_KEYS: tl.constexpr,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    row_tile_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    B = tl.num_programs(1)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_idx * stride_qb,
        shape=(N_QUERIES, D,),
        strides=(stride_qq, stride_qd,),
        offsets=(row_tile_idx * Q_TILE_SIZE, 0,),
        block_shape=(Q_TILE_SIZE, D,),
        order=(1, 0),
    )
    
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_idx * stride_kb,
        shape=(N_KEYS, D,),
        strides=(stride_kk, stride_kd,),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D,),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_idx * stride_vb,
        shape=(N_KEYS, D,),
        strides=(stride_vk, stride_vd,),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D,),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_idx * stride_ob,
        shape=(N_QUERIES, D,),
        strides=(stride_oq, stride_od,),
        offsets=(row_tile_idx * Q_TILE_SIZE, 0,),
        block_shape=(Q_TILE_SIZE, D,),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_idx * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(row_tile_idx * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    DO_block_ptr = tl.make_block_ptr(
        DO_ptr + batch_idx * stride_dob,
        shape=(N_QUERIES, D,),
        strides=(stride_doq, stride_dod,),
        offsets=(row_tile_idx * Q_TILE_SIZE, 0,),
        block_shape=(Q_TILE_SIZE, D,),
        order=(1, 0),
    )

    DQ_block_ptr = tl.make_block_ptr(
        DQ_ptr + batch_idx * stride_dqb,
        shape=(N_QUERIES, D,),
        strides=(stride_dqq, stride_dqd,),
        offsets=(row_tile_idx * Q_TILE_SIZE, 0,),
        block_shape=(Q_TILE_SIZE, D,),
        order=(1, 0),
    )

    Q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    O = tl.load(O_block_ptr, boundary_check=(0, 1), padding_option="zero")
    dO = tl.load(DO_block_ptr, boundary_check=(0, 1), padding_option="zero")

    L = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")
    D_ = tl.sum(dO * O, axis=1)

    dq = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)

    #------------------------------causal 优化-------------------------------------
    Q_start = row_tile_idx * Q_TILE_SIZE
    Q_end = Q_start + Q_TILE_SIZE

    for j in tl.range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        #------------------------------causal 优化-------------------------------------
        K_start = j * K_TILE_SIZE
        K_end = K_start + K_TILE_SIZE
        fully_masked = IS_CAUSAL and (K_start >= Q_end)

        if not fully_masked:
            K = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
            V = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero") 

            S = tl.dot(Q, tl.trans(K)) * scale
            if IS_CAUSAL:
                if K_end - 1 <= Q_start:
                    pass
                else:
                    offset_Q = Q_start + tl.arange(0, Q_TILE_SIZE)
                    offset_K = K_start + tl.arange(0, K_TILE_SIZE)
                    S = tl.where(offset_Q[:,None] >= offset_K[None,:], S, -1.0e6)

            P = tl.exp(S - L[:, None])

            dP = tl.dot(dO, tl.trans(V))
            dS = P * (dP - D_[:, None]) * scale

            dq += tl.dot(dS, K)

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    tl.store(DQ_block_ptr, dq.to(DQ_ptr.type.element_ty), boundary_check=(0, 1))

@triton.jit
def flash_bwd_dkv_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    DO_ptr, DK_ptr, DV_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    stride_dob, stride_doq, stride_dod,
    stride_dkb, stride_dkk, stride_dkd,
    stride_dvb, stride_dvk, stride_dvd,
    N_QUERIES: tl.constexpr,
    N_KEYS: tl.constexpr,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    row_tile_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    B = tl.num_programs(1)

    # 注意：内核按 K_tile 切分，要循环遍历 Q，Q的offset是0
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_idx * stride_qb,
        shape=(N_QUERIES, D,),
        strides=(stride_qq, stride_qd,),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D,),
        order=(1, 0),
    )
    
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_idx * stride_kb,
        shape=(N_KEYS, D,),
        strides=(stride_kk, stride_kd,),
        offsets=(row_tile_idx * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D,),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_idx * stride_vb,
        shape=(N_KEYS, D,),
        strides=(stride_vk, stride_vd,),
        offsets=(row_tile_idx * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D,),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_idx * stride_ob,
        shape=(N_QUERIES, D,),
        strides=(stride_oq, stride_od,),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D,),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_idx * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(0,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    DO_block_ptr = tl.make_block_ptr(
        DO_ptr + batch_idx * stride_dob,
        shape=(N_QUERIES, D,),
        strides=(stride_doq, stride_dod,),
        offsets=(0, 0),
        block_shape=(Q_TILE_SIZE, D,),
        order=(1, 0),
    )

    DK_block_ptr = tl.make_block_ptr(
        DK_ptr + batch_idx * stride_dkb,
        shape=(N_KEYS, D,),
        strides=(stride_dkk, stride_dkd,),
        offsets=(row_tile_idx * K_TILE_SIZE, 0,),
        block_shape=(K_TILE_SIZE, D,),
        order=(1, 0),
    )
    DV_block_ptr = tl.make_block_ptr(
        DV_ptr + batch_idx * stride_dvb,
        shape=(N_KEYS, D,),
        strides=(stride_dvk, stride_dvd,),
        offsets=(row_tile_idx * K_TILE_SIZE, 0,),
        block_shape=(K_TILE_SIZE, D,),
        order=(1, 0),
    )

    K = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
    V = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

    dk = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)
    dv = tl.zeros((K_TILE_SIZE, D), dtype=tl.float32)

    #------------------------------causal 优化-------------------------------------
    K_start = row_tile_idx * K_TILE_SIZE
    K_end = K_start + K_TILE_SIZE

    for i in tl.range(tl.cdiv(N_QUERIES, Q_TILE_SIZE)):

        #------------------------------causal 优化-------------------------------------
        Q_start = i * Q_TILE_SIZE
        Q_end = Q_start + Q_TILE_SIZE
        fully_masked = IS_CAUSAL and (K_start >= Q_end)

        if not fully_masked:
            Q = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
            O = tl.load(O_block_ptr, boundary_check=(0, 1), padding_option="zero")
            dO = tl.load(DO_block_ptr, boundary_check=(0, 1), padding_option="zero")
            L = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")

            D_ = tl.sum(dO * O, axis=1)

            S = tl.dot(Q, tl.trans(K)) * scale
            if IS_CAUSAL:
                if K_end - 1 <= Q_start:
                    pass
                else:
                    offset_Q = Q_start + tl.arange(0, Q_TILE_SIZE)
                    offset_K = K_start + tl.arange(0, K_TILE_SIZE)
                    S = tl.where(offset_Q[:,None] >= offset_K[None,:], S, -1.0e6)

            P = tl.exp(S - L[:, None])

            dv += tl.dot(tl.trans(P), dO)

            dP = tl.dot(dO, tl.trans(V))
            dS = P * (dP - D_[:, None]) * scale

            dk += tl.dot(tl.trans(dS), Q)

        Q_block_ptr = Q_block_ptr.advance((Q_TILE_SIZE, 0))
        O_block_ptr = O_block_ptr.advance((Q_TILE_SIZE, 0))
        DO_block_ptr = DO_block_ptr.advance((Q_TILE_SIZE, 0))
        L_block_ptr = L_block_ptr.advance((Q_TILE_SIZE,))

    tl.store(DK_block_ptr, dk.to(DK_ptr.type.element_ty), boundary_check=(0, 1))
    tl.store(DV_block_ptr, dv.to(DV_ptr.type.element_ty), boundary_check=(0, 1))


class FlashAttn_Triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False):
        _device, _dtype = Q.device, Q.dtype
        batch, N_q, dim = Q.shape
        _, N_k, _ = K.shape

        B_q, B_k = 32, 32
        ctx.B_q, ctx.B_k = B_q, B_k
    
        O = torch.empty((batch, N_q, dim), device=_device, dtype=torch.float32)
        L = torch.empty((batch, N_q), device=_device, dtype=torch.float32)

        grid = (triton.cdiv(N_q, B_q), batch)

        # torch.rsqrt(D)返回tensor,在triton kernel中会变成 pointer<fp32>，所以就出现 pointer × tensor 报错
        flash_fwd_kernel[grid](
            Q_ptr=Q, K_ptr=K, V_ptr=V,
            O_ptr=O, L_ptr=L,
            stride_qb=Q.stride(0), stride_qq=Q.stride(1), stride_qd=Q.stride(2),
            stride_kb=K.stride(0), stride_kk=K.stride(1), stride_kd=K.stride(2),
            stride_vb=V.stride(0), stride_vk=V.stride(1), stride_vd=V.stride(2),
            stride_ob=O.stride(0), stride_oq=O.stride(1), stride_od=O.stride(2),
            stride_lb=L.stride(0), stride_lq=L.stride(1),
            N_QUERIES=N_q, N_KEYS=N_k,
            scale=1.0 / math.sqrt(dim),
            D=dim,
            Q_TILE_SIZE=B_q,
            K_TILE_SIZE=B_k,
            is_causal=is_causal,
        )

        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal

        return O
    

    @staticmethod
    def backward(ctx, dO):
        L, Q, K, V, O = ctx.saved_tensors
        B_q, B_k = ctx.B_q, ctx.B_k

        _device, _dtype = Q.device, Q.dtype
        batch, N_q, dim = Q.shape
        _, N_k, _ = K.shape

        # L 和 O不需要重新创建，复制也要看好了啊
        dQ = torch.empty((batch, N_q, dim), device=_device, dtype=_dtype)
        dK = torch.empty((batch, N_k, dim), device=_device, dtype=_dtype)
        dV = torch.empty((batch, N_k, dim), device=_device, dtype=_dtype)

        grid = (triton.cdiv(N_q, B_q), batch)
        flash_bwd_dq_kernel[grid](
            Q_ptr=Q, K_ptr=K, V_ptr=V,
            O_ptr=O, L_ptr=L,
            DO_ptr=dO, DQ_ptr=dQ,
            stride_qb=Q.stride(0), stride_qq=Q.stride(1), stride_qd=Q.stride(2),
            stride_kb=K.stride(0), stride_kk=K.stride(1), stride_kd=K.stride(2),
            stride_vb=V.stride(0), stride_vk=V.stride(1), stride_vd=V.stride(2),
            stride_ob=O.stride(0), stride_oq=O.stride(1), stride_od=O.stride(2),
            stride_lb=L.stride(0), stride_lq=L.stride(1),
            stride_dob=dO.stride(0), stride_doq=dO.stride(1), stride_dod=dO.stride(2),
            stride_dqb=dQ.stride(0), stride_dqq=dQ.stride(1), stride_dqd=dQ.stride(2),
            N_QUERIES=N_q, N_KEYS=N_k,
            scale=1.0 / math.sqrt(dim),
            D=dim,
            Q_TILE_SIZE=B_q,
            K_TILE_SIZE=B_k,
            IS_CAUSAL=ctx.is_causal,
        )

        grid = (triton.cdiv(N_k, B_k), batch)
        flash_bwd_dkv_kernel[grid](
            Q_ptr=Q, K_ptr=K, V_ptr=V,
            O_ptr=O, L_ptr=L,
            DO_ptr=dO, DK_ptr=dK, DV_ptr=dV,
            stride_qb=Q.stride(0), stride_qq=Q.stride(1), stride_qd=Q.stride(2),
            stride_kb=K.stride(0), stride_kk=K.stride(1), stride_kd=K.stride(2),
            stride_vb=V.stride(0), stride_vk=V.stride(1), stride_vd=V.stride(2),
            stride_ob=O.stride(0), stride_oq=O.stride(1), stride_od=O.stride(2),
            stride_lb=L.stride(0), stride_lq=L.stride(1),
            stride_dob=dO.stride(0), stride_doq=dO.stride(1), stride_dod=dO.stride(2),
            stride_dkb=dK.stride(0), stride_dkk=dK.stride(1), stride_dkd=dK.stride(2),
            stride_dvb=dV.stride(0), stride_dvk=dV.stride(1), stride_dvd=dV.stride(2),
            N_QUERIES=N_q, N_KEYS=N_k,
            scale=1.0 / math.sqrt(dim),
            D=dim,
            Q_TILE_SIZE=B_q,
            K_TILE_SIZE=B_k,
            IS_CAUSAL=ctx.is_causal,
        )

        return dQ.to(_dtype), dK.to(_dtype), dV.to(_dtype), None