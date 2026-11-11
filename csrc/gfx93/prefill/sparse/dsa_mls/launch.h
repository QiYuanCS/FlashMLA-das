// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

#include "legacy/include/flash.h"
#include "kernels.h"

namespace gfx93::fwd::dsa_mls {

static constexpr uint32_t kDsaMlsH64SmemBytes = 21 * 1024;

template<
    typename Kernel_traits,
    bool Is_dropout,
    bool IsEvenMNConst,
    bool Is_MTP,
    bool Is_causal,
    bool Has_extra,
    bool DecodeCLoad>
static inline void launch_dsa_decode_one_split(Flash_fwd_mla_params_dsa& params,
                                               dim3 dimGrid,
                                               dim3 dimBlock,
                                               hipStream_t stream) {
    // Use the guarded direct splitkv implementation for one-split decode so
    // small topk cases share the same index bounds handling as split decode.
    flash::flash_mla_dsa_decode_h64_splitkv_direct_kernel<
        Kernel_traits, true, Is_dropout, false, Is_causal,
        IsEvenMNConst, true, false, Is_MTP, 0, DecodeCLoad, Has_extra, Flash_fwd_mla_params_dsa>
        <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
}

template<
    typename Kernel_traits,
    bool Is_dropout,
    bool IsEvenMNConst,
    bool Is_MTP,
    bool Is_causal,
    bool Has_extra,
    bool DecodeCLoad>
static inline void launch_dsa_decode_splitkv(Flash_fwd_mla_params_dsa& params,
                                             dim3 dimGrid,
                                             dim3 dimBlock,
                                             hipStream_t stream) {
    if (params.splitkv_use_meta_dispatch) {
        flash::flash_mla_dsa_decode_h64_splitkv_meta_kernel<
            Kernel_traits, true, Is_dropout, false, Is_causal,
            IsEvenMNConst, true, false, Is_MTP, 0, DecodeCLoad, Has_extra, Flash_fwd_mla_params_dsa>
            <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
    } else {
        flash::flash_mla_dsa_decode_h64_splitkv_kernel<
            Kernel_traits, true, Is_dropout, false, Is_causal,
            IsEvenMNConst, true, false, Is_MTP, 0, DecodeCLoad, Has_extra, Flash_fwd_mla_params_dsa>
            <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
    }
}

template<
    typename Kernel_traits,
    int Headdim,
    int HeaddimV,
    bool Is_dropout,
    bool IsEvenMNConst,
    bool Is_MTP,
    bool Is_causal>
static inline void launch_dsa_prefill(Flash_fwd_mla_params_dsa& params,
                                      dim3 dimGrid,
                                      dim3 dimBlock,
                                      hipStream_t stream) {
    if (params.topk == 2048) {
        constexpr bool CanUseFastTopk2048 = Headdim == 576 && HeaddimV == 512;
        const bool has_topk_length = params.topk_length != nullptr;
        const bool has_attn_sink = params.attn_sink != nullptr;

        // Production SOTA (should_run only admits length==nullptr for D576+2048):
        //   unguarded topk2048_fast.
        // force_index_guard / length: debug or FORCE_DSA_MLS only — not default.
        // attn_sink → topk1024.
        if constexpr (CanUseFastTopk2048) {
            if (has_attn_sink) {
                flash::flash_mla_dsa_prefill_h64_topk1024_kernel<
                    Kernel_traits, true, Is_dropout, false, Is_causal,
                    IsEvenMNConst, true, false, Is_MTP, 0, Flash_fwd_mla_params_dsa>
                    <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
            } else if (params.force_index_guard || params.seqlen_k < params.topk) {
                // Debug matguard / short-KV only.
                flash::flash_mla_dsa_prefill_h64_topk2048_fast_kernel<
                    Kernel_traits, true, Is_dropout, false, Is_causal,
                    IsEvenMNConst, true, false, Is_MTP, 0, true, false, Flash_fwd_mla_params_dsa>
                    <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
            } else if (has_topk_length) {
                // Unreachable under default should_run; keep for FORCE_DSA_MLS.
                flash::flash_mla_dsa_prefill_h64_topk1024_kernel<
                    Kernel_traits, true, Is_dropout, false, Is_causal,
                    IsEvenMNConst, true, false, Is_MTP, 0, Flash_fwd_mla_params_dsa>
                    <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
            } else {
                flash::flash_mla_dsa_prefill_h64_topk2048_fast_kernel<
                    Kernel_traits, true, Is_dropout, false, Is_causal,
                    IsEvenMNConst, true, false, Is_MTP, 0, false, false, Flash_fwd_mla_params_dsa>
                    <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
            }
        } else if (has_topk_length || has_attn_sink) {
            flash::flash_mla_dsa_prefill_h64_topk1024_kernel<
                Kernel_traits, true, Is_dropout, false, Is_causal,
                IsEvenMNConst, true, false, Is_MTP, 0, Flash_fwd_mla_params_dsa>
                <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
        } else {
            flash::flash_mla_dsa_prefill_h64_kernel<
                Kernel_traits, true, Is_dropout, false, Is_causal,
                IsEvenMNConst, true, false, Is_MTP, 0, Flash_fwd_mla_params_dsa>
                <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
        }
    } else {
        flash::flash_mla_dsa_prefill_h64_topk1024_kernel<
            Kernel_traits, true, Is_dropout, false, Is_causal,
            IsEvenMNConst, true, false, Is_MTP, 0, Flash_fwd_mla_params_dsa>
            <<<dimGrid, dimBlock, kDsaMlsH64SmemBytes, stream>>>(params);
    }
}

}  // namespace gfx93::fwd::dsa_mls
