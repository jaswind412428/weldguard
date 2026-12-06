"""Run the V9 trainer with independent SDPA calls for packed MoonViT images."""

import os

import torch
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn.functional import scaled_dot_product_attention


def imagewise_sdpa(q, k, v, q_cu_seqlens=None, k_cu_seqlens=None):
    if q_cu_seqlens is None or q_cu_seqlens is not k_cu_seqlens:
        from eaglevl.model.moon_vit.modeling_vit import sdpa_attention

        return sdpa_attention(q, k, v, q_cu_seqlens, k_cu_seqlens)

    # MoonViT's packed mask only allows patches from the same image to attend.
    # Splitting that computation avoids allocating a square over all images.
    boundaries = q_cu_seqlens.tolist()
    query, key, value = (tensor.transpose(0, 1).unsqueeze(0) for tensor in (q, k, v))
    outputs = []
    for start, end in zip(boundaries, boundaries[1:]):
        outputs.append(scaled_dot_product_attention(
            query[:, :, start:end, :],
            key[:, :, start:end, :],
            value[:, :, start:end, :],
            dropout_p=0.0,
        ))
    return torch.cat(outputs, dim=2).squeeze(0).transpose(0, 1).flatten(1)


@record
def main():
    from eaglevl.model.moon_vit import modeling_vit

    if modeling_vit.VL_VISION_ATTENTION_FUNCTIONS.get("sdpa") is not modeling_vit.sdpa_attention:
        raise RuntimeError("V9 expected the NVIDIA MoonViT SDPA implementation")
    modeling_vit.VL_VISION_ATTENTION_FUNCTIONS["sdpa"] = imagewise_sdpa

    if os.environ.get("WELDGUARD_V9_LOC_PILOT") == "1":
        from eaglevl.train.locany_v9_loc_eval_stream import main as train
    else:
        from eaglevl.train.locany_v7_eval_stream import main as train

    print("V9 MoonViT SDPA: independent attention per image", flush=True)
    train()


if __name__ == "__main__":
    main()
