#!/usr/bin/env python3

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class _VisionTower:
    """Wrap a HuggingFace CLIP model so ONNX sees one tensor in, one tensor out."""

    def __new__(cls, clip_model):
        import torch
        from torch import nn

        class VisionTower(nn.Module):
            def __init__(self):
                super().__init__()
                self.vision_model = clip_model.vision_model
                self.visual_projection = clip_model.visual_projection

            def forward(self, pixel_values):
                pooled = self.vision_model(pixel_values=pixel_values).pooler_output
                return self.visual_projection(pooled)

        return VisionTower()


def _load_clip(model_name: str):
    """Load CLIP from a local folder (offline) or from the Hub/cache (first-time setup)."""
    from transformers import CLIPModel

    return CLIPModel.from_pretrained(
        model_name, local_files_only=Path(model_name).expanduser().is_dir())


def export_onnx(model_name: str, onnx_path: Path, max_batch: int) -> None:
    """Write the vision tower to ONNX with a dynamic batch dimension."""
    import torch

    print(f"Loading {model_name} ...", flush=True)
    clip = _load_clip(model_name).eval().float()
    tower = _VisionTower(clip)
    dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    kwargs = dict(
        input_names=["pixel_values"],
        output_names=["image_features"],
        dynamic_axes={"pixel_values": {0: "batch"}, "image_features": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(tower, dummy, str(onnx_path), dynamo=False, **kwargs)
    except TypeError:
        # Older torch versions do not know the ``dynamo`` keyword.
        torch.onnx.export(tower, dummy, str(onnx_path), **kwargs)
    print(f"Wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Sanity check the graph names: the runtime and the builder both use them.
    import onnx
    graph = onnx.load(str(onnx_path)).graph
    print("ONNX inputs: ", [i.name for i in graph.input])
    print("ONNX outputs:", [o.name for o in graph.output])


def convert_to_fp16(onnx_path: Path) -> None:
    import onnx
    try:
        from onnxconverter_common import float16
    except ImportError as e:
        raise SystemExit(
            "missing onnxconverter-common; run: pip install onnx onnxconverter-common"
        ) from e

    model = onnx.load(str(onnx_path))
    # Keep the graph's inputs/outputs FP32 and insert explicit Cast nodes around the FP16
    # body. TensorRT 11 strictly checks conv input/kernel types, so a half-converted graph
    # with an FP32 input fails to parse.
    try:
        model = float16.convert_float_to_float16(model, keep_io_types=True)
    except Exception as e:  # some ops have no FP16 kernel; keep them FP32
        print(f"FP16 conversion issue ({e}); converting with FP32 fallbacks", flush=True)
        model = float16.convert_float_to_float16(model, keep_io_types=True,
                                                 op_block_list=["LayerNormalization"])
    onnx.save(model, str(onnx_path))
    print(f"Converted ONNX to FP16 ({onnx_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    add_input_cast(onnx_path)


def add_input_cast(onnx_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(onnx_path))
    graph = model.graph
    input_name = graph.input[0].name
    cast_name = f"{input_name}_fp16"
    cast = helper.make_node("Cast", [input_name], [cast_name],
                            to=TensorProto.FLOAT16, name=f"{input_name}_to_fp16")
    graph.node.insert(0, cast)
    for node in graph.node:
        if node.name == cast.name:
            continue
        # Cast-to-FLOAT nodes belong to the Shape branch; leave those on the FP32 input.
        if node.op_type == "Cast" and any(a.name == "to" and a.i == TensorProto.FLOAT
                                          for a in node.attribute):
            continue
        for i, name in enumerate(node.input):
            if name == input_name:
                node.input[i] = cast_name
    onnx.save(model, str(onnx_path))
    print(f"Added FP16 input cast ({cast_name})", flush=True)


def build_engine(onnx_path: Path, engine_path: Path, batch: int, max_batch: int,
                 workspace_gb: float, fp32: bool) -> None:
    """Build and serialize the TensorRT engine."""
    import tensorrt as trt

    trt.init_libnvinfer_plugins(None, "")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    # TensorRT 10/11 only support explicit-batch networks and removed the flag; older
    # versions need it. Passing 0 is correct on the new API.
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        for i in range(parser.num_errors):
            print("TensorRT parser error:", parser.get_error(i))
        raise SystemExit("could not parse the ONNX model")
    print(f"ONNX parsed: {network.num_layers} layers", flush=True)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if fp32:
        print("Building an FP32 engine", flush=True)
    else:
        print("Building an FP16 engine (the ONNX graph was converted)", flush=True)

    profile = builder.create_optimization_profile()
    profile.set_shape("pixel_values", (1, 3, 224, 224), (batch, 3, 224, 224),
                      (max_batch, 3, 224, 224))
    config.add_optimization_profile(profile)

    print("Building the engine (this takes a minute or two) ...", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("TensorRT returned no engine; see the log above")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    print(f"Wrote {engine_path} ({engine_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def verify(engine_path: Path, model_name: str) -> float:
    """Run the engine and PyTorch on the same batch; return the cosine similarity."""
    import tensorrt as trt
    import torch
    import torch.nn.functional as F

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context = engine.create_execution_context()

    input_name = output_name = None
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            input_name = name
        else:
            output_name = name
    if input_name is None or output_name is None:
        raise SystemExit("engine has no clear input/output tensor")

    torch.manual_seed(0)
    in_dtype = (torch.float16 if trt.nptype(engine.get_tensor_dtype(input_name)) == np.float16
                else torch.float32)
    out_dtype = (torch.float16 if trt.nptype(engine.get_tensor_dtype(output_name)) == np.float16
                 else torch.float32)
    x = (torch.rand(2, 3, 224, 224, device="cuda", dtype=torch.float32) * 2 - 1).to(in_dtype)
    context.set_input_shape(input_name, tuple(x.shape))
    output_shape = tuple(context.get_tensor_shape(output_name))
    out = torch.empty(output_shape, device="cuda", dtype=out_dtype)
    context.set_tensor_address(input_name, x.data_ptr())
    context.set_tensor_address(output_name, out.data_ptr())
    stream = torch.cuda.current_stream()
    if not context.execute_async_v3(stream.cuda_stream):
        raise SystemExit("engine execution failed")
    stream.synchronize()
    got = F.normalize(out.float(), dim=-1)

    clip = _load_clip(model_name).to("cuda").eval()
    with torch.no_grad():
        feat = clip.get_image_features(pixel_values=x.float())
        if hasattr(feat, "pooler_output"):
            feat = feat.pooler_output
        want = F.normalize(feat, dim=-1)
    similarity = float((got * want).sum(dim=-1).mean().item())
    print(f"Cosine similarity vs PyTorch: {similarity:.6f}")
    return similarity


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="openai/clip-vit-base-patch16")
    parser.add_argument("--out", default="models/tensorrt/clip_vit_b16_fp16.engine")
    parser.add_argument("--batch", type=int, default=16, help="optimisation batch size")
    parser.add_argument("--max-batch", type=int, default=32,
                        help="largest batch the engine accepts")
    parser.add_argument("--workspace", type=float, default=4.0, help="workspace in GiB")
    parser.add_argument("--fp32", action="store_true", help="build FP32 instead of FP16")
    parser.add_argument("--keep-onnx", default=None,
                        help="also keep the ONNX file at this path")
    args = parser.parse_args()

    out = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)

    def build(onnx_path: Path) -> int:
        export_onnx(args.model, onnx_path, args.max_batch)
        if not args.fp32:
            convert_to_fp16(onnx_path)
        build_engine(onnx_path, out, args.batch, args.max_batch, args.workspace, args.fp32)
        score = verify(out, args.model)
        if score < 0.99:
            print("WARNING: the engine and PyTorch disagree; do not ship this engine")
            return 1
        print("Engine verified. Set model.fast_clip_engine to this path.")
        return 0

    if args.keep_onnx:
        return build(Path(args.keep_onnx))
    # A 345 MB ONNX file should not stay in /tmp after the engine exists.
    with tempfile.TemporaryDirectory(prefix="clip_onnx_") as tmp:
        return build(Path(tmp) / "clip_vision.onnx")


if __name__ == "__main__":
    raise SystemExit(main())
