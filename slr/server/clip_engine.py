from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_SIZE = 224


class ClipEngine:
    def __init__(self, engine_path: Path | str, batch_size: int = 16,
                 device: str = "cuda:0"):
        import tensorrt as trt
        import torch

        self.path = Path(engine_path)
        self.device = torch.device(device)
        self.torch = torch

        trt.init_libnvinfer_plugins(None, "")
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(self.path.read_bytes())
        if engine is None:
            raise ValueError(f"could not deserialize CLIP engine: {self.path}")
        self.engine = engine
        self.context = engine.create_execution_context()

        self.input_name = self.output_name = None
        input_dtype = output_dtype = None
        max_batch = 1
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            dtype = engine.get_tensor_dtype(name)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
                input_dtype = trt.nptype(dtype)
                try:
                    max_batch = int(engine.get_tensor_profile_shape(name, 0)[2][0])
                except Exception:
                    max_batch = batch_size
            else:
                self.output_name = name
                output_dtype = trt.nptype(dtype)
        if self.input_name is None or self.output_name is None:
            raise ValueError("CLIP engine needs one input and one output tensor")

        self.input_dtype = torch.float16 if input_dtype == np.float16 else torch.float32
        self.output_dtype = torch.float16 if output_dtype == np.float16 else torch.float32
        self.batch_size = max(1, min(int(batch_size), max_batch))
        self.mean = torch.tensor(CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=self.device).view(1, 3, 1, 1)
        self.stream = torch.cuda.Stream(device=self.device)
        log.info("CLIP TensorRT engine %s: batch %d (max %d), %s input",
                 self.path.name, self.batch_size, max_batch, self.input_dtype)

    def _preprocess(self, crops: list[np.ndarray]):
        import torch
        import torch.nn.functional as F

        tensors = []
        for crop in crops:
            rgb = np.ascontiguousarray(crop[:, :, ::-1])
            t = torch.from_numpy(rgb).to(self.device, non_blocking=True)
            t = t.permute(2, 0, 1).unsqueeze(0).float()
            t = F.interpolate(t, size=(CLIP_SIZE, CLIP_SIZE), mode="bicubic",
                              align_corners=False, antialias=True)
            tensors.append(t)
        batch = torch.cat(tensors, dim=0).div_(255.0)
        batch = (batch - self.mean) / self.std
        return batch.to(self.input_dtype).contiguous()

    def encode(self, crops: list[np.ndarray]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        if not crops:
            return np.zeros((0, 1), dtype=np.float32)
        out: list[np.ndarray] = []
        for start in range(0, len(crops), self.batch_size):
            chunk = crops[start:start + self.batch_size]
            with torch.cuda.stream(self.stream):
                x = self._preprocess(chunk)
                if not self.context.set_input_shape(self.input_name, tuple(x.shape)):
                    raise ValueError(f"CLIP engine rejected batch shape {tuple(x.shape)}")
                shape = tuple(self.context.get_tensor_shape(self.output_name))
                y = torch.empty(shape, dtype=self.output_dtype, device=self.device)
                self.context.set_tensor_address(self.input_name, x.data_ptr())
                self.context.set_tensor_address(self.output_name, y.data_ptr())
                if not self.context.execute_async_v3(self.stream.cuda_stream):
                    raise RuntimeError("CLIP TensorRT execution failed")
                result = F.normalize(y.float(), dim=-1).cpu().numpy()
            out.append(result)
        return np.concatenate(out, axis=0) if out else np.zeros((0, 1), dtype=np.float32)
