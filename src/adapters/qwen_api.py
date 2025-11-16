# -*- coding: utf-8 -*-
"""
qwen_api.py —— 通义千问 Qwen 多模态模型适配器（Qwen2.5-VL-7B / Qwen2.5-VL-72B）

依赖：
    pip install openai pillow

使用阿里云“OpenAI 兼容”模式：
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key  = DASHSCOPE_API_KEY 或 params.api_key

YAML 示例：
  models:
    - name: "Qwen2.5-VL-7B"
      adapter: "qwen_api"
      params:
        api_key: "YOUR_DASHSCOPE_API_KEY"
        model: "qwen2.5-vl-7b-instruct"
"""

from __future__ import annotations

import base64
import io
import os
from typing import Any, Dict, List, Optional

from PIL import Image

from .base import VLModel

from openai import OpenAI  # type: ignore


def _image_to_data_url(image: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/" + fmt.lower()
    return f"data:{mime};base64,{b64}"


class QwenApiModel(VLModel):
    """
    Qwen 多模态模型的 API 适配器（通过阿里云百炼 OpenAI 兼容接口）。
    """

    def __init__(
        self,
        name: str,
        api_key: Optional[str] = None,
        model: str = "qwen2.5-vl-7b-instruct",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature: float = 0.0,
        top_p: float = 0.9,
        max_tokens: int = 256,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, model=model, **kwargs)

        # DASHSCOPE_API_KEY
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY 未设置，且未在 params.api_key 中提供。")

        self.model = model
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)

        self.client = OpenAI(api_key=self.api_key, base_url=base_url)

    def predict(self, image: Optional[Image.Image], prompt: str) -> str:
        content: List[Dict[str, Any]] = []
        if image is not None:
            url = _image_to_data_url(image, fmt="JPEG")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": url},
                }
            )
        if prompt:
            content.append({"type": "text", "text": prompt})

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": content,
                }
            ],
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )

        try:
            return resp.choices[0].message.content.strip()
        except Exception:
            return str(resp)


def create_model(name: str, **params: Any) -> VLModel:
    return QwenApiModel(name=name, **params)
