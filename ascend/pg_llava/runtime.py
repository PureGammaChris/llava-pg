"""Hugging Face LLaVA inference with explicit single-device placement."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

from .device import DeviceContext, probe_device, select_device, verify_model_placement
from .media import MAX_VIDEO_FRAMES, decode_video, read_images

_MODEL_CLASSES = {
    "llava": "LlavaForConditionalGeneration",
    "llava_next": "LlavaNextForConditionalGeneration",
    "llava_onevision": "LlavaOnevisionForConditionalGeneration",
}
_MAX_TURNS = 15
_MAX_TEXT_CHARS = 16_384
_MAX_IMAGES = 4


@dataclass(frozen=True)
class RuntimeConfig:
    model: str
    device: str = "npu:0"
    precision: str = "auto"
    revision: str | None = None
    offline: bool = False
    attention: str = "eager"
    max_input_tokens: int = 8192

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a local checkpoint directory or Hugging Face model ID")
        if self.attention not in {"eager", "sdpa"}:
            raise ValueError("attention must be eager or sdpa")
        if type(self.max_input_tokens) is not int or not 1 <= self.max_input_tokens <= 32768:
            raise ValueError("max_input_tokens must be between 1 and 32768")


@dataclass(frozen=True)
class Turn:
    role: str
    text: str
    images: Sequence[str | Path] = ()
    video: str | Path | None = None


@dataclass(frozen=True)
class Generation:
    text: str
    device: str
    model_type: str
    input_tokens: int
    output_tokens: int
    preprocess_ms: float
    generate_ms: float
    end_to_end_ms: float


class LlavaRuntime:
    """An eager/SDPA runtime for one model, one device, and serial requests."""

    def __init__(
        self, config: RuntimeConfig, context: DeviceContext, model: Any, processor: Any,
        metadata: dict[str, Any],
    ) -> None:
        self.config = config
        self.context = context
        self.model = model
        self.processor = processor
        self.model_type = model.config.model_type
        self.metadata = metadata

    @classmethod
    def load(cls, config: RuntimeConfig) -> LlavaRuntime:
        device = select_device(config.device, config.precision)
        metadata = probe_device(device)
        try:
            import transformers
        except ImportError as exc:
            raise RuntimeError("install the package's model extra before loading a checkpoint") from exc

        args: dict[str, Any] = {
            "trust_remote_code": False,
            "local_files_only": config.offline,
        }
        if config.revision is not None:
            args["revision"] = config.revision
        model_config = transformers.AutoConfig.from_pretrained(config.model, **args)
        if model_config.model_type not in _MODEL_CLASSES:
            supported = ", ".join(_MODEL_CLASSES)
            raise ValueError(f"unsupported model_type {model_config.model_type!r}; expected {supported}")
        if getattr(model_config, "quantization_config", None) is not None:
            raise ValueError("this runtime expects unquantized safetensors weights")

        # Resolve a Hub revision once so config, processor and model use the same snapshot.
        resolved_revision = getattr(model_config, "_commit_hash", None)
        if resolved_revision:
            args["revision"] = resolved_revision
        model_cls = getattr(transformers, _MODEL_CLASSES[model_config.model_type])
        processor = transformers.AutoProcessor.from_pretrained(config.model, **args)
        if not getattr(processor, "chat_template", None):
            raise ValueError("checkpoint must supply its Hugging Face multimodal chat template")
        model = model_cls.from_pretrained(
            config.model,
            config=model_config,
            dtype=device.dtype,
            attn_implementation=config.attention,
            use_safetensors=True,
            **args,
        ).to(device.device).eval()
        verify_model_placement(model, device)
        device.synchronize()
        return cls(config, device, model, processor, {
            **metadata,
            "checkpoint": config.model,
            "revision": resolved_revision or config.revision,
            "model_type": model_config.model_type,
            "attention": config.attention,
        })

    def generate(
        self,
        prompt: str,
        *,
        images: Sequence[str | Path] = (),
        video: str | Path | None = None,
        video_frames: int = 8,
        max_new_tokens: int = 64,
    ) -> Generation:
        return self.chat(
            [Turn(role="user", text=prompt, images=images, video=video)],
            video_frames=video_frames, max_new_tokens=max_new_tokens,
        )

    def _prepare(self, turns: Sequence[Turn], video_frames: int) -> dict[str, Any]:
        if not 1 <= len(turns) <= _MAX_TURNS or len(turns) % 2 == 0:
            raise ValueError("conversation must have 1–15 turns and end with a user turn")
        if type(video_frames) is not int or not 1 <= video_frames <= MAX_VIDEO_FRAMES:
            raise ValueError(f"video_frames must be between 1 and {MAX_VIDEO_FRAMES}")

        image_paths: list[str | Path] = []
        video_paths: list[str | Path] = []
        messages = []
        total_chars = 0
        image_token = getattr(self.processor, "image_token", "<image>")
        video_token = getattr(self.processor, "video_token", "<video>")
        reserved = (image_token, video_token, "<placeholder>")
        for index, turn in enumerate(turns):
            role = "user" if index % 2 == 0 else "assistant"
            if turn.role != role:
                raise ValueError("conversation roles must alternate user, assistant, user")
            if not isinstance(turn.text, str) or not turn.text.strip():
                raise ValueError("turn text must be a non-empty string")
            total_chars += len(turn.text)
            if total_chars > _MAX_TEXT_CHARS:
                raise ValueError("conversation exceeds the text character budget")
            if any(token and token in turn.text for token in reserved):
                raise ValueError("turn text contains a reserved multimodal placeholder")
            if isinstance(turn.images, (str, bytes)):
                raise ValueError("images must be a sequence of local paths")
            if role == "assistant" and (turn.images or turn.video is not None):
                raise ValueError("media must belong to user turns")
            if len(image_paths) + len(turn.images) > _MAX_IMAGES:
                raise ValueError(f"at most {_MAX_IMAGES} images are allowed")
            content = [{"type": "image"} for _ in turn.images]
            image_paths.extend(turn.images)
            if turn.video is not None:
                content.append({"type": "video"})
                video_paths.append(turn.video)
            content.append({"type": "text", "text": turn.text})
            messages.append({"role": role, "content": content})

        if self.model_type != "llava_onevision" and (len(image_paths) > 1 or video_paths):
            raise ValueError("multiple images and video require a LLaVA-OneVision checkpoint")
        if len(video_paths) > 1 or (image_paths and video_paths):
            raise ValueError("use one video clip or up to four still images per conversation")

        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        if prompt.count(image_token) != len(image_paths):
            raise ValueError("checkpoint chat template produced an incorrect image-placeholder count")
        if prompt.count(video_token) != len(video_paths):
            raise ValueError("checkpoint chat template produced an incorrect video-placeholder count")

        with read_images(image_paths) as images:
            media: dict[str, Any] = {}
            if images:
                # OneVision groups all images in this single conversation. Its processor
                # then uses the correct multi-image vision token budget.
                media["images"] = [images] if self.model_type == "llava_onevision" else images
            if video_paths:
                import numpy as np
                media["videos"] = [np.stack(decode_video(video_paths[0], video_frames))]

            return dict(self.processor(
                text=prompt,
                return_tensors="pt",
                add_special_tokens=False,
                return_token_type_ids=False,
                **media,
            ))

    def chat(
        self, turns: Sequence[Turn], *, video_frames: int = 8, max_new_tokens: int = 64,
    ) -> Generation:
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
            raise ValueError("max_new_tokens must be between 1 and 512")
        start = perf_counter()
        inputs = self._prepare(turns, video_frames)
        input_tokens = int(inputs["input_ids"].shape[-1])
        if input_tokens < 1 or input_tokens > self.config.max_input_tokens:
            raise ValueError(f"processed prompt has {input_tokens} tokens; check max_input_tokens")
        text_config = getattr(self.model.config, "text_config", None)
        context_limit = getattr(text_config, "max_position_embeddings", None)
        if isinstance(context_limit, int) and input_tokens + max_new_tokens > context_limit:
            raise ValueError(f"prompt and generated token budget exceed the model context ({context_limit})")
        inputs = self.context.place_inputs(inputs)
        self.context.synchronize()
        preprocessed = perf_counter()

        with self.context.torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                return_dict_in_generate=False, use_cache=True,
            )
            self.context.synchronize()
        generated = perf_counter()

        if output.device != self.context.device:
            raise RuntimeError(f"generated token IDs unexpectedly reside on {output.device}")
        new_ids = output[0, input_tokens:]
        text = self.processor.decode(new_ids.cpu().tolist(), skip_special_tokens=True)
        return Generation(
            text=text.strip(), device=str(self.context.device), model_type=self.model_type,
            input_tokens=input_tokens, output_tokens=int(new_ids.shape[-1]),
            preprocess_ms=(preprocessed - start) * 1000,
            generate_ms=(generated - preprocessed) * 1000,
            end_to_end_ms=(perf_counter() - start) * 1000,
        )
