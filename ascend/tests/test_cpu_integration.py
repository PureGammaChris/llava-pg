"""Exercise real HF model/processor integration with an offline tiny checkpoint."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from pg_llava import LlavaRuntime, RuntimeConfig
from pg_llava.benchmark import benchmark
from pg_llava.media import decode_video


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "torchvision", "transformers")), "model dependencies not installed",
)
class CPUCheckpointTests(unittest.TestCase):
    def test_tiny_llava_safetensors_and_text_image_generation(self):
        self._exercise_checkpoint("llava")

    def test_tiny_llava_next_safetensors_and_text_image_generation(self):
        self._exercise_checkpoint("llava_next")

    def _exercise_checkpoint(self, family):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import (
            CLIPImageProcessor,
            CLIPVisionConfig,
            LlamaConfig,
            LlavaConfig,
            LlavaForConditionalGeneration,
            LlavaNextConfig,
            LlavaNextForConditionalGeneration,
            LlavaNextImageProcessor,
            LlavaNextProcessor,
            LlavaProcessor,
            PreTrainedTokenizerFast,
        )

        # Deterministic random weights verify tensor shapes, serialized assets and
        # real generation. They do not stand in for a quality benchmark.
        with TemporaryDirectory() as temp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            path = Path(temp)
            text_config = LlamaConfig(
                vocab_size=16, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                pad_token_id=0, bos_token_id=1, eos_token_id=2,
            )
            vision_config = CLIPVisionConfig(
                image_size=8, patch_size=4, hidden_size=16, intermediate_size=24,
                num_hidden_layers=2, num_attention_heads=2,
            )
            grid = [[8, 8], [8, 16], [16, 8], [16, 16]]
            image_size = {"size": {"shortest_edge": 8}, "crop_size": {"height": 8, "width": 8}}
            if family == "llava_next":
                config_class, model_class, processor_class = (
                    LlavaNextConfig, LlavaNextForConditionalGeneration, LlavaNextProcessor,
                )
                image_processor = LlavaNextImageProcessor(image_grid_pinpoints=grid, **image_size)
                config_args = {"image_grid_pinpoints": grid}
            else:
                config_class, model_class, processor_class = (
                    LlavaConfig, LlavaForConditionalGeneration, LlavaProcessor,
                )
                image_processor = CLIPImageProcessor(**image_size)
                config_args = {}
            config = config_class(
                text_config=text_config.to_dict(), vision_config=vision_config.to_dict(),
                image_token_index=3, **config_args,
            )
            model_class(config).save_pretrained(path, safe_serialization=True)

            raw_tokenizer = Tokenizer(WordLevel({
                "[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "<image>": 3, "[UNK]": 4, "describe": 5,
            }, unk_token="[UNK]"))
            raw_tokenizer.pre_tokenizer = WhitespaceSplit()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=raw_tokenizer, pad_token="[PAD]", bos_token="[BOS]",
                eos_token="[EOS]", unk_token="[UNK]", additional_special_tokens=["<image>"],
            )
            processor = processor_class(
                image_processor=image_processor,
                tokenizer=tokenizer, patch_size=4, num_additional_image_tokens=1,
                vision_feature_select_strategy="default",
                chat_template=(
                    "{% for message in messages %}{% for part in message.content %}"
                    "{% if part.type == 'image' %}<image> {% else %}{{ part.text }} {% endif %}"
                    "{% endfor %}{% endfor %}"
                ),
            )
            processor.save_pretrained(path)
            sample = path / "sample.png"
            Image.new("RGB", (8, 8), "#aabbcc").save(sample)

            runtime = LlavaRuntime.load(RuntimeConfig(str(path), device="cpu", offline=True))
            text_only = runtime.generate("describe", max_new_tokens=2)
            multimodal = runtime.generate("describe", images=[sample], max_new_tokens=2)
            self.assertEqual(multimodal.device, "cpu")
            self.assertEqual(multimodal.model_type, family)
            self.assertGreaterEqual(multimodal.input_tokens - text_only.input_tokens, 4)
            self.assertGreaterEqual(multimodal.output_tokens, 1)
            self.assertLessEqual(multimodal.output_tokens, 2)
            self.assertTrue((path / "model.safetensors").is_file())
            if family == "llava":
                profile = benchmark(
                    lambda: runtime.generate("describe", images=[sample], max_new_tokens=2),
                    warmups=1, runs=2,
                )
                self.assertEqual(profile["input_token_counts"], [multimodal.input_tokens] * 2)
                self.assertGreater(profile["generate_ms"]["median"], 0)
                self.assertGreater(profile["output_tokens_per_generate_second"], 0)


@unittest.skipUnless(find_spec("av"), "video dependencies not installed")
class CPUVideoDecodeTests(unittest.TestCase):
    def _write_video(self, path, frames, rotation=0):
        import av

        with av.open(str(path), mode="w") as output:
            stream = output.add_stream("mpeg4", rate=4)
            stream.height, stream.width = frames[0].shape[:2]
            stream.pix_fmt = "yuv420p"
            if rotation:
                stream.set_display_rotation(rotation)
            for frame in frames:
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)

    def test_short_mp4_samples_follow_frame_display_intervals(self):
        import numpy as np

        with TemporaryDirectory() as temp:
            path = Path(temp) / "colors.mp4"
            frames = []
            for index in range(8):
                array = np.zeros((32, 32, 3), dtype=np.uint8)
                array[:, :, 0 if index < 4 else 2] = 255
                frames.append(array)
            self._write_video(path, frames)

            for count, expected in (
                (4, ["red", "red", "blue", "blue"]),
                (5, ["red", "red", "red", "blue", "blue"]),
            ):
                with self.subTest(samples=count):
                    frames = decode_video(path, count)
                    colors = [("red", "green", "blue")[frame[0, 0].argmax()] for frame in frames]
                    self.assertEqual(colors, expected)

    def test_video_samples_respect_display_rotation(self):
        from av.video.stream import VideoStream
        import numpy as np

        if not hasattr(VideoStream, "set_display_rotation"):
            self.skipTest("writing rotation fixtures requires PyAV 17.1 or newer")

        frame = np.zeros((16, 32, 3), dtype=np.uint8)
        frame[:8, :16, 0] = 255
        frame[:8, 16:, 1] = 255
        frame[8:, :16, 2] = 255
        frame[8:, 16:, :] = 255
        source = [frame, frame[::-1].copy()]
        with TemporaryDirectory() as temp:
            base = Path(temp) / "base.mp4"
            self._write_video(base, source)
            reference = decode_video(base, 4)
            self.assertEqual(reference[0].shape, (16, 32, 3))

            for extension in ("mov", "mp4"):
                for degrees in (0, 90, 180, 270):
                    with self.subTest(extension=extension, degrees=degrees):
                        path = Path(temp) / f"rotate-{degrees}.{extension}"
                        self._write_video(path, source, rotation=degrees)
                        for sample, original in zip(decode_video(path, 4), reference, strict=True):
                            self.assertTrue(sample.flags.c_contiguous)
                            np.testing.assert_array_equal(sample, np.rot90(original, degrees // 90))
