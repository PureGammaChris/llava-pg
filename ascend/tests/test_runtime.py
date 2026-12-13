from __future__ import annotations

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, features

from pg_llava import Generation, LlavaRuntime, RuntimeConfig, Turn
from pg_llava.benchmark import benchmark
from pg_llava.cli import main
from pg_llava.device import DeviceContext, DeviceError, select_device, verify_model_placement
from pg_llava.media import decode_video, read_images


def fake_torch(*, cuda=True, npu=True):
    def accelerator(available):
        return SimpleNamespace(
            is_available=lambda: available, device_count=lambda: 2, set_device=Mock(),
        )

    return SimpleNamespace(
        cuda=accelerator(cuda), npu=accelerator(npu), device=lambda name: name,
        float32="fp32", float16="fp16", bfloat16="bf16", is_tensor=lambda item: isinstance(item, Tensor),
        inference_mode=nullcontext,
    )


class Tensor:
    def __init__(self, name, floating=False, device="cpu"):
        self.name = name
        self.floating = floating
        self.device = device
        self.moves = []
        self.shape = (1, 5)

    def is_floating_point(self):
        return self.floating

    def to(self, **kwargs):
        self.moves.append(kwargs)
        return self


class DeviceTests(unittest.TestCase):
    def test_cuda_is_explicit_and_does_not_import_torch_npu(self):
        torch = fake_torch()
        with patch("pg_llava.device.importlib.import_module", return_value=torch) as imports:
            device = select_device("cuda:1", "bfloat16")
        self.assertEqual((device.device, device.dtype), ("cuda:1", "bf16"))
        torch.cuda.set_device.assert_called_once_with("cuda:1")
        torch.npu.set_device.assert_not_called()
        imports.assert_called_once_with("torch")

    def test_npu_registration_and_device_selection(self):
        torch = fake_torch()
        with patch("pg_llava.device.importlib.import_module", side_effect=(torch, object())) as imports:
            device = select_device("npu:1")
        self.assertEqual((device.device, device.dtype), ("npu:1", "fp16"))
        self.assertEqual([call.args for call in imports.call_args_list], [("torch",), ("torch_npu",)])
        torch.npu.set_device.assert_called_once_with("npu:1")

    def test_unavailable_accelerator_never_falls_back(self):
        torch = fake_torch(cuda=False, npu=False)
        for name in ("npu:0", "cuda:0"):
            with self.subTest(name=name):
                with patch("pg_llava.device.importlib.import_module", return_value=torch):
                    with self.assertRaisesRegex(DeviceError, "unavailable"):
                        select_device(name)
        torch.cuda.set_device.assert_not_called()
        torch.npu.set_device.assert_not_called()

    def test_visible_device_index_and_precision_validation(self):
        for device in ("npu", "npu:-1", "npu:00", "cuda:xx", "cpu:0"):
            with self.subTest(device=device), self.assertRaises(ValueError):
                select_device(device)
        with self.assertRaisesRegex(ValueError, "CPU reference"):
            select_device("cpu", "float16")
        with patch("pg_llava.device.importlib.import_module", return_value=fake_torch()):
            with self.assertRaisesRegex(DeviceError, "out of range"):
                select_device("cuda:2")

    def test_preserves_integral_and_nested_batch_values(self):
        ctx = DeviceContext(fake_torch(), "npu:1", "fp16", "float16", None)
        pixel_values = Tensor("pixels", floating=True)
        token_ids = Tensor("ids")
        size = Tensor("sizes")
        input_batch = {"pixel_values": pixel_values, "input_ids": token_ids, "meta": [("size", size)]}
        self.assertEqual(ctx.place_inputs(input_batch), input_batch)
        self.assertEqual(pixel_values.moves, [{"device": "npu:1", "dtype": "fp16"}])
        self.assertEqual(token_ids.moves, [{"device": "npu:1"}])
        self.assertEqual(size.moves, [{"device": "npu:1"}])

    def test_an_offloaded_buffer_fails_placement(self):
        model = SimpleNamespace(
            named_parameters=lambda: [("text.weight", Tensor("weight", device="npu:0"))],
            named_buffers=lambda: [("vision.positions", Tensor("positions"))],
        )
        ctx = DeviceContext(fake_torch(), "npu:0", "fp16", "float16", None)
        with self.assertRaisesRegex(DeviceError, "vision.positions"):
            verify_model_placement(model, ctx)


class MediaTests(unittest.TestCase):
    def test_normalized_rgb_images_have_request_scoped_lifetime(self):
        with TemporaryDirectory() as temp:
            image = Path(temp) / "mono.png"
            Image.new("L", (2, 2), 8).save(image)
            with read_images([image]) as result:
                self.assertEqual(result[0].mode, "RGB")
                self.assertEqual(result[0].getpixel((0, 0)), (8, 8, 8))
            with self.assertRaises(ValueError):
                result[0].getpixel((0, 0))

    def test_transparent_image_pixels_are_composited_on_white(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rgba = root / "rgba.png"
            grayscale = root / "gray-alpha.png"
            palette = root / "palette.png"
            paths = [rgba, grayscale, palette]
            with Image.new("RGBA", (3, 1)) as image:
                image.putdata([(12, 34, 56, 0), (0, 0, 0, 128), (0, 0, 0, 255)])
                image.save(rgba)
                if features.check("webp"):
                    webp = root / "rgba.webp"
                    image.save(webp, lossless=True)
                    paths.append(webp)
            with Image.new("LA", (3, 1)) as image:
                image.putdata([(12, 0), (0, 128), (0, 255)])
                image.save(grayscale)
            with Image.new("P", (3, 1)) as image:
                image.putpalette([12, 34, 56, 0, 0, 0, 0, 0, 0])
                image.putdata([0, 1, 2])
                image.save(palette, transparency=bytes([0, 128, 255]))

            for path in paths:
                with self.subTest(image=path.name), read_images([path]) as result:
                    self.assertEqual(result[0].mode, "RGB")
                    self.assertEqual([result[0].getpixel((x, 0)) for x in range(3)], [
                        (255, 255, 255), (127, 127, 127), (0, 0, 0),
                    ])

    def test_bad_input_and_pixel_budget_are_rejected(self):
        with TemporaryDirectory() as temp:
            image = Path(temp) / "spoof.png"
            image.write_bytes(b"not a PNG")
            with self.assertRaisesRegex(ValueError, "unable to decode"):
                with read_images([image]):
                    pass
            Image.new("RGB", (2, 2)).save(image)
            with patch("pg_llava.media.MAX_TOTAL_IMAGE_PIXELS", 7):
                with self.assertRaisesRegex(ValueError, "pixel budget"):
                    with read_images([image, image]):
                        pass

    def test_video_rejects_unsupported_formats_before_decoder(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "video.mkv"
            source.touch()
            with self.assertRaisesRegex(ValueError, "local MP4 or MOV"):
                decode_video(source, 4)
            with self.assertRaisesRegex(ValueError, "video_frames"):
                decode_video(source, 100)


class FakeProcessor:
    image_token = "<image>"
    video_token = "<video>"

    def __init__(self):
        self.messages = None
        self.kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return "".join(
            block["text"] if block["type"] == "text" else f"<{block['type']}>"
            for message in messages for block in message["content"]
        )

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return {"input_ids": Tensor("ids")}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.processor = FakeProcessor()
        self.model = SimpleNamespace(config=SimpleNamespace(model_type="llava_onevision"))
        self.context = DeviceContext(fake_torch(), "cpu", "fp32", "float32", None)
        self.runtime = LlavaRuntime(RuntimeConfig("example"), self.context, self.model, self.processor, {})

    def test_onevision_groups_multi_turn_media_in_order(self):
        with TemporaryDirectory() as temp:
            red, blue = (Path(temp) / name for name in ("a.png", "b.png"))
            Image.new("RGB", (2, 2), "red").save(red)
            Image.new("RGB", (3, 3), "blue").save(blue)
            original = FakeProcessor.__call__

            def inspect(processor, **kwargs):
                self.assertEqual(len(kwargs["images"]), 1)
                self.assertEqual([im.size for im in kwargs["images"][0]], [(2, 2), (3, 3)])
                return original(processor, **kwargs)

            with patch.object(FakeProcessor, "__call__", inspect):
                self.runtime._prepare(
                    [Turn("user", "Describe", (red,)), Turn("assistant", "Square"), Turn("user", "Compare", (blue,))],
                    8,
                )
        self.assertEqual([message["role"] for message in self.processor.messages], ["user", "assistant", "user"])
        self.assertEqual(self.processor.kwargs["text"], "<image>DescribeSquare<image>Compare")
        self.assertFalse(self.processor.kwargs["add_special_tokens"])

    def test_rejects_media_and_chat_schema_mismatches(self):
        cases = [
            ([], "1–15 turns"),
            ([Turn("assistant", "wrong first role")], "roles must alternate"),
            ([Turn("user", "literal <image> placeholder")], "reserved"),
            ([Turn("user", "prompt", ["picture"]), Turn("assistant", "answer", ["bad"]), Turn("user", "now")], "media must belong"),
            ([Turn("user", "mixed", ["image.png"], "video.mp4")], "one video"),
            ([Turn("user", "too many", list("abcde"))], "at most"),
            ([Turn("user", "oversized " * 2000)], "character budget"),
        ]
        for turns, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.runtime._prepare(turns, 8)
        self.runtime.model_type = "llava_next"
        with self.assertRaisesRegex(ValueError, "LLaVA-OneVision"):
            self.runtime._prepare([Turn("user", "describe", video="video.mp4")], 8)

    def test_token_budget_includes_preprocessed_input_and_requested_output(self):
        self.runtime.config = replace(self.runtime.config, max_input_tokens=4)
        with self.assertRaisesRegex(ValueError, "processed prompt has 5 tokens"):
            self.runtime.chat([Turn("user", "test")])
        self.runtime.config = replace(self.runtime.config, max_input_tokens=8)
        self.model.config.text_config = SimpleNamespace(max_position_embeddings=8)
        with self.assertRaisesRegex(ValueError, "model context"):
            self.runtime.chat([Turn("user", "test")], max_new_tokens=4)


class CLITests(unittest.TestCase):
    metadata = {"device": "cpu", "model_type": "llava"}
    result = Generation("answer", "cpu", "llava", 10, 2, 4.0, 25.0, 30.0)

    def test_prints_distribution_version_without_selecting_device(self):
        stdout = StringIO()
        with patch("pg_llava.cli.version", return_value="0.1.0") as installed:
            with patch("pg_llava.cli.select_device") as select:
                with redirect_stdout(stdout), self.assertRaises(SystemExit) as exit_code:
                    main(["--version"])
        self.assertEqual(exit_code.exception.code, 0)
        self.assertEqual(stdout.getvalue(), "pg-llava 0.1.0\n")
        installed.assert_called_once_with("pg-llava-runtime")
        select.assert_not_called()

    def test_json_contract(self):
        runtime = SimpleNamespace(chat=Mock(return_value=self.result), metadata=self.metadata)
        output = StringIO()
        with patch("pg_llava.cli.LlavaRuntime.load", return_value=runtime):
            with redirect_stdout(output):
                rc = main(["infer", "--model", "id", "--device", "cpu", "--image", "a.png", "--prompt", "Prompt"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(output.getvalue())["text"], "answer")
        self.assertEqual(runtime.chat.call_args.args[0], [Turn("user", "Prompt", [Path("a.png")])])

    def test_probe_errors_are_reported_to_stderr(self):
        stderr = StringIO()
        stdout = StringIO()
        with patch("pg_llava.cli.select_device", side_effect=DeviceError("CANN environment unavailable")):
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(["probe", "--device", "npu:0"])
        self.assertEqual(code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("CANN environment unavailable", stderr.getvalue())

    def test_benchmark_treats_warmup_as_excluded_and_keeps_metrics(self):
        mock = Mock(side_effect=[
            replace(self.result, generate_ms=1000), self.result, replace(self.result, generate_ms=50),
        ])
        result = benchmark(mock, warmups=1, runs=2)
        self.assertEqual(mock.call_count, 3)
        self.assertEqual(result["generate_ms"]["median"], 37.5)
        self.assertEqual(result["generate_ms"]["p95"], 50)
        self.assertAlmostEqual(result["output_tokens_per_generate_second"], 4 / 0.075)


if __name__ == "__main__":
    unittest.main()
