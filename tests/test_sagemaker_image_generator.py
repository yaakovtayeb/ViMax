import base64
import json
import tempfile
import unittest
from email.parser import BytesParser
from email.policy import HTTP
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from botocore.exceptions import ClientError
from PIL import Image

from agent_runtime import framing
from agent_runtime.vimax_adapters import _build_image_generator
from tools import ImageGeneratorSageMakerAPI
from tools.image_generator_openrouter_api import ImageGeneratorOpenRouterAPI


def _png_response(size=(16, 9)):
    buffer = BytesIO()
    Image.new("RGB", size, "blue").save(buffer, format="PNG")
    payload = {"data": [{"b64_json": base64.b64encode(buffer.getvalue()).decode("ascii")}]}
    return json.dumps(payload).encode()


def _client_error(code, status, original_status=None):
    response = {"Error": {"Code": code, "Message": code}, "ResponseMetadata": {"HTTPStatusCode": status}}
    if original_status is not None:
        response["OriginalStatusCode"] = original_status
    return ClientError(response, "InvokeEndpoint")


class FakeRuntime:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes) or [_png_response()]
        self.calls = []

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return {"Body": BytesIO(outcome)}


def _multipart(call):
    message = BytesParser(policy=HTTP).parsebytes(f"Content-Type: {call['ContentType']}\r\n\r\n".encode() + call["Body"])
    return {part.get_param("name", header="content-disposition"): part for part in message.iter_parts()}


class SageMakerImageGeneratorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        sleep = patch("asyncio.sleep", return_value=None)
        sleep.start()
        self.addCleanup(sleep.stop)

    def _image(self, name, size):
        path = Path(self.tmp.name) / name
        Image.new("RGBA", size, "red").save(path)
        return str(path)

    async def test_text_to_image_uses_generations_json(self):
        runtime = FakeRuntime()
        progress = []
        generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
        result = await generator.generate_single_image(
            "a beach", [], aspect_ratio="16:9", progress=lambda *event: progress.append(event[0])
        )

        call = runtime.calls[0]
        self.assertEqual(call["EndpointName"], "flux")
        self.assertEqual(call["CustomAttributes"], "route=/v1/images/generations")
        self.assertEqual(call["ContentType"], "application/json")
        body = json.loads(call["Body"])
        self.assertEqual(body["size"], "1280x720")
        self.assertEqual(body["num_inference_steps"], 4)
        self.assertEqual(body["model"], "black-forest-labs/FLUX.2-klein-4B")
        self.assertEqual(progress, ["image_generation", "image_completed"])
        self.assertEqual(result.fmt, "pil")
        path = Path(self.tmp.name) / "out.png"
        result.save(str(path))
        with Image.open(path) as saved:
            self.assertEqual(saved.format, "PNG")

    async def test_size_passes_through_and_default_is_square(self):
        runtime = FakeRuntime()
        generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
        await generator.generate_single_image("a", [], aspect_ratio="16:9", size="1600x900")
        await generator.generate_single_image("a", [])
        self.assertEqual([json.loads(call["Body"])["size"] for call in runtime.calls], ["1600x900", "1024x1024"])

    async def test_one_reference_uses_edits_with_one_image(self):
        runtime = FakeRuntime()
        generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
        await generator.generate_single_image("side view", [self._image("front.png", (64, 96))])

        call = runtime.calls[0]
        self.assertEqual(call["CustomAttributes"], "route=/v1/images/edits")
        parts = _multipart(call)
        self.assertEqual(parts["num_inference_steps"].get_content(), "4")
        self.assertEqual(parts["size"].get_content(), "1024x1024")
        self.assertEqual(sum(name == "image" for name in parts), 1)
        with Image.open(BytesIO(parts["image"].get_content())) as sent:
            self.assertEqual((sent.format, sent.size), ("JPEG", (64, 96)))

    async def test_several_references_are_tiled_into_one_image(self):
        runtime = FakeRuntime()
        generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
        refs = [self._image("a.png", (100, 200)), self._image("b.png", (300, 100))]
        await generator.generate_single_image("two people", refs, aspect_ratio="16:9", size="1600x900")

        parts = _multipart(runtime.calls[0])
        self.assertEqual(runtime.calls[0]["CustomAttributes"], "route=/v1/images/edits")
        with Image.open(BytesIO(parts["image"].get_content())) as sent:
            self.assertEqual(sent.size, (350, 100))

    async def test_tiled_reference_is_capped_at_2048(self):
        runtime = FakeRuntime()
        generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
        refs = [self._image("a.png", (1600, 1000)), self._image("b.png", (1600, 1000))]
        await generator.generate_single_image("two people", refs)
        with Image.open(BytesIO(_multipart(runtime.calls[0])["image"].get_content())) as sent:
            self.assertEqual(sent.size, (2048, 640))

    async def test_reference_exif_orientation_is_applied(self):
        path = Path(self.tmp.name) / "phone.jpg"
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.new("RGB", (80, 40), "red").save(path, exif=exif)
        runtime = FakeRuntime()
        generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
        await generator.generate_single_image("x", [str(path)])
        with Image.open(BytesIO(_multipart(runtime.calls[0])["image"].get_content())) as sent:
            self.assertEqual(sent.size, (40, 80))

    async def test_missing_or_corrupt_reference_raises_value_error(self):
        runtime = FakeRuntime()
        generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
        corrupt = Path(self.tmp.name) / "bad.png"
        corrupt.write_bytes(b"not an image")
        for path in (str(Path(self.tmp.name) / "missing.png"), str(corrupt)):
            with self.assertRaisesRegex(ValueError, "Reference image"):
                await generator.generate_single_image("x", [path])
        self.assertEqual(runtime.calls, [])

    async def test_bad_response_raises_value_error(self):
        for body in (b"not json", b'{"data": []}', b'{"data": [{"b64_json": "!!"}]}'):
            runtime = FakeRuntime(body)
            generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
            with self.assertRaises(ValueError):
                await generator.generate_single_image("x", [])
            self.assertEqual(len(runtime.calls), 1)

    async def test_client_errors_are_not_retried(self):
        for error in (_client_error("ModelError", 424, 400), _client_error("ModelError", 424, 422), _client_error("ValidationError", 400)):
            runtime = FakeRuntime(error)
            generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
            with self.assertRaises(ClientError):
                await generator.generate_single_image("x", [])
            self.assertEqual(len(runtime.calls), 1)

    async def test_model_mismatch_raises_clear_value_error(self):
        error = ClientError({"Error": {"Code": "ModelError", "Message": "Model mismatch: request specifies 'openai/gpt-image-2'"}, "OriginalStatusCode": 400}, "InvokeEndpoint")
        runtime = FakeRuntime(error)
        generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", model="openai/gpt-image-2", runtime_client=runtime)
        with self.assertRaisesRegex(ValueError, "VIMAX_IMAGE_MODEL"):
            await generator.generate_single_image("x", [])
        self.assertEqual(len(runtime.calls), 1)

    async def test_throttling_and_5xx_are_retried(self):
        retryable = [
            _client_error("ThrottlingException", 400),
            _client_error("ModelNotReadyException", 429),
            _client_error("ModelError", 424, 503),
            _client_error("ServiceUnavailable", 503),
        ]
        for first, second in zip(retryable[::2], retryable[1::2]):
            runtime = FakeRuntime(first, second, _png_response())
            generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
            result = await generator.generate_single_image("x", [])
            self.assertEqual(result.fmt, "pil")
            self.assertEqual(len(runtime.calls), 3)

    async def test_portrait_result_for_landscape_request_is_retried(self):
        runtime = FakeRuntime(_png_response((9, 16)), _png_response((16, 9)))
        generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
        result = await generator.generate_single_image("x", [], aspect_ratio="16:9")
        self.assertEqual(result.data.size, (16, 9))
        self.assertEqual(len(runtime.calls), 2)

        runtime = FakeRuntime(_png_response((9, 16)))
        generator = ImageGeneratorSageMakerAPI(endpoint_name="flux", runtime_client=runtime)
        await generator.generate_single_image("x", [], aspect_ratio="9:16", size="900x1600", allow_portrait=True)
        self.assertEqual(len(runtime.calls), 1)


class SageMakerProviderSelectionTests(unittest.TestCase):
    def test_sagemaker_provider_builds_without_api_key(self):
        config = {
            "image": {"provider": "sagemaker", "endpoint_name": "flux-endpoint", "model": "openai/gpt-image-2"},
            "video": {"model": "bytedance/seedance-2.0-fast", "base_url": "https://openrouter.ai/api/v1"},
        }
        with patch("agent_runtime.config.load_agent_config", return_value=config), \
             patch("agent_runtime.vimax_adapters.image_api_key", side_effect=AssertionError("api key read")), \
             patch("boto3.client") as client:
            generator = _build_image_generator()
        self.assertIsInstance(generator, ImageGeneratorSageMakerAPI)
        self.assertEqual((generator.endpoint_name, generator.region, generator.model), ("flux-endpoint", "us-east-1", "black-forest-labs/FLUX.2-klein-4B"))
        self.assertEqual(client.call_args.args, ("sagemaker-runtime",))
        self.assertEqual(client.call_args.kwargs["region_name"], "us-east-1")
        self.assertEqual(client.call_args.kwargs["config"].retries, {"total_max_attempts": 1})
        with patch("agent_runtime.config.load_agent_config", return_value=config):
            self.assertEqual(framing.shared_ratios("."), ["16:9", "9:16", "1:1", "4:3", "3:4"])

    def test_env_provider_ignores_template_model(self):
        config = {"image": {"model": "openai/gpt-image-2", "base_url": "https://openrouter.ai/api/v1"}}
        env = {"VIMAX_IMAGE_PROVIDER": "sagemaker", "VIMAX_IMAGE_ENDPOINT_NAME": "flux-endpoint"}
        with patch("agent_runtime.config.load_agent_config", return_value=config), patch.dict("os.environ", env), patch("boto3.client"):
            self.assertEqual(_build_image_generator().model, "black-forest-labs/FLUX.2-klein-4B")
            with patch.dict("os.environ", {"VIMAX_IMAGE_MODEL": "org/other-model"}):
                self.assertEqual(_build_image_generator().model, "org/other-model")

    def test_sagemaker_provider_requires_endpoint_name(self):
        with patch.dict("os.environ", {"VIMAX_IMAGE_PROVIDER": "sagemaker"}), \
             patch("agent_runtime.vimax_adapters.image_endpoint_name", return_value=""), \
             self.assertRaisesRegex(RuntimeError, "endpoint_name"):
            _build_image_generator()

    def test_other_providers_are_unchanged(self):
        with patch("agent_runtime.vimax_adapters.image_provider", return_value=""), \
             patch("agent_runtime.vimax_adapters.image_api_key", return_value="secret"), \
             patch("agent_runtime.vimax_adapters.image_model", return_value="openai/gpt-image-2"), \
             patch("agent_runtime.vimax_adapters.image_base_url", return_value="https://openrouter.ai/api/v1"):
            self.assertIsInstance(_build_image_generator(), ImageGeneratorOpenRouterAPI)
        with patch("agent_runtime.vimax_adapters.image_provider", return_value=""), \
             patch("agent_runtime.vimax_adapters.image_api_key", return_value=""), \
             self.assertRaisesRegex(RuntimeError, "api_key is required"):
            _build_image_generator()


if __name__ == "__main__":
    unittest.main()
