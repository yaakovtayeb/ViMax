from __future__ import annotations

import asyncio
import base64
import json
from io import BytesIO
from typing import Any

from PIL import Image, ImageOps
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
from urllib3.filepost import encode_multipart_formdata

from interfaces.image_output import ImageOutput
from tools.image_orientation import ensure_not_portrait, landscape_guard_requested
from utils.rate_limiter import RateLimiter
from utils.retry import after_func

DEFAULT_SAGEMAKER_IMAGE_MODEL = "black-forest-labs/FLUX.2-klein-4B"
_ASPECT_SIZES = {"16:9": "1280x720", "9:16": "720x1280", "1:1": "1024x1024", "4:3": "1024x768", "3:4": "768x1024"}
_MAX_REFERENCE_SIDE = 2048


def _is_retryable_image_error(exc: BaseException) -> bool:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error", {})
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
        if error.get("Code") in {"ThrottlingException", "ThrottledException"} or status == 429:
            return True
        if error.get("Code") == "ModelError":
            return int(response.get("OriginalStatusCode") or 0) >= 500
        return status >= 500
    return isinstance(exc, ValueError) and "portrait-oriented" in str(exc)


class ImageGeneratorSageMakerAPI:
    """Generate images through a SageMaker real-time endpoint serving vLLM-Omni (FLUX.2-klein)."""

    def __init__(
        self,
        endpoint_name: str,
        region: str = "us-east-1",
        model: str = DEFAULT_SAGEMAKER_IMAGE_MODEL,
        steps: int = 4,
        rate_limiter: RateLimiter | None = None,
        runtime_client: Any = None,
    ) -> None:
        if not endpoint_name:
            raise ValueError("endpoint_name is required for the SageMaker image generator")
        self.endpoint_name = endpoint_name
        self.region = region
        self.model = model
        self.steps = steps
        self.rate_limiter = rate_limiter
        if runtime_client is None:
            import boto3
            from botocore.config import Config

            runtime_client = boto3.client(
                "sagemaker-runtime",
                region_name=region,
                config=Config(read_timeout=70, retries={"total_max_attempts": 1}),
            )
        self.runtime_client = runtime_client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception(_is_retryable_image_error),
        after=after_func,
        reraise=True,
    )
    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: list[str] | None = None,
        aspect_ratio: str | None = None,
        **kwargs: Any,
    ) -> ImageOutput:
        references = list(reference_image_paths or [])
        reference_jpeg = await asyncio.to_thread(_reference_jpeg, references) if references else None
        if self.rate_limiter is not None:
            await self.rate_limiter.acquire()

        size = kwargs.get("size") or _ASPECT_SIZES.get(aspect_ratio or "", "1024x1024")
        enforce_landscape = landscape_guard_requested(
            size=kwargs.get("size"),
            aspect_ratio=aspect_ratio,
            enforce_landscape=kwargs.get("enforce_landscape", True),
            allow_portrait=kwargs.get("allow_portrait", False),
        )
        fields: dict[str, Any] = {"model": self.model, "prompt": prompt, "size": size, "num_inference_steps": self.steps}
        if kwargs.get("seed") is not None:
            fields["seed"] = kwargs["seed"]

        if reference_jpeg is None:
            route, content_type, body = "/v1/images/generations", "application/json", json.dumps(fields).encode()
        else:
            form = {key: str(value) for key, value in fields.items()}
            form["image"] = ("reference.jpg", reference_jpeg, "image/jpeg")
            body, content_type = encode_multipart_formdata(form)
            route = "/v1/images/edits"

        progress = kwargs.get("progress")
        _emit_progress(
            progress,
            "image_generation",
            f"Generating image with {self.model} on SageMaker",
            {"model": self.model, "reference_count": len(references), "size": size},
        )
        try:
            response = await asyncio.to_thread(
                self.runtime_client.invoke_endpoint,
                EndpointName=self.endpoint_name,
                ContentType=content_type,
                Accept="application/json",
                CustomAttributes=f"route={route}",
                Body=body,
            )
        except Exception as exc:
            if "Model mismatch" in str(exc):
                raise ValueError(
                    f"SageMaker endpoint {self.endpoint_name} does not serve image.model {self.model!r}. "
                    f"Set image.model (or VIMAX_IMAGE_MODEL) to the endpoint's model, e.g. {DEFAULT_SAGEMAKER_IMAGE_MODEL}."
                ) from exc
            raise
        image = _decode_image_response(response["Body"].read())
        if enforce_landscape:
            ensure_not_portrait(image)
        _emit_progress(
            progress,
            "image_completed",
            "SageMaker image generation completed",
            {"model": self.model, "width": image.width, "height": image.height},
        )
        return ImageOutput(fmt="pil", ext="png", data=image)


def _reference_jpeg(paths: list[str]) -> bytes:
    """The model takes one image, so several references are tiled side by side."""
    images = []
    for path in paths:
        try:
            with Image.open(path) as opened:
                images.append(ImageOps.exif_transpose(opened).convert("RGBA"))
        except Exception as exc:
            raise ValueError(f"Reference image is missing or not a decodable image: {path}") from exc
    height = min(image.height for image in images)
    images = [image.resize((max(1, round(image.width * height / image.height)), height)) for image in images]
    width = sum(image.width for image in images)
    scale = min(1.0, _MAX_REFERENCE_SIDE / max(width, height))
    canvas = Image.new("RGB", (width, height), "white")
    x = 0
    for image in images:
        canvas.paste(image, (x, 0), image)
        x += image.width
    if scale < 1.0:
        canvas = canvas.resize((max(1, round(width * scale)), max(1, round(height * scale))))
    buffer = BytesIO()
    canvas.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def _decode_image_response(raw: bytes) -> Image.Image:
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"SageMaker image response is not JSON: {raw[:200]!r}") from exc
    data = payload.get("data") if isinstance(payload, dict) else None
    item = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else None
    encoded = item.get("b64_json") if item else None
    if not isinstance(encoded, str) or not encoded:
        raise ValueError(f"SageMaker image response missing data[0].b64_json: {str(payload)[:200]}")
    try:
        with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as opened:
            opened.load()
            return opened.copy()
    except Exception as exc:
        raise ValueError("SageMaker image response contained invalid image data") from exc


def _emit_progress(progress: Any, stage: str, message: str, metadata: dict[str, Any]) -> None:
    if progress is not None:
        progress(stage, message, metadata)
