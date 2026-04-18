import asyncio
import logging
from typing import Any
from google.genai import types
from src.vertex_client import get_client, get_model, GenerateContentConfig

logger = logging.getLogger(__name__)

_active_flash_region: str = "region1"
_active_flash_lite_region: str = "region2"

_FLASH_POOL = {"region1": "region4", "region4": "region1"}
_FLASH_LITE_POOL = {"region2": "region3", "region3": "region2"}

_ERROR_CODES = ["429", "500", "502", "503", "504"]

_flash_lock = asyncio.Lock()
_flash_lite_lock = asyncio.Lock()


async def call_flash(prompt: str, config: GenerateContentConfig) -> Any:
    global _active_flash_region

    async with _flash_lock:
        primary = _active_flash_region

    try:
        client = get_client(primary)
        model_id = get_model(primary)
        logger.debug("[VertexFallback] Flash → %s (%s)", primary, model_id)
        return await client.aio.models.generate_content(
            model=model_id,
            contents=prompt,
            config=config
        )
    except Exception as e:
        error_str = str(e)
        if any(code in error_str for code in _ERROR_CODES):
            async with _flash_lock:
                # Re-check inside lock — another request may have already flipped
                if _active_flash_region == primary:
                    fallback = _FLASH_POOL[primary]
                    logger.warning(
                        "[VertexFallback] Flash %s failed (%s) — switching permanently to %s",
                        primary, error_str[:100], fallback
                    )
                    _active_flash_region = fallback
                primary = _active_flash_region

            client = get_client(primary)
            model_id = get_model(primary)
            return await client.aio.models.generate_content(
                model=model_id,
                contents=prompt,
                config=config
            )
        raise


async def call_flash_lite(prompt: str, config: GenerateContentConfig) -> Any:
    global _active_flash_lite_region

    async with _flash_lite_lock:
        primary = _active_flash_lite_region

    try:
        client = get_client(primary)
        model_id = get_model(primary)
        logger.debug("[VertexFallback] Flash-Lite → %s (%s)", primary, model_id)
        return await client.aio.models.generate_content(
            model=model_id,
            contents=prompt,
            config=config
        )
    except Exception as e:
        error_str = str(e)
        if any(code in error_str for code in _ERROR_CODES):
            async with _flash_lite_lock:
                if _active_flash_lite_region == primary:
                    fallback = _FLASH_LITE_POOL[primary]
                    logger.warning(
                        "[VertexFallback] Flash-Lite %s failed (%s) — switching permanently to %s",
                        primary, error_str[:100], fallback
                    )
                    _active_flash_lite_region = fallback
                primary = _active_flash_lite_region

            client = get_client(primary)
            model_id = get_model(primary)
            return await client.aio.models.generate_content(
                model=model_id,
                contents=prompt,
                config=config
            )
        raise