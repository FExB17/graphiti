"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import json
import logging
import os
import typing
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import groq
    from groq import AsyncGroq
    from groq.types.chat import ChatCompletionMessageParam
else:
    try:
        import groq
        from groq import AsyncGroq
        from groq.types.chat import ChatCompletionMessageParam
    except ImportError:
        raise ImportError(
            'groq is required for GroqClient. Install it with: pip install graphiti-core[groq]'
        ) from None
from pydantic import BaseModel

from ..prompts.models import Message
from .client import LLMClient
from .config import LLMConfig, ModelSize
from .errors import RateLimitError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = 'llama-3.1-70b-versatile'
DEFAULT_MAX_TOKENS = 2048
MODEL_MAX_TOKENS_CAPS = {
    'meta-llama/llama-4-scout': 1024,
    'meta-llama/llama-4-maverick': 1024,
    'openai/gpt-oss-120b': 1024,
    'openai/gpt-oss-20b': 1024,
}


def _normalize_groq_base_url(base_url: str | None) -> str | None:
    if not base_url:
        return None

    normalized = base_url.rstrip('/')
    if normalized.endswith('/openai/v1'):
        normalized = normalized[: -len('/openai/v1')]
    return normalized or None


class GroqClient(LLMClient):
    def __init__(self, config: LLMConfig | None = None, cache: bool = False):
        if config is None:
            config = LLMConfig(max_tokens=DEFAULT_MAX_TOKENS)
        elif config.max_tokens is None:
            config.max_tokens = DEFAULT_MAX_TOKENS
        super().__init__(config, cache)

        self.client = AsyncGroq(
            api_key=config.api_key,
            base_url=_normalize_groq_base_url(config.base_url),
        )

    def _resolve_max_tokens(self, requested_max_tokens: int | None) -> int:
        resolved = requested_max_tokens or self.max_tokens or DEFAULT_MAX_TOKENS

        env_cap = os.getenv('GRAPHITI_GROQ_MAX_TOKENS_CAP')
        if env_cap:
            try:
                resolved = min(resolved, int(env_cap))
            except ValueError:
                logger.warning('Ignoring invalid GRAPHITI_GROQ_MAX_TOKENS_CAP=%s', env_cap)

        model_name = self.model or DEFAULT_MODEL
        for prefix, cap in MODEL_MAX_TOKENS_CAPS.items():
            if model_name.startswith(prefix):
                if resolved > cap:
                    logger.info(
                        'Capping Groq max_tokens for model %s from %s to %s',
                        model_name,
                        resolved,
                        cap,
                    )
                resolved = min(resolved, cap)
                break

        return max(1, resolved)

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
    ) -> dict[str, typing.Any]:
        msgs: list[ChatCompletionMessageParam] = []
        for m in messages:
            if m.role == 'user':
                msgs.append({'role': 'user', 'content': m.content})
            elif m.role == 'system':
                msgs.append({'role': 'system', 'content': m.content})
        max_completion_tokens = self._resolve_max_tokens(max_tokens)

        try:
            response = await self.client.chat.completions.create(
                model=self.model or DEFAULT_MODEL,
                messages=msgs,
                temperature=self.temperature,
                max_tokens=max_completion_tokens,
                response_format={'type': 'json_object'},
            )
            result = response.choices[0].message.content or ''
            return json.loads(result)
        except groq.RateLimitError as e:
            raise RateLimitError from e
        except Exception as e:
            logger.error(f'Error in generating LLM response: {e}')
            raise
