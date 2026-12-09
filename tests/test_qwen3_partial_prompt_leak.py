"""Partials must not surface the decoder prompt as speech."""

import numpy as np
import pytest

from rkvoice_stream.backends.asr.qwen3.streaming import Qwen3TrueStreamingASRStream


class _Engine:
    def build_embed(self, all_frames, **kwargs):
        return all_frames, all_frames.shape[0]


def _stream(decoded: str, language):
    s = Qwen3TrueStreamingASRStream.__new__(Qwen3TrueStreamingASRStream)
    s._engine = _Engine()
    s._language = language
    s._context = ""
    s._partial_max_tokens = 8
    s._current_language = None
    s._run_decoder = lambda embd, n, max_tokens: {"text": decoded, "aborted": False}
    return s


@pytest.mark.parametrize("language", ["Chinese", None])
@pytest.mark.parametrize(
    "decoded, expected",
    [("转录：", ""), ("你好转录：", "你好"), ("我们聊的太多。", "我们聊的太多。")],
)
def test_partial_strips_prompt_leak(language, decoded, expected):
    raw = decoded if language else "language Chinese<asr_text>" + decoded
    assert _stream(raw, language)._decode_partial(np.zeros((3, 4), np.float32)) == expected
