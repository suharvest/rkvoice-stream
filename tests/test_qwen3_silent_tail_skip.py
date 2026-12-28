"""High-fidelity unit tests for Qwen3TrueStreamingASRStream silent tail skip
and thread-safe abort_partial_decode() guards."""

from __future__ import annotations

import threading
import numpy as np
import pytest

from rkvoice_stream.backends.asr.qwen3.streaming import (
    ENCODER_HOP_SAMPLES,
    Qwen3TrueStreamingASRStream,
    _analyze_tail_energy,
)

SR = 16000


class _RecordingEncoder:
    def __init__(self):
        self.calls: list[int] = []

    def encode(self, audio: np.ndarray):
        self.calls.append(len(audio))
        n_frames = max(1, len(audio) // ENCODER_HOP_SAMPLES + 1)
        return np.ones((n_frames, 4), dtype=np.float32)


class _RecordingDecoder:
    def __init__(self, text: str = "打开。", block_final: threading.Event | None = None):
        self.text = text
        self._early_stop_tokens = 0
        self.abort_calls = 0
        self.run_calls: list[int] = []
        self.final_entered = threading.Event()
        self._block_final = block_final

    def run_embed(self, full_embd, n_tokens, keep_history=0):
        self.run_calls.append(n_tokens)
        if self._early_stop_tokens == 0 and self._block_final is not None:
            self.final_entered.set()
            self._block_final.wait(timeout=2.0)
        return {
            "text": self.text,
            "n_tokens_generated": 2,
            "aborted": False,
            "perf": {"prefill_time_ms": 1, "generate_time_ms": 2},
        }

    def abort(self):
        self.abort_calls += 1


class _FakeEngine:
    def __init__(self, text: str = "打开。", block_final: threading.Event | None = None):
        self.encoder = _RecordingEncoder()
        self.decoder = _RecordingDecoder(text=text, block_final=block_final)

    def build_embed(self, all_frames, **kwargs):
        return all_frames, all_frames.shape[0]


def _sine(dur_s: float, amp: float = 0.2, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(round(dur_s * SR)), dtype=np.float32) / SR
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _silence(dur_s: float) -> np.ndarray:
    return np.zeros(int(round(dur_s * SR)), dtype=np.float32)


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.setenv("QWEN3_ASR_VAD_BACKEND", "silero")
    monkeypatch.setenv("QWEN3_ASR_STREAM_PARTIAL", "0")
    for key in (
        "QWEN3_ASR_SKIP_SILENT_TAIL",
        "QWEN3_ASR_SILENT_TAIL_RMS",
        "QWEN3_ASR_SILENT_TAIL_PEAK",
    ):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_short_utterance_under_400ms_never_skips_encode(clean_env):
    """Safety Condition 1: <400 ms utterances (even quiet or silence-prefixed)
    have 0 encoded chunks and MUST always be encoded in prepare_finalize()."""
    # Quiet 360 ms utterance (well below silence threshold)
    engine_quiet = _FakeEngine(text="打开。")
    stream_quiet = Qwen3TrueStreamingASRStream(engine_quiet, language="Chinese")
    stream_quiet.feed_audio(_sine(0.36, amp=0.001))
    assert len(engine_quiet.encoder.calls) == 0

    result = stream_quiet.finish()
    assert len(engine_quiet.encoder.calls) == 1
    assert stream_quiet._silent_tail_skips == 0
    assert result["text"] == "打开。"

    # 160 ms silence prefix + 200 ms short speech (total 360 ms)
    engine_prefixed = _FakeEngine(text="打开。")
    stream_prefixed = Qwen3TrueStreamingASRStream(engine_prefixed, language="Chinese")
    stream_prefixed.feed_audio(np.concatenate([_silence(0.16), _sine(0.20, amp=0.08)]))
    assert len(engine_prefixed.encoder.calls) == 0

    result2 = stream_prefixed.finish()
    assert len(engine_prefixed.encoder.calls) == 1
    assert stream_prefixed._silent_tail_skips == 0
    assert result2["text"] == "打开。"


@pytest.mark.parametrize("noise_mode", ["pure_zero", "minus_60_dbfs"])
def test_speech_plus_silent_tail_skips_redundant_tail_encode(clean_env, noise_mode):
    """3.2 s speech (8 complete 400 ms chunks) + 240 ms pure silence or -60 dBFS
    floor must skip the 9th RKNN encoder call in prepare_finalize()."""
    engine = _FakeEngine(text="今天天气真不错。")
    stream = Qwen3TrueStreamingASRStream(engine, language="Chinese")

    speech = _sine(3.2, amp=0.15)
    if noise_mode == "pure_zero":
        tail = _silence(0.24)
    else:
        rng = np.random.default_rng(42)
        # -60 dBFS RMS ~ 0.001, clamped well under 0.015 peak
        tail = np.clip(rng.normal(0.0, 0.0008, int(round(0.24 * SR))), -0.004, 0.004).astype(np.float32)

    stream.feed_audio(np.concatenate([speech, tail]))
    assert len(engine.encoder.calls) == 8
    assert stream._encoded_chunks == 8

    res = stream.finish()
    assert len(engine.encoder.calls) == 8, "silent tail must NOT trigger a 9th encode"
    assert stream._silent_tail_skips == 1
    assert stream._processed_samples == len(stream._audio_buf)
    assert res["text"] == "今天天气真不错。"


def test_speech_plus_soft_speech_tail_encodes_fully(clean_env):
    """3.2 s speech + 240 ms tail containing real soft speech (or brief 40 ms
    burst inside 200 ms silence) must NOT skip encoding."""
    # Case A: continuous soft speech tail (RMS ~0.007 > 0.003)
    engine_a = _FakeEngine(text="明天去公园吧。")
    stream_a = Qwen3TrueStreamingASRStream(engine_a, language="Chinese")
    stream_a.feed_audio(np.concatenate([_sine(3.2, amp=0.15), _sine(0.24, amp=0.010)]))
    assert len(engine_a.encoder.calls) == 8

    res_a = stream_a.finish()
    assert len(engine_a.encoder.calls) == 9
    assert stream_a._silent_tail_skips == 0
    assert res_a["text"] == "明天去公园吧。"

    # Case B: 200 ms pure silence + 40 ms soft syllable burst (whole-chunk RMS
    # would be diluted below 0.003 if not checked per-frame!)
    burst = _sine(0.04, amp=0.008)  # frame RMS ~0.0056 > 0.003, peak 0.008 < 0.015
    diluted_tail = np.concatenate([_silence(0.20), burst])
    _, overall_rms, max_frame_rms, peak = _analyze_tail_energy(diluted_tail)
    assert overall_rms < 0.003
    assert max_frame_rms >= 0.003
    assert peak < 0.015

    engine_b = _FakeEngine(text="打开灯。")
    stream_b = Qwen3TrueStreamingASRStream(engine_b, language="Chinese")
    stream_b.feed_audio(np.concatenate([_sine(3.2, amp=0.15), diluted_tail]))
    assert len(engine_b.encoder.calls) == 8

    stream_b.finish()
    assert len(engine_b.encoder.calls) == 9, "per-frame energy check must catch brief tail syllable"
    assert stream_b._silent_tail_skips == 0

    # Case C: low RMS but sharp plosive peak >= 0.015
    spike_tail = _silence(0.24)
    spike_tail[100] = 0.020
    engine_c = _FakeEngine(text="好。")
    stream_c = Qwen3TrueStreamingASRStream(engine_c, language="Chinese")
    stream_c.feed_audio(np.concatenate([_sine(3.2, amp=0.15), spike_tail]))
    stream_c.finish()
    assert len(engine_c.encoder.calls) == 9
    assert stream_c._silent_tail_skips == 0


def test_skip_silent_tail_disabled_matches_original_behavior(clean_env):
    """When QWEN3_ASR_SKIP_SILENT_TAIL=0, pure-silence tail MUST still encode."""
    clean_env.setenv("QWEN3_ASR_SKIP_SILENT_TAIL", "0")
    engine = _FakeEngine(text="今天天气真不错。")
    stream = Qwen3TrueStreamingASRStream(engine, language="Chinese")
    stream.feed_audio(np.concatenate([_sine(3.2, amp=0.15), _silence(0.24)]))
    assert len(engine.encoder.calls) == 8

    stream.finish()
    assert len(engine.encoder.calls) == 9
    assert stream._silent_tail_skips == 0


def test_skip_silent_tail_env_thresholds_configurable_and_fail_closed_on_nan(clean_env):
    """Env thresholds override defaults; non-finite samples fail closed."""
    clean_env.setenv("QWEN3_ASR_SILENT_TAIL_RMS", "0.01")
    clean_env.setenv("QWEN3_ASR_SILENT_TAIL_PEAK", "0.03")
    engine = _FakeEngine(text="ok")
    stream = Qwen3TrueStreamingASRStream(engine, language="Chinese")
    stream.feed_audio(np.concatenate([_sine(3.2, amp=0.15), _sine(0.24, amp=0.008)]))
    stream.finish()
    assert len(engine.encoder.calls) == 8
    assert stream._silent_tail_skips == 1

    # Non-finite tail must never skip
    bad_tail = _silence(0.24)
    bad_tail[10] = np.nan
    engine_nan = _FakeEngine(text="ok")
    stream_nan = Qwen3TrueStreamingASRStream(engine_nan, language="Chinese")
    stream_nan.feed_audio(np.concatenate([_sine(3.2, amp=0.15), bad_tail]))
    stream_nan.finish()
    assert len(engine_nan.encoder.calls) == 9
    assert stream_nan._silent_tail_skips == 0


def test_abort_partial_decode_thread_safety_and_state_preservation(clean_env):
    """abort_partial_decode() must:
    1. Not enter finalizing mode or drop subsequent feed_audio()/finish().
    2. Never abort an in-flight finish() final decode from another thread."""
    block_final = threading.Event()
    engine = _FakeEngine(text="完整转写。", block_final=block_final)
    stream = Qwen3TrueStreamingASRStream(engine, language="Chinese")

    stream.feed_audio(_sine(0.4, amp=0.15))
    stream.abort_partial_decode()
    assert engine.decoder.abort_calls == 1
    assert stream._finalizing is False
    assert stream._episode_final is False

    # Subsequent audio after abort_partial_decode() is still processed normally.
    stream.feed_audio(_sine(0.4, amp=0.15))
    assert stream._encoded_chunks == 2

    # Start finish() in background thread; concurrent abort_partial_decode() must
    # NOT invoke decoder.abort() while final decode is running.
    result_box: list[dict] = []
    t = threading.Thread(target=lambda: result_box.append(stream.finish()))
    t.start()
    assert engine.decoder.final_entered.wait(timeout=2.0)
    before_aborts = engine.decoder.abort_calls
    stream.abort_partial_decode()
    assert engine.decoder.abort_calls == before_aborts
    block_final.set()
    t.join(timeout=2.0)

    assert result_box and result_box[0]["text"] == "完整转写。"
    # After finish(), abort_partial_decode() remains a no-op.
    stream.abort_partial_decode()
    assert engine.decoder.abort_calls == before_aborts
