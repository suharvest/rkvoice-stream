"""High-fidelity unit tests for Qwen3TrueStreamingASRStream silent tail skip,
strict env fail-closed parsing, tail duration accounting, and atomic
abort_partial_decode() admission locking."""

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
    def __init__(
        self,
        text: str = "打开。",
        block_final: threading.Event | None = None,
        block_abort: threading.Event | None = None,
    ):
        self.text = text
        self._early_stop_tokens = 0
        self.abort_calls = 0
        self.run_calls: list[int] = []
        self.events: list[str] = []
        self.final_entered = threading.Event()
        self.abort_entered = threading.Event()
        self._block_final = block_final
        self._block_abort = block_abort

    def run_embed(self, full_embd, n_tokens, keep_history=0):
        self.run_calls.append(n_tokens)
        self.events.append("run_embed_start")
        if self._early_stop_tokens == 0 and self._block_final is not None:
            self.final_entered.set()
            self._block_final.wait(timeout=2.0)
        self.events.append("run_embed_end")
        return {
            "text": self.text,
            "n_tokens_generated": 2,
            "aborted": False,
            "perf": {"prefill_time_ms": 1, "generate_time_ms": 2},
        }

    def abort(self):
        self.abort_calls += 1
        self.events.append("abort_start")
        if self._block_abort is not None:
            self.abort_entered.set()
            self._block_abort.wait(timeout=2.0)
        self.events.append("abort_end")


class _FakeEngine:
    def __init__(
        self,
        text: str = "打开。",
        block_final: threading.Event | None = None,
        block_abort: threading.Event | None = None,
    ):
        self.encoder = _RecordingEncoder()
        self.decoder = _RecordingDecoder(
            text=text, block_final=block_final, block_abort=block_abort
        )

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
    """Safety Condition 1: <400 ms utterances (even pure zero or quiet)
    have 0 encoded chunks and MUST always be encoded in prepare_finalize()."""
    engine_zero = _FakeEngine(text="打开。")
    stream_zero = Qwen3TrueStreamingASRStream(engine_zero, language="Chinese")
    stream_zero.feed_audio(_silence(0.36))
    assert len(engine_zero.encoder.calls) == 0

    result_zero = stream_zero.finish()
    assert len(engine_zero.encoder.calls) == 1
    assert stream_zero._silent_tail_skips == 0
    assert result_zero["text"] == "打开。"

    engine_prefixed = _FakeEngine(text="打开。")
    stream_prefixed = Qwen3TrueStreamingASRStream(engine_prefixed, language="Chinese")
    stream_prefixed.feed_audio(np.concatenate([_silence(0.16), _sine(0.20, amp=0.08)]))
    assert len(engine_prefixed.encoder.calls) == 0

    result2 = stream_prefixed.finish()
    assert len(engine_prefixed.encoder.calls) == 1
    assert stream_prefixed._silent_tail_skips == 0
    assert result2["text"] == "打开。"


def test_default_skips_pure_zero_tail_but_encodes_quiet_0001_waveform(clean_env):
    """Major 3: default thresholds (0.0 / 0.0) skip pure digital silence ONLY,
    and MUST encode quiet real waveforms such as amplitude 0.001."""
    # Pure zero tail -> skipped under default config
    engine_zero = _FakeEngine(text="今天天气真不错。")
    stream_zero = Qwen3TrueStreamingASRStream(engine_zero, language="Chinese")
    stream_zero.feed_audio(np.concatenate([_sine(3.2, amp=0.15), _silence(0.24)]))
    assert len(engine_zero.encoder.calls) == 8

    res_zero = stream_zero.finish()
    assert len(engine_zero.encoder.calls) == 8
    assert stream_zero._silent_tail_skips == 1
    assert res_zero["text"] == "今天天气真不错。"

    # Quiet amplitude 0.001 waveform tail -> MUST NOT be skipped under default config
    engine_quiet = _FakeEngine(text="明天去公园吧。")
    stream_quiet = Qwen3TrueStreamingASRStream(engine_quiet, language="Chinese")
    stream_quiet.feed_audio(np.concatenate([_sine(3.2, amp=0.15), _sine(0.24, amp=0.001)]))
    assert len(engine_quiet.encoder.calls) == 8

    res_quiet = stream_quiet.finish()
    assert len(engine_quiet.encoder.calls) == 9, "amp=0.001 tail must encode under default config"
    assert stream_quiet._silent_tail_skips == 0
    assert res_quiet["text"] == "明天去公园吧。"


def test_explicit_thresholds_skip_low_noise_floor_and_preserve_soft_speech(clean_env):
    """With explicit env thresholds (rms=0.003, peak=0.015), -60 dBFS noise is
    skipped while brief 40 ms soft syllables or plosive peaks are still encoded."""
    clean_env.setenv("QWEN3_ASR_SILENT_TAIL_RMS", '"0.003"')
    clean_env.setenv("QWEN3_ASR_SILENT_TAIL_PEAK", "'0.015'")

    rng = np.random.default_rng(42)
    noise_tail = np.clip(
        rng.normal(0.0, 0.0008, int(round(0.24 * SR))), -0.004, 0.004
    ).astype(np.float32)
    engine_noise = _FakeEngine(text="ok")
    stream_noise = Qwen3TrueStreamingASRStream(engine_noise, language="Chinese")
    stream_noise.feed_audio(np.concatenate([_sine(3.2, amp=0.15), noise_tail]))
    stream_noise.finish()
    assert len(engine_noise.encoder.calls) == 8
    assert stream_noise._silent_tail_skips == 1

    # 200 ms silence + 40 ms soft syllable burst (whole-chunk RMS < 0.003,
    # per-frame RMS >= 0.003, peak < 0.015) -> must encode!
    burst = _sine(0.04, amp=0.008)
    diluted_tail = np.concatenate([_silence(0.20), burst])
    _, overall_rms, max_frame_rms, peak = _analyze_tail_energy(diluted_tail)
    assert overall_rms < 0.003
    assert max_frame_rms >= 0.003
    assert peak < 0.015

    engine_burst = _FakeEngine(text="打开灯。")
    stream_burst = Qwen3TrueStreamingASRStream(engine_burst, language="Chinese")
    stream_burst.feed_audio(np.concatenate([_sine(3.2, amp=0.15), diluted_tail]))
    stream_burst.finish()
    assert len(engine_burst.encoder.calls) == 9
    assert stream_burst._silent_tail_skips == 0

    # Sharp plosive spike >= 0.015 -> must encode!
    spike_tail = _silence(0.24)
    spike_tail[100] = 0.020
    engine_spike = _FakeEngine(text="好。")
    stream_spike = Qwen3TrueStreamingASRStream(engine_spike, language="Chinese")
    stream_spike.feed_audio(np.concatenate([_sine(3.2, amp=0.15), spike_tail]))
    stream_spike.finish()
    assert len(engine_spike.encoder.calls) == 9
    assert stream_spike._silent_tail_skips == 0


@pytest.mark.parametrize(
    "env_key,env_val",
    [
        ("QWEN3_ASR_SKIP_SILENT_TAIL", "0"),
        ("QWEN3_ASR_SKIP_SILENT_TAIL", '"0"'),
        ("QWEN3_ASR_SKIP_SILENT_TAIL", "'false'"),
        ("QWEN3_ASR_SKIP_SILENT_TAIL", "invalid"),
        ("QWEN3_ASR_SILENT_TAIL_RMS", "-1"),
        ("QWEN3_ASR_SILENT_TAIL_RMS", "inf"),
        ("QWEN3_ASR_SILENT_TAIL_RMS", "nan"),
        ("QWEN3_ASR_SILENT_TAIL_RMS", "invalid"),
        ("QWEN3_ASR_SILENT_TAIL_PEAK", "-1"),
        ("QWEN3_ASR_SILENT_TAIL_PEAK", "inf"),
        ("QWEN3_ASR_SILENT_TAIL_PEAK", "nan"),
        ("QWEN3_ASR_SILENT_TAIL_PEAK", "invalid"),
    ],
)
def test_invalid_or_disabled_env_config_fails_closed_no_skip(clean_env, env_key, env_val):
    """Major 2: quoted '0', invalid bool, negative/inf/nan/non-numeric float
    thresholds MUST fail closed and disable silent tail skipping."""
    clean_env.setenv(env_key, env_val)
    engine = _FakeEngine(text="今天天气真不错。")
    stream = Qwen3TrueStreamingASRStream(engine, language="Chinese")
    assert stream._skip_silent_tail is False

    stream.feed_audio(np.concatenate([_sine(3.2, amp=0.15), _silence(0.24)]))
    assert len(engine.encoder.calls) == 8
    stream.finish()
    assert len(engine.encoder.calls) == 9
    assert stream._silent_tail_skips == 0


def test_nan_tail_samples_fail_closed(clean_env):
    bad_tail = _silence(0.24)
    bad_tail[10] = np.nan
    engine_nan = _FakeEngine(text="ok")
    stream_nan = Qwen3TrueStreamingASRStream(engine_nan, language="Chinese")
    stream_nan.feed_audio(np.concatenate([_sine(3.2, amp=0.15), bad_tail]))
    stream_nan.finish()
    assert len(engine_nan.encoder.calls) == 9
    assert stream_nan._silent_tail_skips == 0


def test_total_audio_s_matches_between_skip_and_non_skip_paths(clean_env):
    """Minor 1: _total_audio_s and _processed_samples must be identical whether
    a silent tail chunk is skipped or encoded."""
    audio = np.concatenate([_sine(3.2, amp=0.15), _silence(0.24)])

    clean_env.setenv("QWEN3_ASR_SKIP_SILENT_TAIL", "1")
    e_skip = _FakeEngine(text="ok")
    s_skip = Qwen3TrueStreamingASRStream(e_skip, language="Chinese")
    s_skip.feed_audio(audio)
    res_skip = s_skip.finish()

    clean_env.setenv("QWEN3_ASR_SKIP_SILENT_TAIL", "0")
    e_full = _FakeEngine(text="ok")
    s_full = Qwen3TrueStreamingASRStream(e_full, language="Chinese")
    s_full.feed_audio(audio)
    res_full = s_full.finish()

    assert len(e_skip.encoder.calls) == 8
    assert len(e_full.encoder.calls) == 9
    assert s_skip._total_audio_s == pytest.approx(3.44)
    assert s_full._total_audio_s == pytest.approx(3.44)
    assert res_skip["stats"]["total_audio_s"] == pytest.approx(res_full["stats"]["total_audio_s"])
    assert s_skip._processed_samples == s_full._processed_samples


def test_abort_partial_decode_mutually_excluded_with_permanent_decode_admission(clean_env):
    """Major 1: holding _decode_state_lock across decoder.abort() prevents an
    interleaved abort_partial_decode() from hitting a permanent decode that
    starts concurrently (both finish() and _commit_window_overflow())."""
    # Interleaving A: abort_partial_decode() starts first and holds the lock
    # inside decoder.abort(); concurrent finish() must NOT enter run_embed()
    # until abort() completes!
    release_abort = threading.Event()
    engine = _FakeEngine(text="完整转写。", block_abort=release_abort)
    stream = Qwen3TrueStreamingASRStream(engine, language="Chinese")
    stream.feed_audio(_sine(0.4, amp=0.15))

    t_abort = threading.Thread(target=stream.abort_partial_decode)
    t_abort.start()
    assert engine.decoder.abort_entered.wait(timeout=2.0)

    fin_box: list[dict] = []
    t_fin = threading.Thread(target=lambda: fin_box.append(stream.finish()))
    t_fin.start()
    # Give finish() time to hit the lock; run_embed must NOT have started yet!
    threading.Event().wait(0.05)
    assert "run_embed_start" not in engine.decoder.events

    release_abort.set()
    t_abort.join(timeout=2.0)
    t_fin.join(timeout=2.0)

    assert fin_box and fin_box[0]["text"] == "完整转写。"
    # abort_end strictly precedes run_embed_start (no overlap!).
    assert engine.decoder.events.index("abort_end") < engine.decoder.events.index("run_embed_start")

    # Interleaving B: finish() enters permanent final decode first; concurrent
    # abort_partial_decode() must NOT call decoder.abort() at all.
    block_final = threading.Event()
    engine2 = _FakeEngine(text="永不被打断。", block_final=block_final)
    stream2 = Qwen3TrueStreamingASRStream(engine2, language="Chinese")
    stream2.feed_audio(_sine(0.4, amp=0.15))

    box2: list[dict] = []
    t2 = threading.Thread(target=lambda: box2.append(stream2.finish()))
    t2.start()
    assert engine2.decoder.final_entered.wait(timeout=2.0)
    aborts_before = engine2.decoder.abort_calls
    stream2.abort_partial_decode()
    assert engine2.decoder.abort_calls == aborts_before
    block_final.set()
    t2.join(timeout=2.0)
    assert box2 and box2[0]["text"] == "永不被打断。"
    stream2.abort_partial_decode()
    assert engine2.decoder.abort_calls == aborts_before
