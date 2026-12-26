"""In-process whisper.cpp 1.9.6 on Windows x64, using the pinned Vulkan build."""

import ctypes as c
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "models/whisper"
RATE = 16000


class Context(c.Structure):
    _fields_ = [
        ("gpu", c.c_bool),
        ("flash", c.c_bool),
        ("device", c.c_int),
        ("dtw", c.c_bool),
        ("preset", c.c_int),
        ("top", c.c_int),
        ("heads", c.c_size_t),
        ("head_data", c.c_void_p),
        ("memory", c.c_size_t),
    ]


def preferred_device():
    vk = c.CDLL(str(ROOT / "ggml-vulkan-whisper.dll"))
    description = vk.ggml_backend_vk_get_device_description
    description.argtypes = [c.c_int, c.c_char_p, c.c_size_t]
    description.restype = None
    name = c.create_string_buffer(256)
    count = vk.ggml_backend_vk_get_device_count()
    if not count:
        raise OSError("No Vulkan GPU available")
    # On a hybrid laptop the integrated GPU can be the first device.
    for device in range(count):
        description(device, name, len(name))
        if b"NVIDIA" in name.value:
            return device
    return 0


class Parameters(c.Structure):
    """whisper_full_params from include/whisper.h. Keep the ABI pinned in fetch_models."""

    _fields_ = [
        ("strategy", c.c_int),
        ("threads", c.c_int),
        ("text_ctx", c.c_int),
        ("offset_ms", c.c_int),
        ("duration_ms", c.c_int),
        ("translate", c.c_bool),
        ("no_context", c.c_bool),
        ("no_timestamps", c.c_bool),
        ("single_segment", c.c_bool),
        ("print_special", c.c_bool),
        ("print_progress", c.c_bool),
        ("print_realtime", c.c_bool),
        ("print_timestamps", c.c_bool),
        ("token_timestamps", c.c_bool),
        ("thresholds", c.c_float * 2),
        ("max_len", c.c_int),
        ("split_on_word", c.c_bool),
        ("max_tokens", c.c_int),
        ("debug", c.c_bool),
        ("audio_ctx", c.c_int),
        ("tdrz", c.c_bool),
        ("suppress_regex", c.c_char_p),
        ("initial_prompt", c.c_char_p),
        ("carry_prompt", c.c_bool),
        ("prompt_tokens", c.c_void_p),
        ("prompt_count", c.c_int),
        ("language", c.c_char_p),
        ("detect_language", c.c_bool),
        ("suppress_blank", c.c_bool),
        ("suppress_nst", c.c_bool),
        ("temperature", c.c_float),
        ("max_initial_ts", c.c_float),
        ("length_penalty", c.c_float),
        ("temperature_inc", c.c_float),
        ("entropy_thold", c.c_float),
        ("logprob_thold", c.c_float),
        ("no_speech_thold", c.c_float),
        ("best_of", c.c_int),
        ("beam_size", c.c_int),
        ("patience", c.c_float),
        ("callbacks", c.c_void_p * 10),
        ("rules", c.c_void_p),
        ("n_rules", c.c_size_t),
        ("start_rule", c.c_size_t),
        ("grammar_penalty", c.c_float),
        ("vad", c.c_bool),
        ("vad_model", c.c_char_p),
        ("vad_parameters", c.c_byte * 24),
    ]


class Whisper:
    def __init__(self):
        dll = c.CDLL(str(ROOT / "whisper.dll"))
        self.dll = dll

        def bind(name, result, *args):
            fn = getattr(dll, "whisper_" + name)
            fn.argtypes = args
            fn.restype = result
            return fn

        if not bind("version", c.c_char_p)().startswith(b"1.9.6"):
            raise RuntimeError("Unexpected whisper.cpp version")
        ptr, integer = c.c_void_p, c.c_int
        # Beam search on a complete phrase. The fast draft never drives ink.
        self.params = bind("full_default_params", Parameters, integer)(1)
        self.full = bind("full", integer, ptr, Parameters, ptr, integer)
        self.count = bind("full_n_segments", integer, ptr)
        self.segment = bind("full_get_segment_text", c.c_char_p, ptr, integer)
        self.free = bind("free", None, ptr)
        context = bind("context_default_params", Context)()
        context.device = preferred_device()
        init = bind("init_from_file_with_params", ptr, c.c_char_p, Context)
        self.ctx = init(str(ROOT / "turbo.bin").encode(), context)
        if not self.ctx:
            raise RuntimeError("Could not load Whisper Large V3 Turbo")
        p = self.params
        p.threads = 6
        p.no_context = p.single_segment = p.no_timestamps = True
        p.print_progress = p.print_realtime = p.print_timestamps = False
        p.suppress_nst = True
        p.temperature_inc = 0
        p.beam_size = 4

    def decode(self, samples, language, *, greedy=False):
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if not len(audio):
            return ""
        peak = np.max(np.abs(audio))
        if 0.0001 < peak < 0.35:
            audio = audio * min(12.0, 0.35 / peak)
        params = Parameters.from_buffer_copy(self.params)
        params.language = language.encode("ascii")
        # Bound runaway decoding on a short burst of room noise.
        params.max_tokens = 10 + round(len(audio) / RATE * 10)
        if greedy:
            params.strategy = 0
            params.best_of = 1
        if self.full(self.ctx, params, audio.ctypes.data, len(audio)):
            raise RuntimeError("Whisper could not transcribe this audio")
        return " ".join(
            self.segment(self.ctx, i).decode("utf8", "replace").strip()
            for i in range(self.count(self.ctx))
        ).strip()

    def close(self):
        if self.ctx:
            self.free(self.ctx)
            self.ctx = None
