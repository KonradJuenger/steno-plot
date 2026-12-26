from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

from moonshine_voice.download import (
    ModelArch,
    get_diarization_model,
    get_model_for_language,
)

root = Path(__file__).resolve().parent / "models"


def fetch(path, url, digest):
    def valid(file):
        with file.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest() == digest

    if path.exists() and valid(path):
        return
    print(f"Downloading {path.name}")
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".part")
    with urlopen(url, timeout=120) as response, temp.open("wb") as stream:
        copyfileobj(response, stream)
    if not valid(temp):
        raise ValueError(f"{path.name} is incomplete or has changed")
    temp.replace(path)


revision = "899e9432dfe0998ba2ef31582d11c2d5f24a5185"
fetch(
    root / "hand/synthesis.onnx",
    f"https://raw.githubusercontent.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit/{revision}/docs/synthesis_network_52.onnx",
    "7d49bacb57e59dfc3a0e3d8dd5a81b20997667b76f36801d49b3f9839ed93c2c",
)
fetch(
    root / "whisper/turbo.bin",
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin?download=true",
    "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
)
archive = root.parent / "build/vulkan.zip"
fetch(
    root / "whisper/vad.onnx",
    "https://raw.githubusercontent.com/snakers4/silero-vad/v6.2/src/silero_vad/data/silero_vad.onnx",
    "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
)
for name, digest in {
    "encoder.int8.onnx": "75746d7d8c3c386eb12e4a853f97bc821c577f2635aba078777ed3466c5dfd2f",
    "decoder.int8.onnx": "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5",
    "joiner.int8.onnx": "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98",
    "tokens.txt": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
}.items():
    fetch(
        root / "parakeet" / name,
        f"https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/{name}?download=1",
        digest,
    )

fetch(
    archive,
    "https://api.nuget.org/v3-flatcontainer/whisper.net.runtime.vulkan/1.9.6/whisper.net.runtime.vulkan.1.9.6.nupkg",
    "d2fcb589269d1a70ae164f1402adba977aad3504579dfb50fe993674527be11e",
)
with ZipFile(archive) as runtime:
    for name in runtime.namelist():
        if name.startswith("build/win-x64/") and name.endswith(".dll"):
            (root / "whisper" / Path(name).name).write_bytes(runtime.read(name))
for lang in ("de", "en"):
    print(
        get_model_for_language(
            lang,
            ModelArch.SMALL_STREAMING,
            cache_root=root,
            on_progress=lambda *_: None,
        )
    )
print(get_diarization_model(cache_root=root))
