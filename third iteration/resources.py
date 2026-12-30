"""Локальный кэш проверенных файлов EEG-Arena и REVE."""

import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
DATA_URL = (
    "https://modelscope.cn/datasets/orangeeg/eeg-arena/resolve/"
    "44b26fc69aa09b5da31228020830e95050000a20/caches/reve/figshare_stroke/"
    "motor_imagery_left_right_2class/event_motor_imagery_left_right_2class_"
    "tmax4.0_tmin1.0_reve_ceegmax_30-c21e122b.hdf5"
)
REVISIONS = {
    "reve-base": "33841986f6cc1438d9dcdbca5a2137d60f6007d9",
    "reve-positions": "befa5b57a455b77cf302daf610c2e9ed8140bace",
}
SHA256 = {
    "reve-base/config.json": "5b74a19202d1aaa5d1814b26b720e4184cd0047f28a672834d390318eed05945",
    "reve-base/configuration_reve.py": "8abbf691a2de914dccb692aa42b987d20815b52dc0642b0db1fd216df4ccbbfb",
    "reve-base/modeling_reve.py": "207a9c51218d806ab317eabf4eb6d3234eabe887f48e541ef5580c4b9b45359f",
    "reve-base/model.safetensors": "8ecc650619598748286c2457f81f5c6bd12e8bb59db44f7b02af1955c44de8fe",
    "reve-base/LICENSE": "cda77c38a1fcf002009678642608748f221458f83bc5ee3944f1e0c83939cd96",
    "reve-positions/config.json": "8e89acf4d27cf1d24815add8df771e6cf138b68846e60796db57e36f1ec8d6f8",
    "reve-positions/model.safetensors": "4b793820b9df0998667deb6c8ce2dbb86b38221d5165c1844bc4971941b13f13",
}


def fetch(name, url, expected):
    path = CACHE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        candidate = path
    else:
        candidate = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=120) as remote, candidate.open("wb") as file:
            shutil.copyfileobj(remote, file)
    with candidate.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"Не совпадает SHA-256 файла {candidate}")
    if candidate != path:
        candidate.replace(path)
    return path


def stroke_data():
    return fetch("stroke-reve.hdf5", DATA_URL,
                 "054254ee267660f9a875cb4fe4e4ae019620a0d7c10d8f3fa0eca93f3d929c02")


def reve_files():
    for path, digest in SHA256.items():
        model, name = path.split("/")
        url = f"https://huggingface.co/brain-bzh/{model}/resolve/{REVISIONS[model]}/{name}"
        fetch(path, url, digest)
    return CACHE / "reve-base", CACHE / "reve-positions"
