"""The Android app (android/) against the desktop program that writes its files. The viewer
itself is tested by android/test/viewer.test.mjs, the app by android/smoke.sh (both in CI)."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from kstruct import RELEASE_VERSION, update
from kstruct.report import phone
from kstruct.ui import theme

ANDROID = Path(__file__).parents[1] / "android"
MAIN = ANDROID / "app" / "src" / "main"
VIEWER = MAIN / "assets" / "viewer"


@pytest.mark.parametrize("language", ["ko", "en"])
def test_the_example_is_in_the_present_format(language):
    """After a change of the format: uv run python packaging/make_phone_example.py"""
    header, _ = phone.read(MAIN / "assets" / f"example-{language}.ksr")
    assert header["version"] == phone.VERSION
    assert header["language"] == language
    assert header["results"][0]["verdict"] == "ok"
    assert (re.search("[가-힣]", str(header)) is not None) == (language == "ko")
    # the check on the emulator waits for this many triangles
    triangles = header["mesh"]["triangles"]["n"] // 3
    assert f"shown, {triangles} triangles" in (ANDROID / "smoke.sh").read_text("utf-8")


def test_the_viewer_reads_the_format_that_is_written():
    code = (VIEWER / "format.js").read_text("utf-8")
    assert re.search(r"VERSION = (\d+)", code)[1] == str(phone.VERSION)
    assert phone.MAGIC.decode()[:-1] in code


def test_the_app_cannot_send_anything():
    manifest = ET.parse(MAIN / "AndroidManifest.xml").getroot()
    assert not [e.tag for e in manifest if e.tag.startswith("uses-permission")]
    page = (VIEWER / "index.html").read_text("utf-8")
    assert "Content-Security-Policy" in page
    for file in VIEWER.iterdir():
        if file.suffix in (".html", ".js", ".css"):
            links = re.findall(r"(?:https?:)?//[\w-]+\.[\w./-]+", file.read_text("utf-8"))
            assert not [x for x in links if "w3.org" not in x], file.name


def test_the_app_looks_like_the_program():
    css = (VIEWER / "style.css").read_text("utf-8")
    light, dark = re.findall(r":root \{(.*?)\}", css, re.S)
    for block, colours, folder in (
        (light, theme.LIGHT, "values"),
        (dark, theme.DARK, "values-night"),
    ):
        for token in ("window", "surface", "text", "accent", "accent_text"):
            shown = re.search(rf"--{token.replace('_', '-')}: (#\w+)", block)[1]
            assert shown.lower() == getattr(colours, token).lower(), token
        xml = (MAIN / "res" / folder / "colors.xml").read_text("utf-8")
        for token in ("window", "surface"):
            assert f'name="{token}">{getattr(colours, token)}<' in xml


def test_the_app_carries_the_version_of_the_program():
    gradle = (ANDROID / "app" / "build.gradle").read_text("utf-8")
    pattern = re.search(r"=~ /(.+)/\)", gradle)[1]
    project = (ANDROID.parent / "pyproject.toml").read_text("utf-8")
    assert re.search(pattern, project)[1] == RELEASE_VERSION


def test_the_app_in_a_release_is_not_taken_for_an_installer():
    name = f"KStruct-{RELEASE_VERSION}.7-android.apk"
    release = update.Release("v9.9.9", "", "", "", [update.Asset(name, "")])
    for system, machine in (("Windows", "AMD64"), ("Darwin", "arm64"), ("Linux", "x86_64")):
        assert update.pick_installer(release, system, machine) is None


def test_both_languages_of_the_app_say_the_same():
    def strings(folder):
        root = ET.parse(MAIN / "res" / folder / "strings.xml").getroot()
        return {e.get("name"): e.text for e in root}

    english, korean = strings("values"), strings("values-ko")
    assert english.keys() == korean.keys()
    assert not any(re.search("[가-힣]", text) for text in english.values())


def test_no_signing_key_is_in_the_repository():
    assert not [p for p in ANDROID.rglob("*") if p.suffix in (".jks", ".keystore", ".p12")]
