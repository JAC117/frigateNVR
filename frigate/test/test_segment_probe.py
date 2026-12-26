"""Recording segments are probed with a single ffprobe."""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from frigate.util.media import parse_segment_probe, probe_segment

PROBE = {
    "packets": [
        {
            "codec_type": "video",
            "stream_index": 0,
            "pts_time": "0.000000",
            "duration_time": "0.066667",
            "flags": "K__",
        },
        {
            "codec_type": "audio",
            "stream_index": 1,
            "pts_time": "0.000000",
            "duration_time": "0.064000",
            "flags": "K__",
        },
        {
            "codec_type": "video",
            "stream_index": 0,
            "pts_time": "2.000000",
            "duration_time": "0.066667",
            "flags": "K__",
        },
    ],
    "streams": [
        {"codec_name": "hevc", "codec_type": "video", "width": 1920, "height": 1080},
        {"codec_name": "aac", "codec_type": "audio", "sample_rate": "16000"},
    ],
    "format": {"duration": "10.005000"},
}
PROBED = {
    "has_valid_video": True,
    "width": 1920,
    "height": 1080,
    "duration": 10.005,
    "video_codec": "hevc",
    "has_audio": True,
    "audio_rate": 16000,
    "audio_codec": "aac",
    "keyframes": [0, 2000],
    "audio_duration": 0.064,
}


def _process(output: bytes = b"", returncode: int | None = 0) -> MagicMock:
    """Build a finished ffprobe, or one that hangs if it has no return code."""
    process = MagicMock(returncode=returncode)

    async def communicate() -> tuple[bytes, bytes]:
        if process.returncode is None and not process.kill.called:
            await asyncio.sleep(60)

        return output, b""

    process.communicate = communicate
    return process


class TestProbeSegment(unittest.IsolatedAsyncioTestCase):
    async def _probe(self, process: MagicMock) -> tuple[dict, AsyncMock, AsyncMock]:
        """Probe a segment, returning the result and the mocks behind it."""
        spawn = AsyncMock(return_value=process)
        fallback = AsyncMock(return_value={"has_valid_video": True, "duration": 9.0})

        with (
            patch("frigate.util.media.asyncio.create_subprocess_exec", spawn),
            patch("frigate.util.media.get_video_properties", fallback),
        ):
            return await probe_segment(MagicMock(), "/tmp/a.mp4"), spawn, fallback

    async def test_everything_comes_from_one_process(self) -> None:
        result, spawn, fallback = await self._probe(
            _process(json.dumps(PROBE).encode())
        )

        self.assertEqual(result, PROBED)
        spawn.assert_awaited_once()
        fallback.assert_not_awaited()

    async def test_unreadable_segment_falls_back_without_an_index(self) -> None:
        """A damaged segment is kept if another probe can still read it."""
        for name, process in (
            ("ffprobe failed", _process(json.dumps(PROBE).encode(), returncode=1)),
            ("no output", _process(b"")),
            ("no video", _process(json.dumps({**PROBE, "streams": []}).encode())),
            ("no duration", _process(json.dumps({**PROBE, "format": {}}).encode())),
        ):
            with self.subTest(name):
                result, _, fallback = await self._probe(process)

                fallback.assert_awaited_once()
                self.assertEqual(
                    result,
                    {
                        "has_valid_video": True,
                        "duration": 9.0,
                        "keyframes": None,
                        "audio_duration": None,
                    },
                )

    async def test_hung_ffprobe_is_killed(self) -> None:
        process = _process(returncode=None)
        wait_for = asyncio.wait_for

        with patch(
            "frigate.util.media.asyncio.wait_for",
            lambda awaitable, timeout: wait_for(awaitable, 0.01),
        ):
            result, _, fallback = await self._probe(process)

        process.kill.assert_called_once()
        fallback.assert_awaited_once()
        self.assertIsNone(result["keyframes"])


class TestParseSegmentProbe(unittest.TestCase):
    def test_segment_without_audio(self) -> None:
        probe = {
            **PROBE,
            "packets": PROBE["packets"][:1],
            "streams": PROBE["streams"][:1],
        }

        result = parse_segment_probe(json.dumps(probe).encode())

        self.assertEqual(
            result,
            {
                **PROBED,
                "has_audio": False,
                "audio_rate": None,
                "audio_codec": None,
                "keyframes": [0],
                "audio_duration": 0.0,
            },
        )

    def test_first_stream_of_each_type_is_used(self) -> None:
        extra = [
            {"codec_name": "mjpeg", "codec_type": "video", "width": 1, "height": 1},
            {"codec_name": "opus", "codec_type": "audio", "sample_rate": "48000"},
        ]
        probe = {**PROBE, "streams": PROBE["streams"] + extra}

        self.assertEqual(parse_segment_probe(json.dumps(probe).encode()), PROBED)


if __name__ == "__main__":
    unittest.main()
