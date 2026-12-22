import unicodedata
from unittest.mock import Mock
import numpy as np
import pytest
from play_runtime.computer import resume_button

@pytest.fixture
def frame():
    return np.zeros((576, 960, 3), dtype=np.uint8)


@pytest.fixture
def ocr_rows():
    return [
        {
            "text": "게임 일시 정지 중",
            "x": 39, "y": 14, "w": 100, "h": 12,
        },
        {
            "text": "게임 재개",
            "x": 59, "y": 33, "w": 60, "h": 12,
        },
        {
            "text": "설정",
            "x": 74, "y": 58, "w": 30, "h": 12,
        },
    ]


def test_resume_button_valid(frame, ocr_rows):
    reader = Mock()
    reader.recognize_bgr.return_value = ocr_rows

    assert resume_button(frame, reader) == (480, 157)

    reader.recognize_bgr.assert_called_once()
    args, kwargs = reader.recognize_bgr.call_args
    assert args[0].shape == (82, 178)
    assert kwargs == {"upscale": 3}

@pytest.mark.parametrize("index", [0, 1, 2])
def test_resume_button_missing_label(frame, ocr_rows, index):
    reader = Mock()
    ocr_rows.pop(index)
    reader.recognize_bgr.return_value = ocr_rows

    assert resume_button(frame, reader) is None


@pytest.mark.parametrize("index", [0, 1, 2])
def test_resume_button_duplicate_label(frame, ocr_rows, index):
    reader = Mock()
    ocr_rows.append(ocr_rows[index].copy())
    reader.recognize_bgr.return_value = ocr_rows

    assert resume_button(frame, reader) is None


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("axis,offset", [("x", 20), ("y", 10)])
def test_resume_button_wrong_position(frame, ocr_rows, index, axis, offset):
    reader = Mock()
    ocr_rows[index][axis] += offset
    reader.recognize_bgr.return_value = ocr_rows

    assert resume_button(frame, reader) is None


@pytest.mark.parametrize("index", [0, 1, 2])
def test_resume_button_requires_exact_text(frame, ocr_rows, index):
    reader = Mock()
    ocr_rows[index]["text"] += "!"
    reader.recognize_bgr.return_value = ocr_rows

    assert resume_button(frame, reader) is None


def test_resume_button_unicode_and_spaces(frame, ocr_rows):
    reader = Mock()
    for row in ocr_rows:
        row["text"] = unicodedata.normalize(
            "NFD", "  " + row["text"].replace(" ", "	  ") + "  "
        )
    reader.recognize_bgr.return_value = ocr_rows

    assert resume_button(frame, reader) == (480, 157)


def test_resume_button_returns_detected_center(frame, ocr_rows):
    reader = Mock()
    ocr_rows[1]["x"] += 3
    ocr_rows[1]["y"] -= 2
    reader.recognize_bgr.return_value = ocr_rows

    assert resume_button(frame, reader) == (483, 155)


@pytest.mark.parametrize(
    "shape",
    [(1080, 1920, 3), (576, 960), (576, 960, 4), (960, 576, 3)],
)
def test_resume_button_wrong_frame(shape):
    reader = Mock()

    assert resume_button(np.zeros(shape, dtype=np.uint8), reader) is None
    reader.recognize_bgr.assert_not_called()


@pytest.mark.parametrize("results", [None, [], [{}], [{"text": None}]])
def test_resume_button_invalid_ocr(frame, results):
    reader = Mock()
    reader.recognize_bgr.return_value = results

    assert resume_button(frame, reader) is None


def test_resume_button_ocr_failure(frame):
    reader = Mock()
    reader.recognize_bgr.side_effect = RuntimeError("OCR failed")

    assert resume_button(frame, reader) is None
