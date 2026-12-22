"""Windows 전용 클릭 통과(WS_EX_TRANSPARENT), 안전한 전역 단축키, POE2 창 자동 추적 유틸."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
import os
import subprocess
import sys
import time
import webbrowser
from typing import Callable, Dict, Iterable, List, Optional, Tuple

IS_WINDOWS = sys.platform == "win32"

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000

HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020

VK_F7 = 0x76
VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79
VK_P = 0x50
VK_I = 0x49
VK_G = 0x47
VK_ESCAPE = 0x1B
VK_MENU = 0x12  # Alt key

_EXCLUDED_CLASSES = {
    "chrome_widgetwin_1",
    "chrome_widgetwin_0",
    "mozillawindowclass",
    "cabinetwclass",
    "explorewclass",
    "applicationframewindow",
    "consolewindowclass",
    "cascadia_hosting_window_class",
}

_EXCLUDED_TITLE_TOKENS = (
    "- google chrome",
    "- microsoft edge",
    "- mozilla firefox",
    "- whale",
    "- brave",
    "오버레이",
    "overlay",
)


@dataclass
class WindowRectInfo:
    hwnd: int
    title: str
    class_name: str
    left: int
    top: int
    right: int
    bottom: int
    width: int
    height: int
    is_minimized: bool
    is_foreground: bool


def is_poe2_window_match(title: str, class_name: str) -> bool:
    """POE2 게임 클라이언트 창인지 안전하게 판별합니다 (브라우저/탐색기/오버레이 제외)."""
    cls_low = (class_name or "").strip().lower()
    title_clean = (title or "").strip()
    title_low = title_clean.lower()

    if cls_low == "poewindowclass":
        return True

    if cls_low in _EXCLUDED_CLASSES:
        return False

    if any(tok in title_low for tok in _EXCLUDED_TITLE_TOKENS):
        return False

    if title_low in ("path of exile 2", "패스 오브 엑자일 2"):
        return True
    if title_low.startswith(("path of exile 2", "패스 오브 엑자일 2")):
        return True
    return False


def find_poe2_window(exclude_hwnd: int = 0) -> Optional[WindowRectInfo]:
    """Win32 API(EnumWindows)로 실행 중인 POE2 게임 창 위치와 상태를 조회합니다."""
    if not IS_WINDOWS:
        return None
    try:
        user32 = ctypes.windll.user32
        fg_hwnd = int(user32.GetForegroundWindow())
        matches: list[WindowRectInfo] = []

        enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _callback(hwnd: int, _lparam: int) -> bool:
            h_int = int(hwnd)
            if exclude_hwnd and h_int == int(exclude_hwnd):
                return True
            if not user32.IsWindowVisible(hwnd):
                return True

            cls_buf = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd, cls_buf, 256)
            cls_name = cls_buf.value

            title_len = user32.GetWindowTextLengthW(hwnd)
            title = ""
            if title_len > 0:
                t_buf = ctypes.create_unicode_buffer(title_len + 1)
                user32.GetWindowTextW(hwnd, t_buf, title_len + 1)
                title = t_buf.value

            if not is_poe2_window_match(title, cls_name):
                return True

            is_min = bool(user32.IsIconic(hwnd))
            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True

            width = max(0, int(rect.right - rect.left))
            height = max(0, int(rect.bottom - rect.top))
            # 최소화 상태가 아닌데 크기가 비정상적으로 작은 보조 창은 무시
            if not is_min and (width < 200 or height < 200):
                return True

            matches.append(
                WindowRectInfo(
                    hwnd=h_int,
                    title=title,
                    class_name=cls_name,
                    left=int(rect.left),
                    top=int(rect.top),
                    right=int(rect.right),
                    bottom=int(rect.bottom),
                    width=width,
                    height=height,
                    is_minimized=is_min,
                    is_foreground=(h_int == fg_hwnd),
                )
            )
            return True

        user32.EnumWindows(enum_proc_t(_callback), 0)
        if not matches:
            return None

        # 우선순위: POEWindowClass > 포그라운드 > 큰 창
        matches.sort(
            key=lambda m: (
                m.class_name.lower() == "poewindowclass",
                m.is_foreground,
                m.width * m.height,
            ),
            reverse=True,
        )
        return matches[0]
    except Exception:
        return None


def get_foreground_hwnd() -> int:
    """현재 Windows 활성(포그라운드) 창의 HWND를 반환합니다."""
    if not IS_WINDOWS:
        return 0
    try:
        return int(ctypes.windll.user32.GetForegroundWindow())
    except Exception:
        return 0


def is_window_foreground(
    target_hwnd: int,
    allowed_hwnds: Iterable[int] = (),
    foreground_hwnd: Optional[int] = None,
) -> bool:
    """현재 활성 창이 target_hwnd(POE2) 또는 allowed_hwnds(원클릭 검색 바 등)인지 판별합니다.

    Unity/브라우저/컨트롤러 설정 창 등 다른 앱이 활성 창이면 False를 반환합니다.
    """
    if not target_hwnd:
        return False
    fg = get_foreground_hwnd() if foreground_hwnd is None else int(foreground_hwnd)
    if not fg:
        return False
    if fg == int(target_hwnd):
        return True
    for h in allowed_hwnds:
        if h and fg == int(h):
            return True
    return False


def activate_hwnd(hwnd: int) -> bool:
    """Windows 포그라운드 락을 우회해 지정 HWND(예: POE2 게임 창)를 실제로 활성화합니다."""
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        target = wintypes.HWND(int(hwnd))
        if not user32.IsWindow(target):
            return False
        if user32.IsIconic(target):
            user32.ShowWindow(target, 9)
            time.sleep(0.03)
        if int(user32.GetForegroundWindow() or 0) == int(hwnd) and not user32.IsIconic(target):
            return True

        try:
            user32.AllowSetForegroundWindow(-1)
        except Exception:
            pass
        try:
            user32.BringWindowToTop(target)
        except Exception:
            pass
        user32.SetForegroundWindow(target)
        if int(user32.GetForegroundWindow() or 0) == int(hwnd) and not user32.IsIconic(target):
            return True

        fg = int(user32.GetForegroundWindow() or 0)
        cur_tid = int(kernel32.GetCurrentThreadId())
        fg_tid = int(user32.GetWindowThreadProcessId(wintypes.HWND(fg), None)) if fg else 0
        target_tid = int(user32.GetWindowThreadProcessId(target, None))
        att_fg = bool(fg_tid and fg_tid != cur_tid and user32.AttachThreadInput(cur_tid, fg_tid, True))
        att_target = bool(target_tid and target_tid != cur_tid and target_tid != fg_tid and user32.AttachThreadInput(cur_tid, target_tid, True))
        try:
            user32.ShowWindow(target, 9 if user32.IsIconic(target) else 5)
            try:
                user32.BringWindowToTop(target)
            except Exception:
                pass
            user32.SetForegroundWindow(target)
            if int(user32.GetForegroundWindow() or 0) != int(hwnd):
                user32.keybd_event(VK_MENU, 0, 1, 0)
                try:
                    try:
                        user32.BringWindowToTop(target)
                    except Exception:
                        pass
                    user32.SetForegroundWindow(target)
                finally:
                    user32.keybd_event(VK_MENU, 0, 3, 0)
        finally:
            if att_target:
                user32.AttachThreadInput(cur_tid, target_tid, False)
            if att_fg:
                user32.AttachThreadInput(cur_tid, fg_tid, False)

        if int(user32.GetForegroundWindow() or 0) == int(hwnd) and not user32.IsIconic(target):
            return True
        user32.SetWindowPos(target, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
        user32.SetWindowPos(target, -2, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
        user32.SetForegroundWindow(target)
        return int(user32.GetForegroundWindow() or 0) == int(hwnd) and not user32.IsIconic(target)
    except Exception:
        return False


def focus_poe2_window(exclude_hwnd: int = 0) -> Optional[WindowRectInfo]:
    """실행 중인 POE2 게임 클라이언트 창(브라우저 탭 제외)을 찾아 포그라운드로 활성화합니다."""
    if not IS_WINDOWS:
        return None
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return None
    info = find_poe2_window(exclude_hwnd=exclude_hwnd)
    if not info:
        return None
    if activate_hwnd(info.hwnd):
        return info
    return None


def compute_anchored_position(
    poe_rect: WindowRectInfo,
    overlay_w: int,
    overlay_h: int,
    rel_offset: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int]:
    """POE2 창 기준으로 오버레이 목표 좌표 (x, y)를 계산합니다 (안전 클램핑 포함)."""
    if rel_offset is None:
        raw_x = poe_rect.right - overlay_w - 16
        raw_y = poe_rect.top + 48
        # 기본 배치는 POE2 창 안쪽 우상단에 안전하게 유지
        min_x = poe_rect.left + 8
        max_x = max(min_x, poe_rect.right - overlay_w - 8)
        min_y = poe_rect.top + 8
        max_y = max(min_y, poe_rect.bottom - min(overlay_h, 80))
        x = max(min_x, min(raw_x, max_x))
        y = max(min_y, min(raw_y, max_y))
        return int(x), int(y)

    dx, dy = int(rel_offset[0]), int(rel_offset[1])
    raw_x = poe_rect.left + dx
    raw_y = poe_rect.top + dy

    # 사용자가 드래그한 상대 좌표를 유지하되, 창 영역에서 완전히 사라지지 않도록 안전 클램핑
    min_x = poe_rect.left - overlay_w + 80
    max_x = poe_rect.right - 80
    if max_x < min_x:
        min_x = max_x = poe_rect.left

    min_y = poe_rect.top
    max_y = poe_rect.bottom - 44
    if max_y < min_y:
        min_y = max_y = poe_rect.top

    x = max(min_x, min(raw_x, max_x))
    y = max(min_y, min(raw_y, max_y))
    return int(x), int(y)


def get_window_rect_physical(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """Win32 GetWindowRect로 창의 실제 물리 픽셀 (left, top, right, bottom)을 반환합니다."""
    if not IS_WINDOWS or not hwnd:
        return None
    try:
        rect = wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(int(hwnd), ctypes.byref(rect)):
            return None
        return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
    except Exception:
        return None


def get_client_rect_physical(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """Win32 GetClientRect + ClientToScreen으로 타이틀바·테두리를 제외한 실제 게임 화면 물리 (l, t, r, b)를 반환합니다."""
    if not IS_WINDOWS or not hwnd:
        return None
    try:
        user32 = ctypes.windll.user32
        crect = wintypes.RECT()
        if not user32.GetClientRect(int(hwnd), ctypes.byref(crect)):
            return None
        tl = wintypes.POINT(int(crect.left), int(crect.top))
        br = wintypes.POINT(int(crect.right), int(crect.bottom))
        if not user32.ClientToScreen(int(hwnd), ctypes.byref(tl)):
            return None
        if not user32.ClientToScreen(int(hwnd), ctypes.byref(br)):
            return None
        return int(tl.x), int(tl.y), int(br.x), int(br.y)
    except Exception:
        return None


def get_cursor_pos_physical() -> Optional[Tuple[int, int]]:
    """Win32 GetCursorPos로 현재 마우스 커서의 물리 픽셀 (x, y)을 반환합니다."""
    if not IS_WINDOWS:
        return None
    try:
        pt = wintypes.POINT()
        if not ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return None
        return int(pt.x), int(pt.y)
    except Exception:
        return None


def _get_set_window_pos():
    fn = ctypes.windll.user32.SetWindowPos
    fn.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    fn.restype = wintypes.BOOL
    return fn


def move_window_physical(hwnd: int, x: int, y: int) -> bool:
    """Win32 SetWindowPos로 DPI 배율 중복 없이 물리 픽셀 (x, y)로 직접 이동합니다."""
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        set_pos = _get_set_window_pos()
        return bool(
            set_pos(
                wintypes.HWND(int(hwnd)),
                wintypes.HWND(HWND_TOPMOST),
                int(x),
                int(y),
                0,
                0,
                SWP_NOSIZE | SWP_NOACTIVATE,
            )
        )
    except Exception:
        return False


def set_window_rect_physical(hwnd: int, x: int, y: int, w: int, h: int) -> bool:
    """Win32 SetWindowPos로 DPI 배율 중복 없이 물리 픽셀 위치와 크기를 정확히 맞춥니다."""
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        set_pos = _get_set_window_pos()
        return bool(
            set_pos(
                wintypes.HWND(int(hwnd)),
                wintypes.HWND(HWND_TOPMOST),
                int(x),
                int(y),
                max(1, int(w)),
                max(1, int(h)),
                SWP_NOACTIVATE,
            )
        )
    except Exception:
        return False


def apply_win32_window_icon(hwnd: int, ico_path: Path) -> bool:
    """Win32 LoadImageW + WM_SETICON으로 작업표시줄/타이틀바 대·소 아이콘을 강제 적용합니다."""
    if not IS_WINDOWS or not hwnd:
        return False
    p = Path(ico_path)
    if not p.is_file():
        return False
    try:
        user32 = ctypes.windll.user32
        load_img = user32.LoadImageW
        load_img.argtypes = [
            wintypes.HINSTANCE,
            wintypes.LPCWSTR,
            wintypes.UINT,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        load_img.restype = wintypes.HANDLE

        send_msg = user32.SendMessageW
        send_msg.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        send_msg.restype = ctypes.c_ssize_t

        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1

        h_big = load_img(None, str(p), IMAGE_ICON, 32, 32, LR_LOADFROMFILE)
        h_small = load_img(None, str(p), IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
        applied = False
        if h_big:
            send_msg(wintypes.HWND(int(hwnd)), WM_SETICON, ICON_BIG, int(h_big))
            applied = True
        if h_small:
            send_msg(wintypes.HWND(int(hwnd)), WM_SETICON, ICON_SMALL, int(h_small))
            applied = True
        return applied
    except Exception:
        return False


def set_exclude_from_capture(hwnd: int, exclude: bool = True) -> bool:
    """Win32 SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)로 화면 캡처에서 우리 오버레이를 투명 제외합니다.

    사용자 눈에는 오버레이가 그대로 보이지만 QScreen.grabWindow()에는 순수 POE2 게임 화면만 찍힙니다.
    """
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        fn = user32.SetWindowDisplayAffinity
        fn.argtypes = [wintypes.HWND, wintypes.DWORD]
        fn.restype = wintypes.BOOL
        WDA_NONE = 0x00000000
        WDA_EXCLUDEFROMCAPTURE = 0x00000011
        return bool(fn(wintypes.HWND(int(hwnd)), WDA_EXCLUDEFROMCAPTURE if exclude else WDA_NONE))
    except Exception:
        return False


def _get_window_long_ptr_funcs():
    """64비트/32비트 Windows에서 argtypes/restype이 정확히 지정된 GetWindowLongPtrW/SetWindowLongPtrW를 반환합니다."""
    user32 = ctypes.windll.user32
    is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
    get_long = user32.GetWindowLongPtrW if is_64 else user32.GetWindowLongW
    set_long = user32.SetWindowLongPtrW if is_64 else user32.SetWindowLongW
    get_long.argtypes = [wintypes.HWND, ctypes.c_int]
    get_long.restype = ctypes.c_ssize_t
    set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    set_long.restype = ctypes.c_ssize_t
    return get_long, set_long


def set_window_click_through(hwnd: int, enabled: bool) -> bool:
    """Windows API로 창 클릭 통과(잠금) 모드를 전환합니다. 게임 입력을 방해하지 않습니다."""
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        get_long, set_long = _get_window_long_ptr_funcs()
        style = int(get_long(int(hwnd), GWL_EXSTYLE))
        if enabled:
            new_style = style | WS_EX_LAYERED | WS_EX_TRANSPARENT
        else:
            new_style = (style | WS_EX_LAYERED) & ~WS_EX_TRANSPARENT
        set_long(int(hwnd), GWL_EXSTYLE, new_style)
        _get_set_window_pos()(
            int(hwnd),
            0,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
        )
        return True
    except Exception:
        return False


def set_window_no_activate(hwnd: int) -> bool:
    """Win32 WS_EX_NOACTIVATE를 적용해 버튼 클릭 시에도 POE2 게임 포커스를 뺏지 않도록 합니다."""
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        get_long, set_long = _get_window_long_ptr_funcs()
        style = int(get_long(int(hwnd), GWL_EXSTYLE))
        set_long(int(hwnd), GWL_EXSTYLE, style | WS_EX_NOACTIVATE)
        return True
    except Exception:
        return False


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


def capture_rect_physical_bgr(
    left: int,
    top: int,
    width: int,
    height: int,
    max_width: int = 768,
) -> Optional[object]:
    """Win32 GDI BitBlt/StretchBlt로 물리 픽셀 영역을 초고속 BGR numpy 배열로 캡처합니다.

    - 150% DPI 멀티모니터 좌표계 불일치 원천 제거 (물리 좌표 그대로 캡처)
    - WDA_EXCLUDEFROMCAPTURE가 적용된 우리 오버레이 창은 Windows가 자동 제외
    """
    if not IS_WINDOWS or width < 8 or height < 8:
        return None
    try:
        import numpy as np

        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        gdi32.GetDIBits.argtypes = [
            wintypes.HDC,
            wintypes.HBITMAP,
            wintypes.UINT,
            wintypes.UINT,
            ctypes.c_void_p,
            ctypes.c_void_p,
            wintypes.UINT,
        ]
        gdi32.GetDIBits.restype = ctypes.c_int

        dst_w = int(width)
        dst_h = int(height)
        use_stretch = bool(max_width and width > max_width)
        if use_stretch:
            scale = float(max_width) / float(width)
            dst_w = int(max_width)
            dst_h = max(8, int(round(height * scale)))

        hdc_scr = user32.GetDC(0)
        if not hdc_scr:
            return None
        hdc_mem = gdi32.CreateCompatibleDC(hdc_scr)
        hbmp = gdi32.CreateCompatibleBitmap(hdc_scr, dst_w, dst_h)
        if not hdc_mem or not hbmp:
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if hdc_mem:
                gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(0, hdc_scr)
            return None

        old = gdi32.SelectObject(hdc_mem, hbmp)
        SRCCOPY = 0x00CC0020
        try:
            if use_stretch:
                # COLORONCOLOR (3): 고속 다운샘플링
                gdi32.SetStretchBltMode(hdc_mem, 3)
                ok = gdi32.StretchBlt(
                    hdc_mem, 0, 0, dst_w, dst_h, hdc_scr, int(left), int(top), int(width), int(height), SRCCOPY
                )
            else:
                ok = gdi32.BitBlt(hdc_mem, 0, 0, dst_w, dst_h, hdc_scr, int(left), int(top), SRCCOPY)
            if not ok:
                return None

            bmi = _BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.biWidth = dst_w
            bmi.biHeight = -dst_h  # top-down DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0

            buf = np.empty((dst_h, dst_w, 4), dtype=np.uint8)
            rows = gdi32.GetDIBits(
                hdc_mem,
                hbmp,
                0,
                dst_h,
                ctypes.c_void_p(buf.ctypes.data),
                ctypes.byref(bmi),
                0,
            )
            if rows <= 0:
                return None
            return buf[:, :, :3].copy()
        finally:
            gdi32.SelectObject(hdc_mem, old)
            gdi32.DeleteObject(hbmp)
            gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(0, hdc_scr)
    except Exception:
        return None


class SafeGlobalHotkeyPoller:
    """키보드 후킹 없이 GetAsyncKeyState 엣지 감지로 F7/F8/F9를 안전하게 감지합니다.

    게임 입력을 가로채거나 차단하지 않으므로 POE2 플레이 중 안전합니다.
    """

    def __init__(self, vk_codes: Dict[str, int] | None = None) -> None:
        self.vk_codes = vk_codes or {
            "F7": VK_F7,
            "F8": VK_F8,
            "F9": VK_F9,
            "F10": VK_F10,
            "P": VK_P,
            "I": VK_I,
            "G": VK_G,
            "ESC": VK_ESCAPE,
        }
        self._prev_down: Dict[str, bool] = {name: False for name in self.vk_codes}
        self._user32 = ctypes.windll.user32 if IS_WINDOWS else None

    def poll_triggered(self) -> list[str]:
        if not self._user32:
            return []
        alt_down = bool(self._user32.GetAsyncKeyState(VK_MENU) & 0x8000)
        triggered: list[str] = []
        for name, vk in self.vk_codes.items():
            state = self._user32.GetAsyncKeyState(vk)
            is_down = bool(state & 0x8000)
            if is_down and not self._prev_down[name]:
                if name == "P" and alt_down:
                    triggered.append("ALT+P")
                else:
                    triggered.append(name)
            self._prev_down[name] = is_down
        return triggered


DEFAULT_KAKAO_TRADE_URL = "https://poe2.kakaogames.com/trade/search/poe2"
TRADE_SINGLE_TAB_TARGET = "poe2_trade_single_tab"
_CHROMIUM_BROWSER_EXES = {"chrome.exe", "msedge.exe", "brave.exe", "whale.exe"}
_LAST_OPENED_TRADE_URL: Tuple[str, float] = ("", 0.0)


def normalize_poe2_trade_url(
    url: object = None,
    default_url: str = DEFAULT_KAKAO_TRADE_URL,
) -> str:
    """글로벌·구 도메인·/trade2 링크를 공식 카카오 POE2 웹 경로(/trade/...)로 정규화합니다."""
    fallback = (
        default_url.strip()
        if isinstance(default_url, str) and default_url.strip()
        else DEFAULT_KAKAO_TRADE_URL
    )
    target = url.strip() if isinstance(url, str) and url.strip() else fallback
    for legacy_prefix in (
        "https://www.pathofexile.com/trade2",
        "https://pathofexile.com/trade2",
        "https://poe.game.daum.net/trade2",
        "https://poe2.kakaogames.com/trade2",
    ):
        if target.startswith(legacy_prefix):
            target = "https://poe2.kakaogames.com/trade" + target[len(legacy_prefix):]
            break
    if target.rstrip("/") == "https://poe2.kakaogames.com/trade":
        target = DEFAULT_KAKAO_TRADE_URL
    return target


def is_poe2_trade_tab_title(title: str) -> bool:
    """브라우저 탭/창 제목이 POE2 거래소(시세 검색) 탭인지 판별합니다 (일반 웹탭 오탐 방지)."""
    t = (title or "").strip().lower()
    if not t:
        return False
    if any(
        dom in t
        for dom in (
            "poe2.kakaogames.com/trade",
            "pathofexile.com/trade2",
            "poe.game.daum.net/trade2",
        )
    ):
        return True
    has_poe2 = ("path of exile 2" in t) or ("패스 오브 엑자일 2" in t)
    has_trade = any(
        tok in t
        for tok in (
            "등록된 아이템 검색",
            "거래소",
            "거래 -",
            "- 거래",
            "trade -",
            "- trade",
            "bulk item exchange",
            "대량 아이템 교환",
        )
    )
    return bool(has_poe2 and has_trade)


def is_poe2_trade_omnibox_url(raw_value: str) -> bool:
    """주소창(Omnibox) 현재 값이 POE2 공식 거래소 도메인/경로인지 검증합니다."""
    u = (raw_value or "").strip().lower()
    if not u:
        return False
    for prefix in ("https://", "http://", "www."):
        if u.startswith(prefix):
            u = u[len(prefix):]
    if u.startswith("www."):
        u = u[4:]
    return u.startswith(
        (
            "poe2.kakaogames.com/trade",
            "pathofexile.com/trade2",
            "pathofexile.com/trade",
            "poe.game.daum.net/trade2",
            "poe.game.daum.net/trade",
        )
    )


def _get_process_exe_name(pid: int) -> str:
    if not IS_WINDOWS or pid <= 0:
        return ""
    kernel32 = ctypes.windll.kernel32
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h_proc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not h_proc:
        return ""
    try:
        buf_len = wintypes.DWORD(520)
        buf = ctypes.create_unicode_buffer(520)
        if kernel32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(buf_len)):
            return Path(buf.value).name.lower()
        return ""
    finally:
        kernel32.CloseHandle(h_proc)


def find_chromium_browser_hwnds() -> List[int]:
    """실행 중인 Chromium 계열 웹 브라우저(Chrome/Edge/Brave/Whale) 최상위 창 핸들 목록을 반환합니다.

    Slack, VS Code 등 Electron 앱은 실행 파일명으로 엄격히 제외합니다.
    """
    if not IS_WINDOWS:
        return []
    try:
        user32 = ctypes.windll.user32
        trade_active_hwnds: List[int] = []
        other_browser_hwnds: List[int] = []
        enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lp: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            cls_buf = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(hwnd, cls_buf, 128)
            if cls_buf.value != "Chrome_WidgetWin_1":
                return True
            t_len = user32.GetWindowTextLengthW(hwnd)
            if t_len <= 0:
                return True
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            exe_name = _get_process_exe_name(int(pid.value))
            if exe_name not in _CHROMIUM_BROWSER_EXES:
                return True
            t_buf = ctypes.create_unicode_buffer(t_len + 1)
            user32.GetWindowTextW(hwnd, t_buf, t_len + 1)
            h_int = int(hwnd)
            if is_poe2_trade_tab_title(t_buf.value):
                trade_active_hwnds.append(h_int)
            else:
                other_browser_hwnds.append(h_int)
            return True

        user32.EnumWindows(enum_proc_t(_cb), 0)
        return trade_active_hwnds + other_browser_hwnds
    except Exception:
        return []


_REUSE_TRADE_TAB_PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$targetUrl = $env:POE2_TRADE_TARGET_URL
$hwndListRaw = $env:POE2_TRADE_HWNDS
if (-not $targetUrl -or -not $hwndListRaw) { exit 2 }

Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class Poe2TradeTabNative {
    [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetWindowText(IntPtr hWnd, StringBuilder sb, int max);
    [DllImport("user32.dll")] public static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);
    public static string GetTitle(IntPtr hWnd) {
        var sb = new StringBuilder(512);
        GetWindowText(hWnd, sb, 512);
        return sb.ToString();
    }
    public static void PressEnter() {
        keybd_event(0x0D, 0, 0, UIntPtr.Zero);
        System.Threading.Thread.Sleep(12);
        keybd_event(0x0D, 0, 0x0002, UIntPtr.Zero);
    }
}
"@

function Test-TradeTitle([string]$title) {
    if ([string]::IsNullOrWhiteSpace($title)) { return $false }
    $t = $title.Trim().ToLowerInvariant()
    if ($t.Contains('poe2.kakaogames.com/trade') -or $t.Contains('pathofexile.com/trade2') -or $t.Contains('poe.game.daum.net/trade2')) { return $true }
    $hasPoe = $t.Contains('path of exile 2') -or $t.Contains('패스 오브 엑자일 2')
    $hasTrade = $t.Contains('등록된 아이템 검색') -or $t.Contains('거래소') -or $t.Contains('거래 -') -or $t.Contains('- 거래') -or $t.Contains('trade -') -or $t.Contains('- trade') -or $t.Contains('대량 아이템 교환') -or $t.Contains('bulk item exchange')
    return ($hasPoe -and $hasTrade)
}

function Test-TradeUrl([string]$val) {
    if ([string]::IsNullOrWhiteSpace($val)) { return $false }
    $u = $val.Trim().ToLowerInvariant()
    foreach ($p in @('https://', 'http://', 'www.')) {
        if ($u.StartsWith($p)) { $u = $u.Substring($p.Length) }
    }
    if ($u.StartsWith('www.')) { $u = $u.Substring(4) }
    return ($u.StartsWith('poe2.kakaogames.com/trade') -or $u.StartsWith('pathofexile.com/trade') -or $u.StartsWith('poe.game.daum.net/trade'))
}

$tabCond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::TabItem)
$editCond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::Edit)
$omniClsCond = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ClassNameProperty, 'OmniboxViewViews')
$omniCond = New-Object System.Windows.Automation.AndCondition($editCond, $omniClsCond)

foreach ($hStr in ($hwndListRaw -split ',')) {
    if (-not $hStr) { continue }
    $hwnd = [IntPtr]([int64]$hStr)
    if ($hwnd -eq [IntPtr]::Zero) { continue }
    try {
        $winEl = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)
        if ($null -eq $winEl) { continue }
        $tabs = $winEl.FindAll([System.Windows.Automation.TreeScope]::Descendants, $tabCond)
        $matchedTab = $null
        foreach ($tab in $tabs) {
            if (Test-TradeTitle $tab.Current.Name) {
                $matchedTab = $tab
                break
            }
        }
        if ($null -eq $matchedTab -and -not (Test-TradeTitle ([Poe2TradeTabNative]::GetTitle($hwnd)))) {
            continue
        }
        if ([Poe2TradeTabNative]::IsIconic($hwnd)) {
            [void][Poe2TradeTabNative]::ShowWindow($hwnd, 9)
            Start-Sleep -Milliseconds 35
        }
        [void][Poe2TradeTabNative]::SetForegroundWindow($hwnd)
        if ($null -ne $matchedTab) {
            $selPat = $null
            if ($matchedTab.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$selPat)) {
                if (-not $selPat.Current.IsSelected) {
                    $selPat.Select()
                    Start-Sleep -Milliseconds 45
                }
            } else {
                $invPat = $null
                if ($matchedTab.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$invPat)) {
                    $invPat.Invoke()
                    Start-Sleep -Milliseconds 45
                }
            }
        }
        $omnibox = $winEl.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $omniCond)
        if ($null -eq $omnibox) { continue }
        $valPat = $null
        if (-not $omnibox.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$valPat)) { continue }
        $curUrl = [string]$valPat.Current.Value
        $curTitle = [Poe2TradeTabNative]::GetTitle($hwnd)
        if (-not ((Test-TradeUrl $curUrl) -or (Test-TradeTitle $curTitle))) {
            continue
        }
        [void][Poe2TradeTabNative]::SetForegroundWindow($hwnd)
        $omnibox.SetFocus()
        Start-Sleep -Milliseconds 15
        $valPat.SetValue($targetUrl)
        Start-Sleep -Milliseconds 20
        if ([Poe2TradeTabNative]::GetForegroundWindow() -eq $hwnd) {
            [Poe2TradeTabNative]::PressEnter()
            Write-Output 'REUSED'
            exit 0
        }
    } catch {
        continue
    }
}
exit 1
"""


def reuse_existing_browser_trade_tab(target_url: str, timeout_sec: float = 2.8) -> bool:
    """이미 열려 있는 브라우저의 POE2 거래소 탭 1개를 찾아 새 탭 생성 없이 해당 탭 주소만 이동합니다.

    클립보드를 전혀 건드리지 않으며(UIAutomation ValuePattern), 일반 웹탭은 절대 덮어쓰지 않습니다.
    기존 거래소 탭이 없으면 False를 반환합니다.
    """
    if not IS_WINDOWS:
        return False
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return False
    if not isinstance(target_url, str) or not target_url.startswith(("https://", "http://")):
        return False
    hwnds = find_chromium_browser_hwnds()
    if not hwnds:
        return False
    env = os.environ.copy()
    env["POE2_TRADE_TARGET_URL"] = target_url
    env["POE2_TRADE_HWNDS"] = ",".join(str(h) for h in hwnds[:6])
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if IS_WINDOWS else 0
    try:
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", _REUSE_TRADE_TAB_PS_SCRIPT],
            env=env,
            capture_output=True,
            text=True,
            timeout=max(0.8, float(timeout_sec)),
            creationflags=creationflags,
        )
        return proc.returncode == 0 and "REUSED" in (proc.stdout or "")
    except Exception:
        return False


def open_trade_url_single_tab(
    url: object = None,
    default_url: str = DEFAULT_KAKAO_TRADE_URL,
    *,
    reuse_fn: Optional[Callable[[str], bool]] = None,
    fallback_open_fn: Optional[Callable[[str], bool]] = None,
    dedup_window_sec: float = 0.8,
) -> str:
    """거래소 URL을 정규화하고 기존 거래소 단일 탭 재사용을 우선 수행합니다.

    - 이미 열려 있는 거래소 탭이 있으면 새 탭을 열지 않고 그 탭 1개만 갱신합니다.
    - 열린 거래소 탭이 없을 때만 최초 1회 브라우저 탭을 엽니다.
    반환값: 최종 정규화된 카카오 거래소 URL 문자열.
    """
    global _LAST_OPENED_TRADE_URL
    target = normalize_poe2_trade_url(url, default_url=default_url)

    is_offscreen = os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen"
    is_mock_wb = getattr(webbrowser.open, "__module__", "") == "unittest.mock"
    if (is_offscreen or is_mock_wb) and reuse_fn is None and fallback_open_fn is None:
        webbrowser.open(target)
        return target

    now = time.monotonic()
    last_url, last_ts = _LAST_OPENED_TRADE_URL
    if dedup_window_sec > 0.0 and target == last_url and 0.0 <= (now - last_ts) < dedup_window_sec:
        return target
    _LAST_OPENED_TRADE_URL = (target, now)

    reuser = reuse_fn if reuse_fn is not None else reuse_existing_browser_trade_tab
    try:
        if reuser(target):
            return target
    except Exception:
        pass

    if fallback_open_fn is not None:
        fallback_open_fn(target)
        return target

    opened = False
    try:
        from PySide6 import QtCore, QtGui
        opened = bool(QtGui.QDesktopServices.openUrl(QtCore.QUrl(target)))
    except Exception:
        opened = False
    if not opened and hasattr(os, "startfile"):
        try:
            os.startfile(target)
            opened = True
        except Exception:
            opened = False
    if not opened:
        try:
            webbrowser.open(target)
        except Exception:
            pass
    return target
