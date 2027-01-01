param([Parameter(Mandatory)][string]$StateDir, [Parameter(Mandatory)][long]$GameHwnd, [Parameter(Mandatory)][int]$GamePid, [Parameter(Mandatory)][int]$OwnerPid, [switch]$GuidedOnly, [string]$ApprovedBindingHash, [string]$InputOptionStep)
if ($InputOptionStep -and (-not $GuidedOnly -or $InputOptionStep -cnotin 'open','input','selector','point_wasd','wasd','apply','close','restore_selector','restore_mouse','point_stash','open_stash','point_close','close_stash','point_device','open_device','point_atlas_close','close_atlas','move_up','move_down','move_left','move_right','point_node','select_node','point_inventory_close','close_inventory')) { throw 'INVALID_OPTION_MODE' }
$PreferredPort = 47842
$ErrorActionPreference = 'Stop'
$owner = Get-Process -Id $OwnerPid
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
$StateFile = Join-Path $StateDir 'worker.json'
$ShotDir = Join-Path $StateDir 'reflex_live_frames'
New-Item -ItemType Directory -Force -Path $ShotDir | Out-Null
$csCode = @'
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

public static class AgComputerUseNative
{
    private static readonly object inputGate = new object();
    private static volatile bool emergencyStopped;
    public static bool EmergencyStopped
    {
        get { return emergencyStopped; }
        set
        {
            if (value) emergencyStopped = true;
            lock (inputGate) emergencyStopped = value;
        }
    }
    public static volatile bool OverlayActive = false;
    public static volatile bool CursorApplied = false;
    public static long IgnoreEscUntilTicks = 0;
    public static long LastActivityTicks = 0;
    private static volatile bool watching;
    [DllImport("user32.dll")]
    public static extern IntPtr GetForegroundWindow();

    [DllImport("user32.dll")]
    private static extern bool SetProcessDPIAware();

    [DllImport("user32.dll")]
    private static extern bool SetProcessDpiAwarenessContext(IntPtr value);

    [DllImport("user32.dll")]
    private static extern int GetSystemMetrics(int nIndex);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool EnumDisplayMonitors(IntPtr hdc, IntPtr lprcClip, MonitorEnumProc lpfnEnum, IntPtr dwData);
    [return: MarshalAs(UnmanagedType.Bool)]
    private delegate bool MonitorEnumProc(IntPtr hMonitor, IntPtr hdcMonitor, ref RECT lprcMonitor, IntPtr dwData);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetMonitorInfoW(IntPtr hMonitor, ref MONITORINFO lpmi);

    [DllImport("user32.dll")]
    private static extern short GetAsyncKeyState(int vKey);

    [DllImport("user32.dll")]
    private static extern bool SetCursorPos(int X, int Y);

    [DllImport("user32.dll")]
    private static extern bool GetCursorPos(out POINT lpPoint);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern uint SendInput(uint nInputs, INPUT[] pInputs, int cbSize);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
    [return: MarshalAs(UnmanagedType.Bool)]
    private delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool IsWindowVisible(IntPtr hWnd);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(IntPtr hWnd, StringBuilder lpString, int nMaxCount);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowTextLength(IntPtr hWnd);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);

    [DllImport("user32.dll")]
    private static extern bool GetClientRect(IntPtr hWnd, out RECT lpRect);

    [DllImport("user32.dll")]
    private static extern bool ScreenToClient(IntPtr hWnd, ref POINT point);

    [DllImport("user32.dll")]
    private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);

    [DllImport("user32.dll")]
    private static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);

    [DllImport("user32.dll")]
    private static extern bool SetForegroundWindow(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern bool BringWindowToTop(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern bool AllowSetForegroundWindow(int dwProcessId);

    [DllImport("user32.dll")]
    private static extern bool AttachThreadInput(uint idAttach, uint idAttachTo, bool fAttach);

    [DllImport("user32.dll")]
    private static extern bool SetWindowPos(IntPtr hWnd, IntPtr hWndInsertAfter, int X, int Y, int cx, int cy, uint uFlags);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetClassName(IntPtr hWnd, StringBuilder lpClassName, int nMaxCount);

    [DllImport("kernel32.dll")]
    private static extern uint GetCurrentThreadId();

    [DllImport("user32.dll")]
    private static extern bool IsIconic(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern bool GetLastInputInfo(ref LASTINPUTINFO plii);

    [DllImport("user32.dll")]
    private static extern short VkKeyScanW(char ch);

    [DllImport("user32.dll")]
    private static extern uint MapVirtualKeyW(uint uCode, uint uMapType);

    [DllImport("user32.dll")]
    private static extern bool SetSystemCursor(IntPtr hcur, uint id);

    [DllImport("user32.dll")]
    private static extern bool SystemParametersInfo(uint uiAction, uint uiParam, IntPtr pvParam, uint fWinIni);

    [DllImport("user32.dll")]
    private static extern bool GetIconInfo(IntPtr hIcon, out ICONINFO piconinfo);

    [DllImport("user32.dll")]
    private static extern IntPtr CreateIconIndirect(ref ICONINFO piconinfo);

    [DllImport("user32.dll")]
    private static extern bool DestroyIcon(IntPtr hIcon);

    [DllImport("gdi32.dll")]
    private static extern bool DeleteObject(IntPtr hObject);

    private const int VK_ESCAPE = 0x1B;
    private const int SM_XVIRTUALSCREEN = 76;
    private const int SM_YVIRTUALSCREEN = 77;
    private const int SM_CXVIRTUALSCREEN = 78;
    private const int SM_CYVIRTUALSCREEN = 79;
    private const uint MONITORINFOF_PRIMARY = 0x00000001;
    private const int WM_DISPLAYCHANGE = 0x007E;
    private const int WM_DPICHANGED = 0x02E0;
    private static readonly IntPtr DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = new IntPtr(-4);
    private const uint OCR_NORMAL = 32512;
    private const uint SPI_SETCURSORS = 0x0057;
    private const uint INPUT_MOUSE = 0;
    private const uint INPUT_KEYBOARD = 1;
    private const uint MouseEventMove = 0x0001;
    private const uint MOUSEEVENTF_LEFTDOWN = 0x0002;
    private const uint MOUSEEVENTF_LEFTUP = 0x0004;
    private const uint MOUSEEVENTF_RIGHTDOWN = 0x0008;
    private const uint MOUSEEVENTF_RIGHTUP = 0x0010;
    private const uint MOUSEEVENTF_MIDDLEDOWN = 0x0020;
    private const uint MOUSEEVENTF_MIDDLEUP = 0x0040;
    private const uint MOUSEEVENTF_WHEEL = 0x0800;
    private const uint MOUSEEVENTF_HWHEEL = 0x1000;
    private const uint MOUSEEVENTF_VIRTUALDESK = 0x4000;
    private const uint KEYEVENTF_EXTENDEDKEY = 0x0001;
    private const uint KEYEVENTF_KEYUP = 0x0002;
    private const uint KEYEVENTF_UNICODE = 0x0004;
    private const uint MAPVK_VK_TO_VSC = 0;

    [StructLayout(LayoutKind.Sequential)]
    public struct POINT { public int X; public int Y; }

    [StructLayout(LayoutKind.Sequential)]
    public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }

    [StructLayout(LayoutKind.Sequential)]
    private struct LASTINPUTINFO
    {
        public uint cbSize;
        public uint dwTime;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MONITORINFO
    {
        public int cbSize;
        public RECT rcMonitor;
        public RECT rcWork;
        public uint dwFlags;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ICONINFO
    {
        public bool fIcon;
        public int xHotspot;
        public int yHotspot;
        public IntPtr hbmMask;
        public IntPtr hbmColor;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct INPUT
    {
        public uint type;
        public InputUnion U;
    }

    [StructLayout(LayoutKind.Explicit)]
    private struct InputUnion
    {
        [FieldOffset(0)] public MOUSEINPUT mi;
        [FieldOffset(0)] public KEYBDINPUT ki;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MOUSEINPUT
    {
        public int dx;
        public int dy;
        public uint mouseData;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct KEYBDINPUT
    {
        public ushort wVk;
        public ushort wScan;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    public class WindowInfo
    {
        public long hwnd;
        public string title;
        public string processName;
        public int x;
        public int y;
        public int width;
        public int height;
    }

    public class MonitorInfo
    {
        public int index;
        public bool primary;
        public int x;
        public int y;
        public int width;
        public int height;
    }

    public static void Init()
    {
        SetProcessDpiAwarenessContext(new IntPtr(-4));
        lock (inputLock)
        {
            uint tick = GetLastInputTick();
            if (tick != 0) lastKnownInputTick = tick;
            POINT pt = new POINT();
            if (GetCursorPos(out pt))
            {
                hasRefCursor = true;
                refCursorX = pt.X;
                refCursorY = pt.Y;
            }
            else
            {
                hasRefCursor = false;
            }
            SyncKeyboardEdgeBaseline();
            GetAsyncKeyState(VK_ESCAPE);
            userKeySeqValue = 0;
            userMouseSustainedSeqValue = 0;
            userMouseTouchSeqValue = 0;
            mouseStreakActive = false;
            mouseStreakStartTs = 0;
            mouseLastActiveTs = 0;
            lastUserInputUnixMsValue = 0;
        }
        watching = true;
        var thread = new Thread(() =>
        {
            while (watching)
            {
                if ((GetAsyncKeyState(VK_ESCAPE) & 0x8001) != 0)
                    EmergencyStopped = true;
                try { PollUserInput(); } catch { }
                try { WatchIce(); } catch { ReleaseIce(); }
                try { WatchChannel(); } catch { ReleaseChannel(); }
                try { WatchMove(); } catch { ReleaseMove(); }
                try { WatchVisionHold(); } catch { ReleaseVisionHold(); }
                Thread.Sleep(10);
            }
        });
        thread.IsBackground = true;
        thread.Start();
    }

    private static readonly object inputLock = new object();
    private static readonly bool[] prevKeyDown = new bool[256];
    private static bool prevMouseBtnDown = false;
    private static int botInputDepth = 0;
    private static uint lastKnownInputTick = 0;
    private static bool hasRefCursor = false;
    private static int refCursorX = 0;
    private static int refCursorY = 0;
    private static long botInputMuteUntilTick = 0;
    private static long botCursorMuteUntilTick = 0;
    private static long f10IgnoreUntilTick = 0;
    private static bool mouseStreakActive = false;
    private static long mouseStreakStartTs = 0;
    private static long mouseLastActiveTs = 0;
    private static int userKeySeqValue = 0;
    private static int userMouseSustainedSeqValue = 0;
    private static int userMouseTouchSeqValue = 0;
    private static long lastUserInputUnixMsValue = 0;
    public const int UserMouseMoveThresholdPx = 75;
    public const int UserMouseStepThresholdPx = 28;
    public const double UserMouseSustainSec = 5.0;
    public const double UserMouseGapResetSec = 1.8;

    public static bool ShouldDetectUserInput(int dx, int dy, bool buttonOrKeyDown)
    {
        if (buttonOrKeyDown) return true;
        long distSq = (long)dx * dx + (long)dy * dy;
        return distSq >= (long)UserMouseMoveThresholdPx * UserMouseMoveThresholdPx;
    }

    public static bool CheckSustainedMouseStreak(double activeSec, double gapSec)
    {
        return gapSec <= UserMouseGapResetSec && activeSec >= UserMouseSustainSec;
    }

    private static bool IsMonitorableUserKey(int vk)
    {
        if (vk == VK_ESCAPE || vk == 0x79) return false;
        // Standard keys only; exclude mouse (0x01..0x07), IME/Hangul/Convert (0x15..0x1F),
        // toggle/reserved/OEM-specific system codes (0x88..0xB9, 0xE0..0xFF).
        if (vk >= 0x08 && vk <= 0x14) return true; // BS, Tab, Clear, Enter, Shift, Ctrl, Alt, Pause, Caps
        if (vk >= 0x20 && vk <= 0x5A) return true; // Space..Home..Arrows..0-9..A-Z
        if (vk >= 0x60 && vk <= 0x87) return true; // Numpad & F1..F24 (F10 excluded above)
        if (vk >= 0xBA && vk <= 0xDF) return true; // OEM punctuation keys
        return false;
    }

    private static void SyncKeyboardEdgeBaseline()
    {
        for (int vk = 0x08; vk <= 0xDF; vk++)
        {
            if (!IsMonitorableUserKey(vk)) { prevKeyDown[vk] = false; continue; }
            prevKeyDown[vk] = (GetAsyncKeyState(vk) & 0x8000) != 0;
        }
        prevMouseBtnDown = IsPhysicalUserMouseButtonDown();
    }

    private static bool IsPhysicalUserMouseButtonDown()
    {
        if ((GetAsyncKeyState(1) & 0x8000) != 0 && System.Threading.Interlocked.Read(ref moveWindow) == 0)
        {
            return true;
        }
        if ((GetAsyncKeyState(2) & 0x8000) != 0 && System.Threading.Interlocked.Read(ref iceWindow) == 0 && !IsVisionRightHeld())
        {
            return true;
        }
        if ((GetAsyncKeyState(4) & 0x8000) != 0 || (GetAsyncKeyState(5) & 0x8000) != 0 || (GetAsyncKeyState(6) & 0x8000) != 0)
        {
            return true;
        }
        return false;
    }

    private static bool DetectRisingUserKeyEdge()
    {
        long window = System.Threading.Interlocked.Read(ref channelWindow);
        ushort key = System.Threading.Volatile.Read(ref channelVk);
        bool held = window != 0 && key != 0;
        bool anyRising = false;

        for (int vk = 0x08; vk <= 0xDF; vk++)
        {
            if (!IsMonitorableUserKey(vk))
            {
                continue;
            }

            if (IsVisionHeldKey(vk))
            {
                prevKeyDown[vk] = true;
                continue;
            }

            if (held && (vk == key || (vk >= 0x10 && vk <= 0x12) || (vk >= 0xA0 && vk <= 0xA5)))
            {
                prevKeyDown[vk] = false;
                continue;
            }

            bool nowDown = (GetAsyncKeyState(vk) & 0x8000) != 0;
            if (nowDown && !prevKeyDown[vk])
            {
                anyRising = true;
            }

            prevKeyDown[vk] = nowDown;
        }

        return anyRising;
    }

    public static int[] SnapshotUserInputState(out long lastMs)
    {
        PollUserInput();
        lock (inputLock)
        {
            lastMs = lastUserInputUnixMsValue;
            return new int[]
            {
                userKeySeqValue + userMouseSustainedSeqValue,
                userKeySeqValue,
                userMouseSustainedSeqValue,
                userMouseTouchSeqValue
            };
        }
    }

    public static int UserKeySeq
    {
        get { PollUserInput(); lock (inputLock) return userKeySeqValue; }
    }

    public static int UserMouseSustainedSeq
    {
        get { PollUserInput(); lock (inputLock) return userMouseSustainedSeqValue; }
    }

    public static int UserMouseTouchSeq
    {
        get { PollUserInput(); lock (inputLock) return userMouseTouchSeqValue; }
    }

    public static int UserInputSeq
    {
        get { PollUserInput(); lock (inputLock) return userKeySeqValue + userMouseSustainedSeqValue; }
    }

    public static long LastUserInputUnixMs
    {
        get { PollUserInput(); lock (inputLock) return lastUserInputUnixMsValue; }
    }

    private static uint GetLastInputTick()
    {
        LASTINPUTINFO lii = new LASTINPUTINFO();
        lii.cbSize = (uint)Marshal.SizeOf(typeof(LASTINPUTINFO));
        if (!GetLastInputInfo(ref lii)) return 0;
        return lii.dwTime;
    }

    private static void BeginBotInput()
    {
        lock (inputLock) { botInputDepth++; }
    }

    private static void EndBotInput(bool syncCursorFromOS)
    {
        uint tick = GetLastInputTick();
        POINT pt = new POINT();
        bool gotPt = GetCursorPos(out pt);
        long nowTs = Stopwatch.GetTimestamp();
        lock (inputLock)
        {
            if (!syncCursorFromOS && tick != 0) lastKnownInputTick = tick;
            if (gotPt && (syncCursorFromOS || !hasRefCursor))
            {
                hasRefCursor = true;
                refCursorX = pt.X;
                refCursorY = pt.Y;
            }
            SyncKeyboardEdgeBaseline();
            if (syncCursorFromOS)
            {
                botCursorMuteUntilTick = nowTs + (Stopwatch.Frequency * 15L / 1000L);
            }
            else
            {
                botInputMuteUntilTick = nowTs + (Stopwatch.Frequency * 35L / 1000L);
            }
            if (botInputDepth > 0) botInputDepth--;
        }
    }

    private static bool BotSetCursorPos(int x, int y)
    {
        BeginBotInput();
        try
        {
            lock (inputGate)
            {
                if (!ObservationCurrent() || emergencyStopped) return false;
                if (GuidedOnly && visionHooks == null && GetForegroundWindow().ToInt64() != observedWindow)
                    return false;
                if (emergencyStopped) return false;
                return SetCursorPos(x, y);
            }
        }
        finally { EndBotInput(true); }
    }

    public static void ResetUserInputTracking()
    {
        uint tick = GetLastInputTick();
        POINT pt = new POINT();
        bool gotPt = GetCursorPos(out pt);
        long nowTs = Stopwatch.GetTimestamp();
        lock (inputLock)
        {
            if (tick != 0) lastKnownInputTick = tick;
            if (gotPt)
            {
                hasRefCursor = true;
                refCursorX = pt.X;
                refCursorY = pt.Y;
            }
            else
            {
                hasRefCursor = false;
            }
            SyncKeyboardEdgeBaseline();
            GetAsyncKeyState(VK_ESCAPE);
            mouseStreakActive = false;
            mouseStreakStartTs = 0;
            mouseLastActiveTs = 0;
            botInputMuteUntilTick = nowTs + (Stopwatch.Frequency * 150L / 1000L);
            botCursorMuteUntilTick = botInputMuteUntilTick;
        }
    }

    public static void PollUserInput()
    {
        if (EmergencyStopped) return;
        bool triggeredPause = false;
        bool visionUserClick = false;
        uint curTick = GetLastInputTick();
        POINT pt = new POINT();
        bool gotPt = GetCursorPos(out pt);
        bool f10Down = (GetAsyncKeyState(0x79) & 0x8000) != 0;
        long nowTs = Stopwatch.GetTimestamp();

        lock (inputLock)
        {
            if (f10Down)
            {
                f10IgnoreUntilTick = nowTs + (Stopwatch.Frequency * 350L / 1000L);
                if (curTick != 0) lastKnownInputTick = curTick;
                if (gotPt)
                {
                    hasRefCursor = true;
                    refCursorX = pt.X;
                    refCursorY = pt.Y;
                }
                SyncKeyboardEdgeBaseline();
                return;
            }
            if (botInputDepth > 0 || nowTs < f10IgnoreUntilTick)
            {
                if (curTick != 0) lastKnownInputTick = curTick;
                if (gotPt && (botInputDepth > 0 || !hasRefCursor))
                {
                    hasRefCursor = true;
                    refCursorX = pt.X;
                    refCursorY = pt.Y;
                }
                SyncKeyboardEdgeBaseline();
                return;
            }

            bool tickMuted = nowTs < botInputMuteUntilTick;
            bool cursorMuted = nowTs < botCursorMuteUntilTick;
            bool tickChanged = false;
            if (curTick != 0)
            {
                if (lastKnownInputTick == 0 || tickMuted)
                {
                    lastKnownInputTick = curTick;
                }
                else if (curTick != lastKnownInputTick)
                {
                    lastKnownInputTick = curTick;
                    tickChanged = true;
                }
            }
            if (gotPt && !hasRefCursor)
            {
                hasRefCursor = true;
                refCursorX = pt.X;
                refCursorY = pt.Y;
            }

            int dx = (gotPt && hasRefCursor) ? (pt.X - refCursorX) : 0;
            int dy = (gotPt && hasRefCursor) ? (pt.Y - refCursorY) : 0;
            long distSq = (long)dx * dx + (long)dy * dy;
            bool keyEdgeNow = (!tickMuted) && DetectRisingUserKeyEdge();
            bool keyEdge = tickChanged && keyEdgeNow;
            if (tickMuted) SyncKeyboardEdgeBaseline();
            if (keyEdge)
            {
                userKeySeqValue++;
                lastUserInputUnixMsValue = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                triggeredPause = true;
                if (gotPt)
                {
                    refCursorX = pt.X;
                    refCursorY = pt.Y;
                }
            }

            bool nowMouseBtn = (!tickMuted) && IsPhysicalUserMouseButtonDown();
            bool mouseClickEdge = tickChanged && nowMouseBtn && !prevMouseBtnDown;
            prevMouseBtnDown = nowMouseBtn;
            bool cursorMovedBig = tickChanged && (!cursorMuted) && (distSq >= (long)UserMouseMoveThresholdPx * UserMouseMoveThresholdPx);
            bool cursorMovedStep = tickChanged && (!cursorMuted) && (distSq >= (long)UserMouseStepThresholdPx * UserMouseStepThresholdPx);
            bool mouseTickStep = tickChanged && !keyEdge && (!cursorMuted) && (distSq >= 12L * 12L);
            bool mouseActiveNow = mouseClickEdge || (mouseStreakActive && nowMouseBtn) || cursorMovedBig || cursorMovedStep || mouseTickStep;

            if (mouseClickEdge || cursorMovedBig)
            {
                userMouseTouchSeqValue++;
            }
            if (mouseClickEdge)
            {
                visionUserClick = true;
            }

            if (mouseActiveNow)
            {
                if (gotPt)
                {
                    refCursorX = pt.X;
                    refCursorY = pt.Y;
                }
                if (!mouseStreakActive)
                {
                    mouseStreakActive = true;
                    mouseStreakStartTs = nowTs;
                }
                mouseLastActiveTs = nowTs;
                double activeSec = (double)(nowTs - mouseStreakStartTs) / Stopwatch.Frequency;
                if (activeSec >= UserMouseSustainSec)
                {
                    userMouseSustainedSeqValue++;
                    lastUserInputUnixMsValue = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                    mouseStreakActive = false;
                    mouseStreakStartTs = 0;
                    triggeredPause = true;
                }
            }
            else if (mouseStreakActive)
            {
                double gapSec = (double)(nowTs - mouseLastActiveTs) / Stopwatch.Frequency;
                if (gapSec > UserMouseGapResetSec)
                {
                    mouseStreakActive = false;
                    mouseStreakStartTs = 0;
                }
            }
        }

        if (triggeredPause)
        {
            ReleaseMove();
            ReleaseIce();
            ReleaseChannel();
            ReleaseVisionHold();
        }
        else if (visionUserClick)
        {
            ReleaseVisionHold();
        }
    }

    public static void StopMonitor()
    {
        watching = false;
    }

    private static bool IsExcludedWindowClass(string cls)
    {
        if (string.IsNullOrEmpty(cls)) return false;
        string c = cls.ToLowerInvariant();
        return c == "chrome_widgetwin_1" || c == "chrome_widgetwin_0" || c == "mozillawindowclass"
            || c == "cabinetwclass" || c == "explorewclass" || c == "applicationframewindow"
            || c == "consolewindowclass" || c == "cascadia_hosting_window_class";
    }

    public static bool IsTarget(long hwnd, uint pid)
    {
        var window = new IntPtr(hwnd);
        uint owner;
        GetWindowThreadProcessId(window, out owner);
        if (owner != pid) return false;
        var cls = new StringBuilder(128);
        GetClassName(window, cls, cls.Capacity);
        string clsName = cls.ToString();
        if (IsExcludedWindowClass(clsName)) return false;
        if (string.Equals(clsName, "POEWindowClass", StringComparison.OrdinalIgnoreCase)) return true;
        var name = new StringBuilder(128);
        GetWindowText(window, name, name.Capacity);
        return name.ToString() == "Path of Exile 2";
    }

    public static bool IsGame(long hwnd, uint pid)
    {
        var window = new IntPtr(hwnd);
        return IsTarget(hwnd, pid) && GetForegroundWindow() == window && !IsIconic(window);
    }

    private static void SendAltKey(bool down)
    {
        var inp = new INPUT[1];
        inp[0] = new INPUT
        {
            type = INPUT_KEYBOARD,
            U = new InputUnion
            {
                ki = new KEYBDINPUT
                {
                    wVk = 0x12,
                    wScan = 0,
                    dwFlags = down ? KEYEVENTF_EXTENDEDKEY : (KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP),
                    time = 0,
                    dwExtraInfo = IntPtr.Zero
                }
            }
        };
        BeginBotInput();
        try { SendInput(1, inp, Marshal.SizeOf(typeof(INPUT))); }
        finally { EndBotInput(false); }
    }

    public static bool ActivateGame(long hwnd, uint pid)
    {
        if (EmergencyStopped || !IsTarget(hwnd, pid)) return false;
        var window = new IntPtr(hwnd);
        if (IsIconic(window))
        {
            ShowWindow(window, 9);
            Thread.Sleep(35);
        }
        if (GetForegroundWindow() == window && !IsIconic(window)) return true;

        AllowSetForegroundWindow(-1);
        AllowSetForegroundWindow((int)pid);
        BringWindowToTop(window);
        SetForegroundWindow(window);
        if (GetForegroundWindow() == window && !IsIconic(window)) return true;

        IntPtr fg = GetForegroundWindow();
        uint curTid = GetCurrentThreadId();
        uint unusedPid;
        uint fgTid = fg != IntPtr.Zero ? GetWindowThreadProcessId(fg, out unusedPid) : 0;
        uint targetTid = GetWindowThreadProcessId(window, out unusedPid);
        bool attachedFg = fgTid != 0 && fgTid != curTid && AttachThreadInput(curTid, fgTid, true);
        bool attachedTarget = targetTid != 0 && targetTid != curTid && targetTid != fgTid && AttachThreadInput(curTid, targetTid, true);
        try
        {
            ShowWindow(window, IsIconic(window) ? 9 : 5);
            BringWindowToTop(window);
            SetForegroundWindow(window);
            if (GetForegroundWindow() != window && (GetAsyncKeyState(0x12) & 0x8000) == 0)
            {
                SendAltKey(true);
                try
                {
                    BringWindowToTop(window);
                    SetForegroundWindow(window);
                }
                finally
                {
                    SendAltKey(false);
                }
            }
        }
        finally
        {
            if (attachedTarget) AttachThreadInput(curTid, targetTid, false);
            if (attachedFg) AttachThreadInput(curTid, fgTid, false);
        }

        for (int i = 0; i < 4; i++)
        {
            if (GetForegroundWindow() == window && !IsIconic(window)) return true;
            Thread.Sleep(25);
        }

        SetWindowPos(window, new IntPtr(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040);
        SetWindowPos(window, new IntPtr(-2), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040);
        BringWindowToTop(window);
        SetForegroundWindow(window);
        for (int i = 0; i < 3; i++)
        {
            if (GetForegroundWindow() == window && !IsIconic(window)) return true;
            Thread.Sleep(20);
        }
        return GetForegroundWindow() == window && !IsIconic(window);
    }

    private static Rectangle GetLiveVirtualScreenRect()
    {
        int x = GetSystemMetrics(SM_XVIRTUALSCREEN);
        int y = GetSystemMetrics(SM_YVIRTUALSCREEN);
        int w = GetSystemMetrics(SM_CXVIRTUALSCREEN);
        int h = GetSystemMetrics(SM_CYVIRTUALSCREEN);
        if (w > 0 && h > 0) return new Rectangle(x, y, w, h);
        return SystemInformation.VirtualScreen;
    }

    public static MonitorInfo[] GetLiveMonitorInfos()
    {
        List<MonitorInfo> list = new List<MonitorInfo>();
        try
        {
            EnumDisplayMonitors(IntPtr.Zero, IntPtr.Zero, (IntPtr hMon, IntPtr hdcMon, ref RECT lprcMon, IntPtr data) =>
            {
                MONITORINFO mi = new MONITORINFO();
                mi.cbSize = Marshal.SizeOf(typeof(MONITORINFO));
                if (GetMonitorInfoW(hMon, ref mi))
                {
                    int w = mi.rcMonitor.Right - mi.rcMonitor.Left;
                    int h = mi.rcMonitor.Bottom - mi.rcMonitor.Top;
                    if (w > 0 && h > 0)
                    {
                        list.Add(new MonitorInfo
                        {
                            index = list.Count,
                            primary = (mi.dwFlags & MONITORINFOF_PRIMARY) != 0,
                            x = mi.rcMonitor.Left,
                            y = mi.rcMonitor.Top,
                            width = w,
                            height = h
                        });
                    }
                }
                return true;
            }, IntPtr.Zero);
        }
        catch { }

        if (list.Count > 0) return list.ToArray();

        Screen[] screens = Screen.AllScreens;
        MonitorInfo[] fallback = new MonitorInfo[screens.Length];
        for (int i = 0; i < screens.Length; i++)
        {
            Rectangle b = screens[i].Bounds;
            fallback[i] = new MonitorInfo
            {
                index = i,
                primary = screens[i].Primary,
                x = b.X,
                y = b.Y,
                width = b.Width,
                height = b.Height
            };
        }
        return fallback;
    }

    public static int[] GetVirtualScreenAndMouse()
    {
        Rectangle vs = GetLiveVirtualScreenRect();
        POINT pt;
        GetCursorPos(out pt);
        return new int[] { vs.X, vs.Y, vs.Width, vs.Height, pt.X, pt.Y };
    }

    public static MonitorInfo[] GetMonitors()
    {
        return GetLiveMonitorInfos();
    }

    private static ImageCodecInfo GetJpegEncoder()
    {
        foreach (ImageCodecInfo codec in ImageCodecInfo.GetImageEncoders())
        {
            if (codec.MimeType == "image/jpeg") return codec;
        }
        return null;
    }

    public static int[] CaptureScreen(string outPath, int x, int y, int width, int height, int monitorIndex)
    {
        int[] r = CaptureScreenEx(outPath, x, y, width, height, monitorIndex, "png", 0, 80);
        return new int[] { r[0], r[1], r[2], r[3] };
    }

    public static int[] CaptureScreenEx(string outPath, int x, int y, int width, int height, int monitorIndex, string format, int maxWidth, int quality)
    {
        Rectangle target;
        MonitorInfo[] monitors = GetLiveMonitorInfos();
        if (monitorIndex >= 0 && monitorIndex < monitors.Length)
        {
            MonitorInfo m = monitors[monitorIndex];
            target = new Rectangle(m.x, m.y, m.width, m.height);
        }
        else if (width > 0 && height > 0)
        {
            target = new Rectangle(x, y, width, height);
        }
        else
        {
            target = GetLiveVirtualScreenRect();
        }

        int cw = Math.Max(1, target.Width);
        int ch = Math.Max(1, target.Height);
        int outW = cw;
        int outH = ch;
        if (maxWidth > 0 && cw > maxWidth)
        {
            outW = maxWidth;
            outH = Math.Max(1, (int)Math.Round(ch * (double)maxWidth / cw));
        }

        string dir = Path.GetDirectoryName(outPath);
        if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir)) Directory.CreateDirectory(dir);

        bool useJpeg = string.Equals(format, "jpeg", StringComparison.OrdinalIgnoreCase)
            || string.Equals(format, "jpg", StringComparison.OrdinalIgnoreCase);

        using (Bitmap bmp = new Bitmap(cw, ch, PixelFormat.Format32bppArgb))
        {
            using (Graphics g = Graphics.FromImage(bmp))
            {
                g.CopyFromScreen(target.X, target.Y, 0, 0, new Size(cw, ch), CopyPixelOperation.SourceCopy);
            }

            Bitmap saveBmp = bmp;
            Bitmap resized = null;
            try
            {
                if (outW != cw || outH != ch)
                {
                    resized = new Bitmap(outW, outH, PixelFormat.Format24bppRgb);
                    using (Graphics rg = Graphics.FromImage(resized))
                    {
                        rg.InterpolationMode = InterpolationMode.HighQualityBicubic;
                        rg.SmoothingMode = SmoothingMode.HighQuality;
                        rg.PixelOffsetMode = PixelOffsetMode.HighQuality;
                        rg.DrawImage(bmp, 0, 0, outW, outH);
                    }
                    saveBmp = resized;
                }

                if (useJpeg)
                {
                    ImageCodecInfo jpegCodec = GetJpegEncoder();
                    if (jpegCodec != null)
                    {
                        int q = Math.Max(10, Math.Min(100, quality <= 0 ? 80 : quality));
                        using (EncoderParameters ep = new EncoderParameters(1))
                        {
                            ep.Param[0] = new EncoderParameter(System.Drawing.Imaging.Encoder.Quality, (long)q);
                            saveBmp.Save(outPath, jpegCodec, ep);
                        }
                    }
                    else
                    {
                        saveBmp.Save(outPath, ImageFormat.Jpeg);
                    }
                }
                else
                {
                    saveBmp.Save(outPath, ImageFormat.Png);
                }
            }
            finally
            {
                if (resized != null) resized.Dispose();
            }
        }
        return new int[] { target.X, target.Y, cw, ch, outW, outH };
    }

    public static void MouseMove(int x, int y)
    {
        BotSetCursorPos(x, y);
    }

    private static bool CanMove(long hwnd, uint pid, string dir)
    {
        if (EmergencyStopped || !IsGame(hwnd, pid)) return false;
        foreach (string name in new[] { "reflex_stop", "reflex_pause", "continuous_stream_stop", "debug_overlay_stop" })
            if (File.Exists(Path.Combine(dir, name + ".flag"))) return false;
        foreach (string name in new[] { "reflex_bot_status", "overlay_heartbeat", "continuous_stream_status" })
            if ((DateTime.UtcNow - File.GetLastWriteTimeUtc(Path.Combine(dir, name + ".json"))).TotalSeconds >= 1.25) return false;
        return true;
    }

    public static bool MoveCurve(int x, int y, int duration, long hwnd, uint pid, string dir)
    {
        if (GuidedOnly && VisionAttack.Length > 0)
        {
            ReleaseVisionHold();
            return false;
        }
        POINT start;
        if (!GetCursorPos(out start)) return false;
        double dx = x - start.X, dy = y - start.Y;
        double distance = Math.Sqrt(dx * dx + dy * dy);
        double bend = Math.Min(0.14, 80 / Math.Max(1, distance)) * ((Environment.TickCount & 1) == 1 ? 1 : -1);
        int steps = Math.Max(1, Math.Min(12, (int)Math.Ceiling(distance / 48) + 1));
        duration = Math.Max(12, Math.Min(125, duration));
        var timer = Stopwatch.StartNew();
        for (int i = 1; i <= steps; i++)
        {
            if (!CanMove(hwnd, pid, dir)) return false;
            double t = (double)i / steps;
            double u = t * t * (3 - 2 * t);
            double offset = 2 * (1 - u) * u * bend;
            int px = start.X + (int)Math.Round(dx * u - dy * offset);
            int py = start.Y + (int)Math.Round(dy * u + dx * offset);
            if (!BotSetCursorPos(px, py)) return false;
            int remaining = duration * i / steps - (int)timer.ElapsedMilliseconds;
            if (i < steps && remaining > 0) Thread.Sleep(remaining);
        }
        return true;
    }

    public static bool ZoomOut(long hwnd, uint pid, string dir)
    {
        if (!CanMove(hwnd, pid, dir))
        {
            return false;
        }

        for (int i = 0; i < 3; i++)
        {
            if (!CanMove(hwnd, pid, dir))
            {
                return false;
            }

            SendMouseFlag(MOUSEEVENTF_WHEEL, unchecked((uint)-120));
            if (i < 2)
            {
                Thread.Sleep(25);
            }
        }

        return true;
    }

    private static readonly object iceLock = new object();
    private static long iceWindow;
    private static uint icePid;
    private static string iceDir;
    private static long iceDeadline;
    private static long iceEpoch = 0;
    private static long iceReleaseSeq = 0;
    private static long lastIceKeepTick = 0;

    public static bool IceHeld
    {
        get { lock (iceLock) return iceWindow != 0; }
    }

    public static long IceEpoch
    {
        get { lock (iceLock) return iceEpoch; }
    }

    public static long IceReleaseSeq
    {
        get { lock (iceLock) return iceReleaseSeq; }
    }

    public static int LastIceKeepAgeMs
    {
        get
        {
            lock (iceLock)
            {
                if (lastIceKeepTick == 0) return -1;
                double ms = (Stopwatch.GetTimestamp() - lastIceKeepTick) * 1000.0 / Stopwatch.Frequency;
                return ms < 0 ? 0 : (ms > int.MaxValue ? int.MaxValue : (int)Math.Round(ms));
            }
        }
    }

    public static void ReleaseIce()
    {
        ReleaseIceWithSeq(0);
    }

    public static long ReleaseIceWithSeq(long reqSeq)
    {
        lock (iceLock)
        {
            bool wasHeld = (iceWindow != 0);
            if (reqSeq > 0)
            {
                if (reqSeq > iceReleaseSeq) iceReleaseSeq = reqSeq;
            }
            else if (wasHeld)
            {
                iceReleaseSeq++;
            }
            if (wasHeld)
            {
                SendMouseFlag(MOUSEEVENTF_RIGHTUP);
                iceWindow = 0;
                icePid = 0;
                iceDir = null;
                iceDeadline = 0;
                iceEpoch++;
            }
            return iceEpoch;
        }
    }

    private static void WatchIce()
    {
        lock (iceLock)
        {
            if (iceWindow == 0) return;
            if (EmergencyStopped
                || Stopwatch.GetTimestamp() >= iceDeadline
                || !CanMove(iceWindow, icePid, iceDir)
                || File.Exists(Path.Combine(iceDir, "panel_hold.flag")))
            {
                ReleaseIce();
            }
        }
    }

    public static bool IceAttack(int x, int y, long hwnd, uint pid, string dir, bool start)
    {
        return IceAttackGen(x, y, hwnd, pid, dir, start, -1, 0);
    }

    public static bool IceAttackGen(int x, int y, long hwnd, uint pid, string dir, bool start, long expectedEpoch, long cmdSeq)
    {
        if (start)
        {
            if (MoveHeld) ReleaseMove();
            EnsurePostReleaseDelay(true);
        }
        lock (iceLock)
        {
            WatchIce();
            if (EmergencyStopped || !CanMove(hwnd, pid, dir) || File.Exists(Path.Combine(dir, "panel_hold.flag")))
            {
                ReleaseIce();
                return false;
            }
            if (cmdSeq > 0 && cmdSeq <= iceReleaseSeq)
            {
                return false;
            }
            if (start)
            {
                POINT cursor;
                if (iceWindow != 0 || !GetCursorPos(out cursor) || cursor.X != x || cursor.Y != y
                    || (GetAsyncKeyState(0x02) & 0x8000) != 0) return false;
                iceEpoch++;
                iceWindow = hwnd;
                icePid = pid;
                iceDir = dir;
                SendMouseFlag(MOUSEEVENTF_RIGHTDOWN);
            }
            else
            {
                if (expectedEpoch > 0 && expectedEpoch != iceEpoch)
                {
                    return false;
                }
                if (iceWindow != hwnd || icePid != pid || (GetAsyncKeyState(0x02) & 0x8000) == 0)
                {
                    ReleaseIce();
                    return false;
                }
            }
            POINT stepCursor;
            if (!start && (x != 0 || y != 0) && (!GetCursorPos(out stepCursor) || stepCursor.X != x || stepCursor.Y != y))
            {
                ReleaseIce();
                return false;
            }
            lastIceKeepTick = Stopwatch.GetTimestamp();
            iceDeadline = lastIceKeepTick + Stopwatch.Frequency * 3 / 4;
            return true;
        }
    }

    private static readonly object channelLock = new object();
    private static long channelWindow;
    private static uint channelPid;
    private static string channelDir;
    private static ushort channelVk;
    private static readonly List<ushort> channelMods = new List<ushort>();
    private static long channelDeadline;

    public static bool ChannelHeld
    {
        get { lock (channelLock) return channelWindow != 0 && channelVk != 0; }
    }

    public static void ReleaseChannel()
    {
        lock (channelLock)
        {
            if (channelWindow == 0 && channelVk == 0 && channelMods.Count == 0) return;
            if (channelVk != 0)
            {
                SendVk(channelVk, true);
            }
            for (int i = channelMods.Count - 1; i >= 0; i--)
            {
                SendVk(channelMods[i], true);
            }
            channelMods.Clear();
            channelWindow = 0;
            channelPid = 0;
            channelDir = null;
            channelVk = 0;
            channelDeadline = 0;
        }
    }

    private static void WatchChannel()
    {
        lock (channelLock)
        {
            if (channelWindow == 0 && channelVk == 0) return;
            if (EmergencyStopped
                || Stopwatch.GetTimestamp() >= channelDeadline
                || !CanMove(channelWindow, channelPid, channelDir)
                || File.Exists(Path.Combine(channelDir, "panel_hold.flag")))
            {
                ReleaseChannel();
            }
        }
    }

    public static bool ChannelSkill(string keyCombo, int x, int y, bool hasPos, long hwnd, uint pid, string dir, bool start)
    {
        if (start)
        {
            if (MoveHeld) ReleaseMove();
            EnsurePostReleaseDelay();
        }
        lock (channelLock)
        {
            WatchChannel();
            if (EmergencyStopped || !CanMove(hwnd, pid, dir) || File.Exists(Path.Combine(dir, "panel_hold.flag")))
            {
                ReleaseChannel();
                return false;
            }
            if (start)
            {
                if (channelWindow != 0 || channelVk != 0)
                {
                    ReleaseChannel();
                }
                if (string.IsNullOrWhiteSpace(keyCombo)) return false;
                var parts = keyCombo.Split('+');
                var keys = new List<ushort>();
                foreach (var part in parts)
                {
                    var vk = ResolveKey(part);
                    if (vk == 0 || vk == VK_ESCAPE) return false;
                    keys.Add(vk);
                }
                if (keys.Count == 0) return false;
                if (hasPos) BotSetCursorPos(x, y);
                channelWindow = hwnd;
                channelPid = pid;
                channelDir = dir;
                channelMods.Clear();
                for (int i = 0; i < keys.Count - 1; i++)
                {
                    SendVk(keys[i], false);
                    channelMods.Add(keys[i]);
                    Thread.Sleep(8);
                }
                channelVk = keys[keys.Count - 1];
                SendVk(channelVk, false);
            }
            else
            {
                if (channelWindow != hwnd || channelPid != pid || channelVk == 0)
                {
                    ReleaseChannel();
                    return false;
                }
                if (hasPos) BotSetCursorPos(x, y);
            }
            channelDeadline = Stopwatch.GetTimestamp() + (long)(Stopwatch.Frequency * 1.5);
            return true;
        }
    }

    private static readonly object moveLock = new object();
    private static long moveWindow;
    private static uint movePid;
    private static string moveDir;
    private static long moveDeadline;
    private static long lastMoveReleaseTick = 0;
    private static int requiredReleaseGapMs = 0;
    private static readonly Random moveRng = new Random();

    public static bool MoveHeld
    {
        get { lock (moveLock) return moveWindow != 0; }
    }

    public static long LastRightDownMs { get; private set; }

    private static void RecordRightDown(uint flag, uint sent)
    {
        if (flag == MOUSEEVENTF_RIGHTDOWN)
        {
            LastRightDownMs = sent == 1
                ? DateTime.UtcNow.Ticks / TimeSpan.TicksPerMillisecond - 62135596800000L
                : 0L;
        }
    }

    private static int ReleaseGapForAttack(int gapMs, bool attack)
    {
        return attack ? Math.Min(gapMs, 12) : gapMs;
    }

    private static void EnsurePostReleaseDelay(bool attack = false)
    {
        long tick;
        int gapMs;
        lock (moveLock)
        {
            tick = lastMoveReleaseTick;
            gapMs = ReleaseGapForAttack(requiredReleaseGapMs, attack);
        }
        if (tick == 0 || gapMs <= 0) return;
        double elapsedMs = (Stopwatch.GetTimestamp() - tick) * 1000.0 / Stopwatch.Frequency;
        if (elapsedMs < gapMs)
        {
            int rem = (int)Math.Ceiling(gapMs - elapsedMs);
            if (rem > 0 && rem <= 200) Thread.Sleep(rem);
        }
    }

    public static void ReleaseMove()
    {
        lock (moveLock)
        {
            if (moveWindow == 0) return;
            SendMouseFlag(MOUSEEVENTF_LEFTUP);
            lastMoveReleaseTick = Stopwatch.GetTimestamp();
            lock (moveRng) { requiredReleaseGapMs = moveRng.Next(50, 151); }
            moveWindow = 0;
            movePid = 0;
            moveDir = null;
            moveDeadline = 0;
        }
    }

    private static void WatchMove()
    {
        lock (moveLock)
        {
            if (moveWindow == 0) return;
            if (EmergencyStopped
                || Stopwatch.GetTimestamp() >= moveDeadline
                || !CanMove(moveWindow, movePid, moveDir)
                || File.Exists(Path.Combine(moveDir, "panel_hold.flag")))
            {
                ReleaseMove();
            }
        }
    }

    public static bool MoveSteer(int x, int y, long hwnd, uint pid, string dir, bool start)
    {
        if (IceHeld) ReleaseIce();
        if (ChannelHeld) ReleaseChannel();
        if (start) EnsurePostReleaseDelay();
        lock (moveLock)
        {
            WatchMove();
            if (EmergencyStopped || !CanMove(hwnd, pid, dir) || File.Exists(Path.Combine(dir, "panel_hold.flag")))
            {
                ReleaseMove();
                return false;
            }
            if (x > 0 || y > 0)
            {
                BotSetCursorPos(x, y);
            }
            if (start)
            {
                if (moveWindow != 0)
                {
                    if (moveWindow == hwnd && movePid == pid && (GetAsyncKeyState(0x01) & 0x8000) != 0)
                    {
                        moveDeadline = Stopwatch.GetTimestamp() + (long)(Stopwatch.Frequency * 1.55);
                        return true;
                    }
                    ReleaseMove();
                }
            }
            else
            {
                if (moveWindow != hwnd || movePid != pid || (GetAsyncKeyState(0x01) & 0x8000) == 0)
                {
                    ReleaseMove();
                    return false;
                }
                moveDeadline = Stopwatch.GetTimestamp() + (long)(Stopwatch.Frequency * 1.55);
                return true;
            }
        }
        EnsurePostReleaseDelay();
        lock (moveLock)
        {
            if (EmergencyStopped || !CanMove(hwnd, pid, dir) || File.Exists(Path.Combine(dir, "panel_hold.flag")))
            {
                ReleaseMove();
                return false;
            }
            if (moveWindow == 0)
            {
                if ((GetAsyncKeyState(0x01) & 0x8000) != 0) return false;
                moveWindow = hwnd;
                movePid = pid;
                moveDir = dir;
                SendMouseFlag(MOUSEEVENTF_LEFTDOWN);
            }
            moveDeadline = Stopwatch.GetTimestamp() + (long)(Stopwatch.Frequency * 1.55);
            return true;
        }
    }

    private static void SendMouseFlag(uint flag, uint data = 0)
    {
        INPUT[] inp = new INPUT[1];
        inp[0].type = INPUT_MOUSE;
        inp[0].U.mi.dwFlags = flag | MOUSEEVENTF_VIRTUALDESK;
        inp[0].U.mi.mouseData = data;
        BeginBotInput();
        try { RecordRightDown(flag, SendInput(1, inp, Marshal.SizeOf(typeof(INPUT)))); }
        finally { EndBotInput(false); }
    }

    public static bool GuidedOnly { get; set; }
    private static long observedMs;
    private static long observedWindow;
    private static int[] observedClient;

    public static void Observe(long hwnd, long timeMs, int[] client)
    {
        lock (visionLock)
        {
            observedWindow = hwnd;
            observedMs = timeMs;
            observedClient = client != null && client.Length == 4 ? (int[])client.Clone() : null;
        }
    }

    private static bool SameClient(long hwndValue, int[] expected)
    {
        if (expected == null || hwndValue == 0) return false;
        var hooks = visionHooks;
        if (hooks != null && hooks.ClientBounds != null)
        {
            var bounds = hooks.ClientBounds(hwndValue);
            return bounds != null && bounds.Length == 4 && bounds[0] == expected[0]
                && bounds[1] == expected[1] && bounds[2] == expected[2] && bounds[3] == expected[3];
        }
        var origin = new POINT { X = expected[0], Y = expected[1] };
        var hwnd = new IntPtr(hwndValue);
        RECT rect;
        return GetClientRect(hwnd, out rect) && expected[2] == rect.Right && expected[3] == rect.Bottom
            && ScreenToClient(hwnd, ref origin) && origin.X == 0 && origin.Y == 0;
    }

    public static bool ObservationCurrent()
    {
        if (!GuidedOnly) return true;
        var nowMs = (long)(VisionNowTicks() * 1000.0 / VisionTickFrequency());
        return observedMs > 0 && observedMs <= nowMs && nowMs - observedMs <= VisionHoldMaxLeaseMs
            && SameClient(observedWindow, observedClient);
    }

    public static bool GuidedDownAllowed(int aimX = int.MinValue, int aimY = int.MinValue, bool transfer = false)
    {
        if (EmergencyStopped || !ObservationCurrent()) return false;
        if (GuidedOnly && (aimX != int.MinValue || aimY != int.MinValue)
            && !IsVisionCursorAllowedLocked(observedWindow, aimX, aimY, transfer)) return false;
        return !EmergencyStopped;
    }

    public static bool GuidedPointAllowed(int x, int y, int width, int height, bool transfer)
    {
        if (width < 320 || height < 200 || x < 0 || y < 0 || x >= width || y >= height)
            return false;
        var panelLeft = Math.Min(width * 615.0 / 960, width - height * .66);
        var vertical = (double)y / height;
        if (transfer)
        {
            var bag = x >= panelLeft && vertical >= .55 && vertical <= .81;
            var stash = x < Math.Min(panelLeft, width * .35) && vertical >= .3 && vertical <= .71;
            return bag || stash;
        }
        return x < panelLeft || vertical < .08 || vertical >= .83;
    }

    private static bool GuidedCursorAllowed(long hwnd, POINT cursor, bool transfer)
    {
        var window = new IntPtr(hwnd);
        RECT bounds;
        return GetClientRect(window, out bounds) && ScreenToClient(window, ref cursor)
            && GuidedPointAllowed(cursor.X, cursor.Y, bounds.Right, bounds.Bottom, transfer);
    }

    public static bool TryGuidedClick(int x, int y, string button, int holdMs, bool transfer, long hwnd, uint pid, string dir)
    {
        if (!GuidedOnly || MoveHeld || !CanMove(hwnd, pid, dir) || (transfer && button != "left"))
            return false;
        if (button != "left" && button != "right" && button != "x1")
            return false;
        EnsurePostReleaseDelay(button == "right");
        var down = button == "left" ? MOUSEEVENTF_LEFTDOWN : button == "right" ? MOUSEEVENTF_RIGHTDOWN : 0x0080u;
        var up = button == "left" ? MOUSEEVENTF_LEFTUP : button == "right" ? MOUSEEVENTF_RIGHTUP : 0x0100u;
        var data = button == "x1" ? 1u : 0u;
        Func<bool> eligible = () =>
        {
            POINT cursor;
            return CanMove(hwnd, pid, dir) && GetCursorPos(out cursor) && cursor.X == x && cursor.Y == y
                && GuidedCursorAllowed(hwnd, cursor, transfer);
        };
        Func<bool, bool> control = null;
        if (transfer) control = pressed => SendVkVerified(0x11, !pressed, x, y, true);
        var buttonCode = (ushort)(button == "left" ? 1 : button == "right" ? 2 : 5);
        return RunGuidedClick(eligible, pressed => SendMouseFlagVerified(pressed ? down : up, data, x, y, transfer),
            control, Math.Min(holdMs, button == "right" ? 26 : 45), buttonCode);
    }

    private static readonly Dictionary<ushort, Func<bool, bool>> pendingGuidedReleases =
        new Dictionary<ushort, Func<bool, bool>>();

    public static ushort[] PendingGuidedKeys
    {
        get { lock (visionLock) return new List<ushort>(pendingGuidedReleases.Keys).ToArray(); }
    }

    public static int PendingGuidedReleases
    {
        get { lock (visionLock) return pendingGuidedReleases.Count; }
    }

    public static void RetryGuidedReleases()
    {
        lock (visionLock)
        {
            foreach (var key in PendingGuidedKeys)
            {
                if (key == 0x11) continue;
                if (pendingGuidedReleases[key](false)) pendingGuidedReleases.Remove(key);
            }
            Func<bool, bool> ctrl;
            if (pendingGuidedReleases.Count == 1 && pendingGuidedReleases.TryGetValue(0x11, out ctrl) && ctrl(false))
                pendingGuidedReleases.Remove(0x11);
        }
    }

    public static bool DrainGuidedReleases(int timeoutMs)
    {
        var timer = Stopwatch.StartNew();
        while (PendingGuidedReleases > 0 && timer.ElapsedMilliseconds < timeoutMs)
        {
            RetryGuidedReleases();
            if (PendingGuidedReleases > 0) Thread.Sleep(10);
        }
        return PendingGuidedReleases == 0;
    }

    private static bool ReleaseGuidedInput(ushort key, Func<bool, bool> send)
    {
        if (send(false)) return true;
        EmergencyStopped = true;
        if (!send(false))
        {
            lock (visionLock) pendingGuidedReleases[key] = send;
        }
        ReleaseVisionHold();
        return false;
    }

    public static bool RunGuidedClick(Func<bool> eligible, Func<bool, bool> button,
        Func<bool, bool> control, int duration, ushort buttonCode = 1)
    {
        if (EmergencyStopped || PendingGuidedReleases > 0 || !eligible() || !ObservationCurrent() || EmergencyStopped)
            return false;
        if (control != null && !control(true)) return false;
        var released = false;
        try
        {
            if (control != null) Thread.Sleep(15);
            if (EmergencyStopped || !eligible() || !ObservationCurrent() || EmergencyStopped || !button(true)) return false;
            try
            {
                Thread.Sleep(duration);
            }
            finally
            {
                released = ReleaseGuidedInput(buttonCode, button);
            }
        }
        finally
        {
            if (control != null)
            {
                lock (visionLock)
                {
                    if (pendingGuidedReleases.ContainsKey(buttonCode))
                    {
                        pendingGuidedReleases[0x11] = control;
                        released = false;
                    }
                    else if (!ReleaseGuidedInput(0x11, control)) released = false;
                }
            }
        }
        return released && !EmergencyStopped;
    }

    public static bool ClickAimed(int x, int y, int holdMs, long hwnd, uint pid, string dir)
    {
        if (MoveHeld)
            return false;

        EnsurePostReleaseDelay(true);

        if (MoveHeld || !CanMove(hwnd, pid, dir))
            return false;

        if (File.Exists(Path.Combine(dir, "panel_hold.flag")))
            return false;

        if ((GetAsyncKeyState(0x02) & 0x8000) != 0)
            return false;

        SendMouseFlag(MOUSEEVENTF_RIGHTDOWN);
        try
        {
            Thread.Sleep(Math.Max(5, Math.Min(26, holdMs)));
            return LastRightDownMs > 0;
        }
        finally
        {
            SendMouseFlag(MOUSEEVENTF_RIGHTUP);
        }
    }

    public static void MouseClick(int x, int y, bool hasPos, string button, int clicks)
    {
        MouseClick(x, y, hasPos, button, clicks, 10);
    }

    public static void MouseClick(int x, int y, bool hasPos, string button, int clicks, int holdMs)
    {
        string b = (button ?? "left").ToLowerInvariant();
        if (MoveHeld)
        {
            ReleaseMove();
        }
        EnsurePostReleaseDelay();
        if (hasPos) { BotSetCursorPos(x, y); Thread.Sleep(2); }
        uint downFlag = MOUSEEVENTF_LEFTDOWN;
        uint upFlag = MOUSEEVENTF_LEFTUP;
        if (b == "right") { downFlag = MOUSEEVENTF_RIGHTDOWN; upFlag = MOUSEEVENTF_RIGHTUP; }
        else if (b == "middle") { downFlag = MOUSEEVENTF_MIDDLEDOWN; upFlag = MOUSEEVENTF_MIDDLEUP; }
        else if (b == "x1" || b == "x2") { downFlag = 0x0080; upFlag = 0x0100; }
        var buttonData = b == "x1" ? 1u : b == "x2" ? 2u : 0u;
        int cnt = clicks <= 1 ? 1 : Math.Min(3, clicks);
        int hold = Math.Max(5, Math.Min(200, holdMs <= 0 ? 10 : holdMs));
        for (int i = 0; i < cnt; i++)
        {
            if (EmergencyStopped) return;
            SendMouseFlag(downFlag, buttonData);
            Thread.Sleep(hold);
            SendMouseFlag(upFlag, buttonData);
            if (i + 1 < cnt) Thread.Sleep(45);
        }
    }

    public static void CtrlMouseClick(int x, int y, bool hasPos, string button, int clicks, int holdMs)
    {
        SendVkVerified(0x11, false);
        try
        {
            Thread.Sleep(15);
            MouseClick(x, y, hasPos, button, clicks, holdMs);
            Thread.Sleep(15);
        }
        finally
        {
            SendVkVerified(0x11, true);
        }
    }

    private static bool IsExtendedVirtualKey(ushort vk)
    {
        return vk == 0x21 || vk == 0x22 || vk == 0x23 || vk == 0x24
            || vk == 0x25 || vk == 0x26 || vk == 0x27 || vk == 0x28
            || vk == 0x2C || vk == 0x2D || vk == 0x2E
            || vk == 0x5B || vk == 0x5C
            || vk == 0x6F
            || vk == 0xA3 || vk == 0xA5;
    }

    public static KEYBDINPUT BuildKeyInput(ushort vk, bool keyUp)
    {
        KEYBDINPUT ki = new KEYBDINPUT();
        ki.wVk = vk;
        uint scan = MapVirtualKeyW(vk, MAPVK_VK_TO_VSC) & 0xFF;
        if (scan == 0 && vk == 0xA3) scan = MapVirtualKeyW(0x11, MAPVK_VK_TO_VSC) & 0xFF;
        else if (scan == 0 && vk == 0xA5) scan = MapVirtualKeyW(0x12, MAPVK_VK_TO_VSC) & 0xFF;
        ki.wScan = (ushort)scan;
        uint flags = keyUp ? KEYEVENTF_KEYUP : 0;
        if (IsExtendedVirtualKey(vk))
        {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        ki.dwFlags = flags;
        return ki;
    }

    private static void SendVk(ushort vk, bool keyUp)
    {
        INPUT[] inp = new INPUT[1];
        inp[0].type = INPUT_KEYBOARD;
        inp[0].U.ki = BuildKeyInput(vk, keyUp);
        BeginBotInput();
        try { SendInput(1, inp, Marshal.SizeOf(typeof(INPUT))); }
        finally { EndBotInput(false); }
    }

    private static ushort ResolveKey(string token)
    {
        string k = (token ?? "").Trim().ToLowerInvariant();
        switch (k)
        {
            case "ctrl": case "control": return 0x11;
            case "rctrl": case "rcontrol": return 0xA3;
            case "alt": case "menu": return 0x12;
            case "ralt": case "rmenu": return 0xA5;
            case "shift": return 0x10;
            case "win": case "meta": case "cmd": case "lwin": return 0x5B;
            case "rwin": return 0x5C;
            case "enter": case "return": return 0x0D;
            case "tab": return 0x09;
            case "esc": case "escape": return 0x1B;
            case "space": return 0x20;
            case "backspace": case "bs": return 0x08;
            case "delete": case "del": return 0x2E;
            case "insert": case "ins": return 0x2D;
            case "home": return 0x24;
            case "end": return 0x23;
            case "pageup": case "pgup": return 0x21;
            case "pagedown": case "pgdn": return 0x22;
            case "up": case "arrowup": return 0x26;
            case "down": case "arrowdown": return 0x28;
            case "left": case "arrowleft": return 0x25;
            case "right": case "arrowright": return 0x27;
            case "printscreen": case "prtsc": return 0x2C;
            case "f1": return 0x70; case "f2": return 0x71; case "f3": return 0x72; case "f4": return 0x73;
            case "f5": return 0x74; case "f6": return 0x75; case "f7": return 0x76; case "f8": return 0x77;
            case "f9": return 0x78; case "f10": return 0x79; case "f11": return 0x7A; case "f12": return 0x7B;
        }
        if (k.Length == 1)
        {
            char c = char.ToUpperInvariant(k[0]);
            if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) return (ushort)c;
            short scan = VkKeyScanW(k[0]);
            if (scan != -1) return (ushort)(scan & 0xFF);
        }
        return 0;
    }

    public static bool SetSecondaryBar(bool down)
    {
        if (down && (EmergencyStopped || (GetAsyncKeyState(0x11) & 0x8000) != 0))
            return false;
        SendVk(0x11, !down);
        return true;
    }

    [DllImport("user32.dll")]
    private static extern uint GetClipboardSequenceNumber();

    [DllImport("user32.dll")]
    private static extern IntPtr GetClipboardOwner();

    private static bool BagCursor(int x, int y, long hwnd, uint pid, string dir)
    {
        POINT cursor;
        return CanMove(hwnd, pid, dir) && GetCursorPos(out cursor) && cursor.X == x && cursor.Y == y &&
            (GetAsyncKeyState(0x11) & 0x8000) == 0 && (GetAsyncKeyState(0x12) & 0x8000) == 0 &&
            (GetAsyncKeyState(0x10) & 0x8000) == 0;
    }

    public static string CopyBagItem(int x, int y, long hwnd, uint pid, string dir, out string error)
    {
        error = "BAG_CURSOR_CHANGED";
        if (!BagCursor(x, y, hwnd, pid, dir)) return null;
        SendMouseFlag(MouseEventMove);
        Thread.Sleep(24);
        var previous = Clipboard.GetDataObject();
        var sequence = GetClipboardSequenceNumber();
        error = "BAG_COPY_CANCELLED";
        if (!PressKeys("Ctrl+C", 25, hwnd, pid, dir)) return null;
        var changed = sequence;
        for (var i = 0; i < 18 && changed == sequence; i++)
        {
            Thread.Sleep(12);
            changed = GetClipboardSequenceNumber();
        }
        if (changed == sequence)
        {
            error = "BAG_CURSOR_CHANGED";
            if (!BagCursor(x, y, hwnd, pid, dir)) return null;
            SendMouseFlag(MouseEventMove);
            Thread.Sleep(24);
            error = "BAG_COPY_CANCELLED";
            if (!PressKeys("Ctrl+C", 25, hwnd, pid, dir)) return null;
            for (var i = 0; i < 18 && changed == sequence; i++)
            {
                Thread.Sleep(12);
                changed = GetClipboardSequenceNumber();
            }
        }
        uint owner;
        GetWindowThreadProcessId(GetClipboardOwner(), out owner);
        error = "BAG_COPY_TIMEOUT";
        if (changed == sequence) return null;
        error = "BAG_OWNER_MISMATCH";
        if (owner != 0 && owner != pid) return null;
        error = "BAG_CLIPBOARD_CHANGED";
        var text = Clipboard.GetText();
        if (GetClipboardSequenceNumber() != changed) return null;
        if (owner == 0)
        {
            error = "BAG_COPY_UNCONFIRMED";
            if (!BagCursor(x, y, hwnd, pid, dir) || !IsGame(hwnd, pid) ||
                !PressKeys("Ctrl+C", 25, hwnd, pid, dir)) return null;
            for (var i = 0; i < 25 && changed == GetClipboardSequenceNumber(); i++)
                Thread.Sleep(12);
            var secondSequence = GetClipboardSequenceNumber();
            if (secondSequence == changed) return null;
            GetWindowThreadProcessId(GetClipboardOwner(), out owner);
            if (owner != 0 && owner != pid) return null;
            var confirmed = Clipboard.GetText();
            if (confirmed != text || GetClipboardSequenceNumber() != secondSequence ||
                !IsGame(hwnd, pid) || !BagCursor(x, y, hwnd, pid, dir)) return null;
        }
        if (previous != null)
            Clipboard.SetDataObject(previous, true, 2, 15);
        error = "BAG_CURSOR_CHANGED";
        if (!BagCursor(x, y, hwnd, pid, dir)) return null;
        error = "BAG_INVALID_FORMAT";
        if (text.Length > 8192 || !text.Contains("--------"))
            return null;
        error = "BAG_INVALID_HEADER";
        if (!text.StartsWith("아이템 종류:") && !text.StartsWith("Item Class:")) return null;
        error = null;
        return text;
    }

    public static string InventoryGold(long hwnd, uint pid, string dir)
    {
        int left, top, width, height;
        if (!CanMove(hwnd, pid, dir) || !GetWindowBounds(hwnd, "", out left, out top, out width, out height) ||
            Math.Round(height * 960.0 / width) != 576)
            return null;
        var x = left + (int)Math.Round(635 * width / 960.0);
        var y = top + (int)Math.Round(458 * height / 576.0);
        using (var image = new Bitmap((int)Math.Round(58 * width / 960.0), (int)Math.Round(22 * height / 576.0)))
        using (var pixels = Graphics.FromImage(image))
        using (var output = new MemoryStream())
        {
            pixels.CopyFromScreen(x, y, 0, 0, image.Size);
            if (!CanMove(hwnd, pid, dir)) return null;
            image.Save(output, ImageFormat.Png);
            return Convert.ToBase64String(output.ToArray());
        }
    }

    public static bool OpenVendor(int x, int y, long hwnd, uint pid, string dir)
    {
        if (!BagCursor(x, y, hwnd, pid, dir)) return false;
        SendVk(0x12, false);
        try
        {
            Thread.Sleep(18);
            POINT cursor;
            if (!CanMove(hwnd, pid, dir) || (GetAsyncKeyState(0x12) & 0x8000) == 0 ||
                !GetCursorPos(out cursor) || cursor.X != x || cursor.Y != y) return false;
            MouseClick(x, y, false, "left", 1, 24);
            return !EmergencyStopped;
        }
        finally
        {
            SendVk(0x12, true);
        }
    }

    public static bool TransferBoots(int x, int y, int targetX, int targetY, long hwnd, uint pid, string dir)
    {
        if (MoveHeld) ReleaseMove();
        EnsurePostReleaseDelay();
        if (!BagCursor(x, y, hwnd, pid, dir) || (GetAsyncKeyState(1) & 0x8000) != 0)
            return false;
        SendMouseFlag(MOUSEEVENTF_LEFTDOWN);
        try
        {
            Thread.Sleep(40);
            return MoveCurve(targetX, targetY, 125, hwnd, pid, dir)
                && BagCursor(targetX, targetY, hwnd, pid, dir);
        }
        finally
        {
            SendMouseFlag(MOUSEEVENTF_LEFTUP);
        }
    }

    public static bool MarketText(string text, long hwnd, uint pid, string dir)
    {
        if (!CanMove(hwnd, pid, dir) || !PressKeys("Ctrl+A", 15, hwnd, pid, dir)) return false;
        if (!PressKeys("Backspace", 15, hwnd, pid, dir)) return false;
        foreach (char value in text)
        {
            if (!CanMove(hwnd, pid, dir)) return false;
            INPUT[] pair = new INPUT[2];
            for (int i = 0; i < 2; i++)
            {
                pair[i].type = INPUT_KEYBOARD;
                pair[i].U.ki.wScan = value;
                pair[i].U.ki.dwFlags = KEYEVENTF_UNICODE | (i == 1 ? KEYEVENTF_KEYUP : 0u);
            }
            BeginBotInput();
            bool sentOk;
            try { sentOk = SendInput(2, pair, Marshal.SizeOf(typeof(INPUT))) == 2; }
            finally { EndBotInput(false); }
            if (!sentOk) return false;
        }
        return true;
    }

    public static bool Deposit(int x, int y, long hwnd, uint pid, string dir)
    {
        POINT cursor;
        if (!GetCursorPos(out cursor) || cursor.X != x || cursor.Y != y ||
            !CanMove(hwnd, pid, dir) || !SetSecondaryBar(true)) return false;
        try
        {
            Thread.Sleep(18);
            if (!CanMove(hwnd, pid, dir) || (GetAsyncKeyState(0x11) & 0x8000) == 0 ||
                !GetCursorPos(out cursor) || cursor.X != x || cursor.Y != y) return false;
            MouseClick(x, y, false, "left", 1, 24);
            return !EmergencyStopped;
        }
        finally
        {
            SetSecondaryBar(false);
        }
    }

    public static bool PressKeys(string combo, int holdMs, long hwnd, uint pid, string dir,
        int aimX = int.MinValue, int aimY = int.MinValue)
    {
        if (string.IsNullOrWhiteSpace(combo) || EmergencyStopped || !IsGame(hwnd, pid))
            return false;
        var parts = combo.Split('+');
        var keys = new List<ushort>();
        foreach (var part in parts)
        {
            var vk = ResolveKey(part);
            if (vk == 0 || vk == VK_ESCAPE)
                return false;
            keys.Add(vk);
        }
        var pressed = 0;
        try
        {
            foreach (var vk in keys)
            {
                if (EmergencyStopped || !IsGame(hwnd, pid) ||
                    File.Exists(Path.Combine(dir, "reflex_stop.flag")) ||
                    File.Exists(Path.Combine(dir, "continuous_stream_stop.flag")) ||
                    File.Exists(Path.Combine(dir, "debug_overlay_stop.flag")) ||
                    File.Exists(Path.Combine(dir, "reflex_pause.flag")))
                    return false;
                if (GuidedOnly)
                {
                    if (!SendVkVerified(vk, false, aimX, aimY)) return false;
                }
                else SendVk(vk, false);
                pressed++;
                Thread.Sleep(10);
            }
            var timer = Stopwatch.StartNew();
            while (timer.ElapsedMilliseconds < holdMs)
            {
                if (EmergencyStopped || !IsGame(hwnd, pid) ||
                    File.Exists(Path.Combine(dir, "reflex_stop.flag")) ||
                    File.Exists(Path.Combine(dir, "continuous_stream_stop.flag")) ||
                    File.Exists(Path.Combine(dir, "debug_overlay_stop.flag")) ||
                    File.Exists(Path.Combine(dir, "reflex_pause.flag")))
                    return false;
                Thread.Sleep(15);
            }
            return true;
        }
        finally
        {
            for (var i = pressed - 1; i >= 0; i--)
            {
                var key = keys[i];
                if (GuidedOnly) ReleaseGuidedInput(key, down => SendVkVerified(key, !down));
                else SendVk(key, true);
            }
        }
    }

    public static bool GetWindowBounds(long hwndVal, string titleContains, out int x, out int y, out int w, out int h)
    {
        x = 0; y = 0; w = 0; h = 0;
        IntPtr target = IntPtr.Zero;
        if (hwndVal > 0)
        {
            target = new IntPtr(hwndVal);
        }
        if (target == IntPtr.Zero) return false;
        RECT r;
        if (!GetWindowRect(target, out r)) return false;
        int rw = r.Right - r.Left;
        int rh = r.Bottom - r.Top;
        if (rw <= 0 || rh <= 0) return false;
        x = r.Left; y = r.Top; w = rw; h = rh;
        return true;
    }

    public const int VisionHoldMaxLeaseMs = 350;

    public sealed class VisionHoldHooks
    {
        public Func<ushort, bool, bool> SendKey;
        public Func<bool, bool> SendMouseRight;
        public Func<int, bool> IsKeyDown;
        public Func<long, uint, string, bool> CanHold;
        public Func<long, bool> IsCursorInCombatArea;
        public Func<long, int, int, bool> CursorMatches;
        public Func<long, int[]> ClientBounds;
        public Func<long> GetTimestamp;
        public long TimestampFrequency;
        public Func<bool> IsEmergencyStopped;
        public Func<bool> IsOwnerAlive;
    }

    private static readonly object visionLock = new object();
    private static VisionHoldHooks visionHooks = null;
    private static int visionOwnerPid = 0;
    private static Process visionOwnerProcess = null;
    private static bool visionActive = false;
    private static string visionOwner = "";
    private static string visionDirection = "";
    private static string visionAttack = "";
    private static readonly List<ushort> visionMoveVks = new List<ushort>(2);
    private static bool visionAttackIsRight = false;
    private static ushort visionAttackVk = 0;
    private static long visionWindow = 0;
    private static uint visionPid = 0;
    private static string visionDir = null;
    private static long visionDeadline = 0;
    private static int visionAimX;
    private static int visionAimY;
    private static int[] heldClient;
    private static readonly Dictionary<string, long> visionLastSeqByOwner = new Dictionary<string, long>(StringComparer.Ordinal);
    private static readonly Queue<string> visionOwnerHistory = new Queue<string>();
    private static int visionHeldMoveVk0 = 0;
    private static int visionHeldMoveVk1 = 0;
    private static int visionHeldAttackVk = 0;
    private static volatile bool visionHeldRight = false;

    private static long visionAttackDown;
    private static long visionAttackKeep;
    private static long visionAttackUp;

    public static System.Collections.Hashtable VisionAttackStats
    {
        get
        {
            lock (visionLock)
            {
                return new System.Collections.Hashtable
                {
                    { "down", visionAttackDown },
                    { "keep", visionAttackKeep },
                    { "up", visionAttackUp }
                };
            }
        }
    }

    private static bool DispatchVisionAttackLocked(ushort vk, bool down, int aimX = int.MinValue, int aimY = int.MinValue)
    {
        var sent = vk == 0 ? DispatchVisionMouseRight(down, aimX, aimY) : DispatchVisionKey(vk, !down, aimX, aimY);
        if (!sent) return false;
        if (down)
        {
            if (visionAttackDown < long.MaxValue) visionAttackDown++;
        }
        else if (visionAttackUp < long.MaxValue) visionAttackUp++;
        return true;
    }

    public static bool VisionHeld
    {
        get { lock (visionLock) return visionActive; }
    }

    public static string VisionDirection
    {
        get { lock (visionLock) return visionDirection; }
    }

    public static string VisionAttack
    {
        get { lock (visionLock) return visionAttack; }
    }

    public static string VisionOwner
    {
        get { lock (visionLock) return visionOwner; }
    }

    public static bool IsVisionRightHeld()
    {
        return visionHeldRight;
    }

    public static bool IsVisionHeldKey(int vk)
    {
        if (vk <= 0) return false;
        return vk == System.Threading.Volatile.Read(ref visionHeldMoveVk0)
            || vk == System.Threading.Volatile.Read(ref visionHeldMoveVk1)
            || vk == System.Threading.Volatile.Read(ref visionHeldAttackVk);
    }

    public static void SetOwnerPid(int pid)
    {
        lock (visionLock)
        {
            visionOwnerPid = pid;
            if (visionOwnerProcess != null)
            {
                try { visionOwnerProcess.Dispose(); } catch { }
                visionOwnerProcess = null;
            }
            if (pid > 0)
            {
                try { visionOwnerProcess = Process.GetProcessById(pid); }
                catch { visionOwnerProcess = null; }
            }
        }
    }

    public static void ConfigureVisionHoldHooks(VisionHoldHooks hooks)
    {
        lock (visionLock)
        {
            visionHooks = hooks;
            visionActive = false;
            visionOwner = "";
            visionDirection = "";
            visionAttack = "";
            visionMoveVks.Clear();
            visionAttackIsRight = false;
            visionAttackVk = 0;
            visionWindow = 0;
            visionPid = 0;
            visionDir = null;
            visionDeadline = 0;
            visionLastSeqByOwner.Clear();
            visionOwnerHistory.Clear();
            System.Threading.Volatile.Write(ref visionHeldMoveVk0, 0);
            System.Threading.Volatile.Write(ref visionHeldMoveVk1, 0);
            System.Threading.Volatile.Write(ref visionHeldAttackVk, 0);
            visionHeldRight = false;
        }
    }

    public static bool IsValidVisionOwner(string owner)
    {
        if (string.IsNullOrEmpty(owner) || owner.Length != 32) return false;
        for (int i = 0; i < 32; i++)
        {
            char c = owner[i];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        }
        return true;
    }

    public static bool IsCanonicalVisionDirection(string direction)
    {
        if (direction == null) return false;
        switch (direction)
        {
            case "":
            case "up":
            case "down":
            case "left":
            case "right":
            case "up+left":
            case "up+right":
            case "down+left":
            case "down+right":
                return true;
            default:
                return false;
        }
    }

    public static bool IsAttackCursorInAllowedCombatArea(int cx, int cy, int left, int top, int width, int height)
    {
        if (width < 320 || height < 200) return false;
        return cx >= left + 5 && cx < left + width - 5 && cy >= top + 35 && cy < top + height - 5;
    }

    public static bool ModifiersMatch(bool transfer)
    {
        return IsVisionPhysicallyDown(0x11) == transfer
            && !IsVisionPhysicallyDown(0x10) && !IsVisionPhysicallyDown(0x12);
    }

    private static uint SendVerifiedInput(INPUT[] input, bool release, int aimX, int aimY, bool transfer)
    {
        var size = Marshal.SizeOf(typeof(INPUT));
        if (!release && GuidedOnly && (input[0].type == INPUT_MOUSE || transfer)
            && (aimX == int.MinValue || aimY == int.MinValue)) return 0;
        lock (inputGate)
        {
            if (!release)
            {
                if (!GuidedDownAllowed(aimX, aimY, transfer)) return 0;
                if (GuidedOnly && !ModifiersMatch(input[0].type == INPUT_MOUSE && transfer)) return 0;
                if (GuidedOnly && visionHooks == null && GetForegroundWindow().ToInt64() != observedWindow) return 0;
                if (emergencyStopped) return 0;
            }
            return SendInput(1, input, size);
        }
    }

    private static bool SendVkVerified(ushort vk, bool keyUp, int aimX = int.MinValue, int aimY = int.MinValue, bool transfer = false)
    {
        INPUT[] inp = new INPUT[1];
        inp[0].type = INPUT_KEYBOARD;
        inp[0].U.ki = BuildKeyInput(vk, keyUp);
        BeginBotInput();
        try
        {
            bool sent = SendVerifiedInput(inp, keyUp, aimX, aimY, transfer) == 1;
            if (keyUp && GuidedOnly)
            {
                LastGuidedKeyUpTick = sent ? GetLastInputTick() : 0u;
            }
            return sent;
        }
        finally { EndBotInput(false); }
    }

    public static uint LastGuidedKeyUpTick { get; private set; }
    public static uint LastGuidedLeftUpTick { get; private set; }

    private static bool SendMouseFlagVerified(uint flag, uint data = 0, int aimX = int.MinValue,
        int aimY = int.MinValue, bool transfer = false)
    {
        INPUT[] inp = new INPUT[1];
        inp[0].type = INPUT_MOUSE;
        inp[0].U.mi.dwFlags = flag | MOUSEEVENTF_VIRTUALDESK;
        inp[0].U.mi.mouseData = data;
        BeginBotInput();
        try
        {
            var release = flag == MOUSEEVENTF_LEFTUP || flag == MOUSEEVENTF_RIGHTUP || flag == 0x0100u;
            var sent = SendVerifiedInput(inp, release, aimX, aimY, transfer);
            if (GuidedOnly && flag == MOUSEEVENTF_LEFTUP)
                LastGuidedLeftUpTick = sent == 1 ? GetLastInputTick() : 0u;
            RecordRightDown(flag, sent);
            return sent == 1;
        }
        finally { EndBotInput(false); }
    }

    private static bool DispatchVisionKey(ushort vk, bool keyUp, int aimX = int.MinValue, int aimY = int.MinValue)
    {
        var hooks = visionHooks;
        if (hooks != null && hooks.SendKey != null) return hooks.SendKey(vk, keyUp);
        return SendVkVerified(vk, keyUp, aimX, aimY);
    }

    private static bool DispatchVisionMouseRight(bool down, int aimX, int aimY)
    {
        var hooks = visionHooks;
        if (hooks != null && hooks.SendMouseRight != null) return hooks.SendMouseRight(down);
        return SendMouseFlagVerified(down ? MOUSEEVENTF_RIGHTDOWN : MOUSEEVENTF_RIGHTUP, 0, aimX, aimY);
    }

    private static bool IsVisionPhysicallyDown(int vk)
    {
        var hooks = visionHooks;
        if (hooks != null && hooks.IsKeyDown != null) return hooks.IsKeyDown(vk);
        return (GetAsyncKeyState(vk) & 0x8000) != 0;
    }

    private static bool IsVisionEmergencyStopped()
    {
        var hooks = visionHooks;
        if (hooks != null && hooks.IsEmergencyStopped != null) return hooks.IsEmergencyStopped();
        if ((GetAsyncKeyState(VK_ESCAPE) & 0x8001) != 0) EmergencyStopped = true;
        return EmergencyStopped;
    }

    private static bool IsVisionOwnerAlive()
    {
        var hooks = visionHooks;
        if (hooks != null && hooks.IsOwnerAlive != null) return hooks.IsOwnerAlive();
        if (visionOwnerPid <= 0) return true;
        if (visionOwnerProcess == null) return false;
        try { return !visionOwnerProcess.HasExited; }
        catch { return false; }
    }

    private static long VisionNowTicks()
    {
        var hooks = visionHooks;
        if (hooks != null && hooks.GetTimestamp != null) return hooks.GetTimestamp();
        return Stopwatch.GetTimestamp();
    }

    private static long VisionTickFrequency()
    {
        var hooks = visionHooks;
        if (hooks != null && hooks.TimestampFrequency > 0) return hooks.TimestampFrequency;
        return Stopwatch.Frequency;
    }

    public static bool IsVisionStateDirHealthy(string dir)
    {
        if (string.IsNullOrEmpty(dir)) return false;
        foreach (string name in new[] { "reflex_stop", "reflex_pause", "continuous_stream_stop", "debug_overlay_stop", "panel_hold" })
        {
            if (File.Exists(Path.Combine(dir, name + ".flag"))) return false;
        }
        foreach (string name in new[] { "reflex_bot_status", "overlay_heartbeat", "continuous_stream_status" })
        {
            string path = Path.Combine(dir, name + ".json");
            if (!File.Exists(path)) return false;
            if ((DateTime.UtcNow - File.GetLastWriteTimeUtc(path)).TotalSeconds >= 1.25) return false;
        }
        return true;
    }

    private static bool CanVisionHoldLocked(long hwnd, uint pid, string dir)
    {
        if (IsVisionEmergencyStopped() || !IsVisionOwnerAlive()) return false;
        if (GuidedOnly && !ModifiersMatch(false)) return false;
        var hooks = visionHooks;
        if (hooks != null && hooks.CanHold != null) return hooks.CanHold(hwnd, pid, dir);
        if (!IsVisionStateDirHealthy(dir)) return false;
        if (!CanMove(hwnd, pid, dir)) return false;
        return true;
    }

    private static bool IsVisionCursorAllowedLocked(long hwnd, int aimX, int aimY, bool transfer = false)
    {
        var hooks = visionHooks;
        if (hooks != null && hooks.IsCursorInCombatArea != null)
            return hooks.IsCursorInCombatArea(hwnd) && (!GuidedOnly ||
                (hooks.CursorMatches != null && hooks.CursorMatches(hwnd, aimX, aimY)));
        int left, top, width, height;
        if (!GetWindowBounds(hwnd, "", out left, out top, out width, out height)) return false;
        POINT cursor;
        if (!GetCursorPos(out cursor)) return false;
        return IsAttackCursorInAllowedCombatArea(cursor.X, cursor.Y, left, top, width, height)
            && (!GuidedOnly || (cursor.X == aimX && cursor.Y == aimY && GuidedCursorAllowed(hwnd, cursor, transfer)));
    }

    private static void SyncVisionHeldMoveVksLocked()
    {
        int vk0 = visionMoveVks.Count > 0 ? (int)visionMoveVks[0] : 0;
        int vk1 = visionMoveVks.Count > 1 ? (int)visionMoveVks[1] : 0;
        System.Threading.Volatile.Write(ref visionHeldMoveVk0, vk0);
        System.Threading.Volatile.Write(ref visionHeldMoveVk1, vk1);
    }

    private static void RecordVisionSeqLocked(string owner, long seq)
    {
        if (!visionLastSeqByOwner.ContainsKey(owner))
        {
            visionOwnerHistory.Enqueue(owner);
            while (visionOwnerHistory.Count > 64)
            {
                string oldest = visionOwnerHistory.Dequeue();
                if (!string.Equals(oldest, visionOwner, StringComparison.Ordinal))
                {
                    visionLastSeqByOwner.Remove(oldest);
                }
            }
        }
        visionLastSeqByOwner[owner] = seq;
    }

    private static void ReleaseVisionHoldLocked()
    {
        try
        {
            if (visionAttackIsRight)
            {
                visionAttackIsRight = false;
                try { DispatchVisionAttackLocked(0, false); } catch { }
                visionHeldRight = false;
            }
            if (visionAttackVk != 0)
            {
                ushort atk = visionAttackVk;
                visionAttackVk = 0;
                try { DispatchVisionAttackLocked(atk, false); } catch { }
                System.Threading.Volatile.Write(ref visionHeldAttackVk, 0);
            }
            if (visionMoveVks.Count > 0)
            {
                var snapshot = new List<ushort>(visionMoveVks);
                visionMoveVks.Clear();
                foreach (ushort vk in snapshot)
                {
                    try { DispatchVisionKey(vk, true); } catch { }
                }
                SyncVisionHeldMoveVksLocked();
            }
        }
        finally
        {
            visionActive = false;
            visionOwner = "";
            visionDirection = "";
            visionAttack = "";
            visionMoveVks.Clear();
            visionAttackIsRight = false;
            visionAttackVk = 0;
            visionWindow = 0;
            visionPid = 0;
            visionDir = null;
            visionDeadline = 0;
            heldClient = null;
            System.Threading.Volatile.Write(ref visionHeldMoveVk0, 0);
            System.Threading.Volatile.Write(ref visionHeldMoveVk1, 0);
            System.Threading.Volatile.Write(ref visionHeldAttackVk, 0);
            visionHeldRight = false;
        }
    }

    public static void ReleaseVisionHold()
    {
        lock (visionLock)
        {
            ReleaseVisionHoldLocked();
        }
    }

    private static void WatchVisionHoldLocked()
    {
        if (!visionActive) return;
        if (IsVisionEmergencyStopped()
            || !IsVisionOwnerAlive()
            || VisionNowTicks() >= visionDeadline
            || !CanVisionHoldLocked(visionWindow, visionPid, visionDir)
            || (GuidedOnly && !SameClient(visionWindow, heldClient))
            || (GuidedOnly && visionAttack.Length > 0 && !IsVisionCursorAllowedLocked(visionWindow, visionAimX, visionAimY)))
        {
            ReleaseVisionHoldLocked();
        }
    }

    public static void WatchVisionHold()
    {
        RetryGuidedReleases();
        lock (visionLock)
        {
            WatchVisionHoldLocked();
        }
    }

    public static bool VisionRelease(string owner, long seq, out string error)
    {
        error = null;
        if (!IsValidVisionOwner(owner))
        {
            error = "INVALID_OWNER";
            return false;
        }
        if (seq <= 0)
        {
            error = "INVALID_SEQ";
            return false;
        }
        lock (visionLock)
        {
            if (visionActive && !string.Equals(visionOwner, owner, StringComparison.Ordinal))
            {
                error = "OWNER_CONFLICT";
                return false;
            }
            long prevSeq;
            if (visionLastSeqByOwner.TryGetValue(owner, out prevSeq) && seq <= prevSeq)
            {
                error = "STALE_SEQ";
                return false;
            }
            RecordVisionSeqLocked(owner, seq);
            ReleaseVisionHoldLocked();
            return true;
        }
    }

    public static bool ReleaseInterruptedMovement(long hwnd, uint pid, ushort[] keys, int inputSeq, int mouseSeq)
    {
        lock (visionLock)
        {
            if (visionActive || keys == null || keys.Length < 1 || keys.Length > 2)
                return false;
            foreach (var vk in keys)
                if (vk != 65 && vk != 68 && vk != 83 && vk != 87)
                    return false;
            foreach (var vk in keys)
            {
                if (IsVisionEmergencyStopped() || !IsGame(hwnd, pid)
                    || UserInputSeq != inputSeq || UserMouseTouchSeq != mouseSeq)
                    return false;
                if (IsVisionPhysicallyDown(vk) && !DispatchVisionKey(vk, true))
                    return false;
            }
            return true;
        }
    }

    public static bool VisionHold(
        string owner,
        long seq,
        string direction,
        ushort[] moveVks,
        string attack,
        bool attackIsRight,
        ushort attackVk,
        int leaseMs,
        long hwnd,
        uint pid,
        string dir,
        out string error,
        int aimX = int.MinValue,
        int aimY = int.MinValue)
    {
        error = null;
        if (!IsValidVisionOwner(owner))
        {
            error = "INVALID_OWNER";
            return false;
        }
        if (seq <= 0)
        {
            error = "INVALID_SEQ";
            return false;
        }
        if (leaseMs < 1 || leaseMs > VisionHoldMaxLeaseMs)
        {
            error = "INVALID_LEASE";
            return false;
        }
        if (!IsCanonicalVisionDirection(direction))
        {
            error = "INVALID_DIRECTION";
            return false;
        }
        int expectedMoves = string.IsNullOrEmpty(direction) ? 0 : (direction.IndexOf('+') >= 0 ? 2 : 1);
        ushort[] targetMoves = moveVks ?? new ushort[0];
        if (targetMoves.Length != expectedMoves)
        {
            error = "INVALID_DIRECTION";
            return false;
        }
        for (int i = 0; i < targetMoves.Length; i++)
        {
            ushort vk = targetMoves[i];
            if (vk < 65 || vk > 90 || vk == VK_ESCAPE)
            {
                error = "INVALID_DIRECTION";
                return false;
            }
            for (int j = 0; j < i; j++)
            {
                if (targetMoves[j] == vk)
                {
                    error = "INVALID_DIRECTION";
                    return false;
                }
            }
        }
        if (attack == null)
        {
            error = "INVALID_ATTACK";
            return false;
        }
        if (attack.Length == 0)
        {
            if (attackIsRight || attackVk != 0)
            {
                error = "INVALID_ATTACK";
                return false;
            }
        }
        else if (string.Equals(attack, "right", StringComparison.Ordinal))
        {
            if (!attackIsRight || attackVk != 0)
            {
                error = "INVALID_ATTACK";
                return false;
            }
        }
        else if (attack.Length == 9 && attack.StartsWith("channel:", StringComparison.Ordinal))
        {
            char skillChar = attack[8];
            bool allowedChar = (skillChar >= 'A' && skillChar <= 'Z') || (skillChar >= '0' && skillChar <= '9');
            bool forbiddenChar = skillChar == 'W' || skillChar == 'A' || skillChar == 'S' || skillChar == 'D'
                || skillChar == 'X' || skillChar == 'I' || skillChar == 'C';
            if (attackIsRight || !allowedChar || forbiddenChar || attackVk != (ushort)skillChar || attackVk == VK_ESCAPE)
            {
                error = "INVALID_ATTACK";
                return false;
            }
            for (int i = 0; i < targetMoves.Length; i++)
            {
                if (targetMoves[i] == attackVk)
                {
                    error = "INVALID_ATTACK";
                    return false;
                }
            }
        }
        else
        {
            error = "INVALID_ATTACK";
            return false;
        }

        lock (visionLock)
        {
            WatchVisionHoldLocked();
            if (visionActive && !string.Equals(visionOwner, owner, StringComparison.Ordinal))
            {
                error = "OWNER_CONFLICT";
                return false;
            }
            long prevSeq;
            if (visionLastSeqByOwner.TryGetValue(owner, out prevSeq) && seq <= prevSeq)
            {
                error = "STALE_SEQ";
                return false;
            }
            if (!CanVisionHoldLocked(hwnd, pid, dir) || !ObservationCurrent())
            {
                ReleaseVisionHoldLocked();
                error = IsVisionEmergencyStopped() ? "EMERGENCY_STOPPED" : "UNSAFE_HOLD";
                return false;
            }
            if (MoveHeld) ReleaseMove();
            if (IceHeld) ReleaseIce();
            if (ChannelHeld) ReleaseChannel();

            bool releaseRight = visionAttackIsRight && !attackIsRight;
            ushort releaseAttackVk = (visionAttackVk != 0 && visionAttackVk != attackVk) ? visionAttackVk : (ushort)0;
            var releaseMoves = new List<ushort>(2);
            for (int i = 0; i < visionMoveVks.Count; i++)
            {
                ushort curVk = visionMoveVks[i];
                bool keep = false;
                for (int j = 0; j < targetMoves.Length; j++)
                {
                    if (targetMoves[j] == curVk) { keep = true; break; }
                }
                if (!keep) releaseMoves.Add(curVk);
            }

            var pressMoves = new List<ushort>(2);
            for (int i = 0; i < targetMoves.Length; i++)
            {
                ushort wantVk = targetMoves[i];
                if (!visionMoveVks.Contains(wantVk)) pressMoves.Add(wantVk);
            }
            var keepAttack = visionActive && ((attackIsRight && visionAttackIsRight)
                || (attackVk != 0 && attackVk == visionAttackVk));
            bool pressRight = attackIsRight && !visionAttackIsRight;
            ushort pressAttackVk = (attackVk != 0 && attackVk != visionAttackVk) ? attackVk : (ushort)0;

            if (pressRight || pressAttackVk != 0 || (GuidedOnly && keepAttack))
            {
                if (!IsVisionCursorAllowedLocked(hwnd, aimX, aimY))
                {
                    ReleaseVisionHoldLocked();
                    error = "ATTACK_CURSOR_BLOCKED";
                    return false;
                }
            }

            for (int i = 0; i < pressMoves.Count; i++)
            {
                if (IsVisionPhysicallyDown(pressMoves[i]))
                {
                    ReleaseVisionHoldLocked();
                    error = "USER_INPUT_CONFLICT";
                    return false;
                }
            }
            if (pressAttackVk != 0 && IsVisionPhysicallyDown(pressAttackVk))
            {
                ReleaseVisionHoldLocked();
                error = "USER_INPUT_CONFLICT";
                return false;
            }
            if (pressRight && IsVisionPhysicallyDown(0x02))
            {
                ReleaseVisionHoldLocked();
                error = "USER_INPUT_CONFLICT";
                return false;
            }

            if (releaseRight)
            {
                bool ok = DispatchVisionAttackLocked(0, false);
                visionAttackIsRight = false;
                visionHeldRight = false;
                if (!ok)
                {
                    ReleaseVisionHoldLocked();
                    error = "DISPATCH_FAILED";
                    return false;
                }
            }
            if (releaseAttackVk != 0)
            {
                bool ok = DispatchVisionAttackLocked(releaseAttackVk, false);
                visionAttackVk = 0;
                System.Threading.Volatile.Write(ref visionHeldAttackVk, 0);
                if (!ok)
                {
                    ReleaseVisionHoldLocked();
                    error = "DISPATCH_FAILED";
                    return false;
                }
            }
            for (int i = 0; i < releaseMoves.Count; i++)
            {
                ushort vk = releaseMoves[i];
                bool ok = DispatchVisionKey(vk, true);
                visionMoveVks.Remove(vk);
                SyncVisionHeldMoveVksLocked();
                if (!ok)
                {
                    ReleaseVisionHoldLocked();
                    error = "DISPATCH_FAILED";
                    return false;
                }
            }

            for (int i = 0; i < pressMoves.Count; i++)
            {
                ushort vk = pressMoves[i];
                visionMoveVks.Add(vk);
                SyncVisionHeldMoveVksLocked();
                if (!DispatchVisionKey(vk, false))
                {
                    visionMoveVks.Remove(vk);
                    SyncVisionHeldMoveVksLocked();
                    ReleaseVisionHoldLocked();
                    error = "DISPATCH_FAILED";
                    return false;
                }
            }
            if (GuidedOnly && attack.Length > 0 && (!IsVisionCursorAllowedLocked(hwnd, aimX, aimY) || !ObservationCurrent() || EmergencyStopped))
            {
                ReleaseVisionHoldLocked();
                error = EmergencyStopped ? "EMERGENCY_STOPPED" : "ATTACK_CURSOR_BLOCKED";
                return false;
            }
            if (pressRight)
            {
                visionHeldRight = true;
                if (!DispatchVisionAttackLocked(0, true, aimX, aimY))
                {
                    visionHeldRight = false;
                    ReleaseVisionHoldLocked();
                    error = "DISPATCH_FAILED";
                    return false;
                }
                visionAttackIsRight = true;
            }
            if (pressAttackVk != 0)
            {
                System.Threading.Volatile.Write(ref visionHeldAttackVk, (int)pressAttackVk);
                if (!DispatchVisionAttackLocked(pressAttackVk, true, aimX, aimY))
                {
                    System.Threading.Volatile.Write(ref visionHeldAttackVk, 0);
                    ReleaseVisionHoldLocked();
                    error = "DISPATCH_FAILED";
                    return false;
                }
                visionAttackVk = pressAttackVk;
            }

            RecordVisionSeqLocked(owner, seq);
            bool anyHeld = visionMoveVks.Count > 0 || visionAttackIsRight || visionAttackVk != 0;
            if (anyHeld)
            {
                int effectiveLease = Math.Max(1, Math.Min(VisionHoldMaxLeaseMs, leaseMs));
                visionActive = true;
                visionOwner = owner;
                visionDirection = direction;
                visionAttack = attack;
                visionWindow = hwnd;
                visionPid = pid;
                visionDir = dir;
                visionAimX = aimX;
                visionAimY = aimY;
                heldClient = observedClient;
                visionDeadline = VisionNowTicks() + (long)(VisionTickFrequency() * effectiveLease / 1000.0);
                if (GuidedOnly)
                    visionDeadline = Math.Min(visionDeadline, (long)((observedMs + VisionHoldMaxLeaseMs) * (VisionTickFrequency() / 1000.0)));
                if (keepAttack && visionAttackKeep < long.MaxValue) visionAttackKeep++;
            }
            else
            {
                visionActive = false;
                visionOwner = "";
                visionDirection = "";
                visionAttack = "";
                visionWindow = 0;
                visionPid = 0;
                visionDir = null;
                visionDeadline = 0;
            }
            return true;
        }
    }

}
'@

Add-Type -TypeDefinition $csCode -ReferencedAssemblies System.Drawing, System.Windows.Forms
[AgComputerUseNative]::Init()
[AgComputerUseNative]::SetOwnerPid($OwnerPid)
[AgComputerUseNative]::GuidedOnly = [bool]$GuidedOnly

$rng = New-Object System.Security.Cryptography.RNGCryptoServiceProvider
$tokBytes = New-Object byte[] 24
$rng.GetBytes($tokBytes)
$Token = ([System.BitConverter]::ToString($tokBytes) -replace '-', '').ToLowerInvariant()

$Listener = $null
$BoundPort = 0
for ($p = $PreferredPort; $p -lt ($PreferredPort + 30); $p++) {
  try {
    $l = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $p)
    $l.Start()
    $Listener = $l
    $BoundPort = $p
    break
  } catch {
    continue
  }
}
if (-not $Listener) {
  Write-Error 'Failed to bind local loopback port.'
  exit 1
}

$IsElevated = $false
try {
  $wp = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
  $IsElevated = [bool]$wp.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
} catch {}

$StartedAt = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
$stateObj = @{
  port      = $BoundPort
  token     = $Token
  pid       = $PID
  elevated  = $IsElevated
  startedAt = $StartedAt
}
function Get-MonitorsArray {
  $mons = [AgComputerUseNative]::GetMonitors()
  $out = @()
  foreach ($m in $mons) {
    $out += @{
      index   = $m.index
      primary = [bool]$m.primary
      x       = $m.x
      y       = $m.y
      width   = $m.width
      height  = $m.height
    }
  }
  return $out
}

function Write-HttpJson {
  param($stream, [int]$statusCode, $payloadObj)
  $json = $payloadObj | ConvertTo-Json -Depth 6 -Compress
  $bodyBytes = [System.Text.Encoding]::UTF8.GetBytes($json)
  $statusText = if ($statusCode -eq 200) { 'OK' } elseif ($statusCode -eq 401) { 'Unauthorized' } elseif ($statusCode -eq 404) { 'Not Found' } else { 'Bad Request' }
  $hdr = "HTTP/1.1 $statusCode $statusText`r`nContent-Type: application/json; charset=utf-8`r`nContent-Length: $($bodyBytes.Length)`r`nConnection: close`r`n`r`n"
  $hdrBytes = [System.Text.Encoding]::ASCII.GetBytes($hdr)
  $stream.Write($hdrBytes, 0, $hdrBytes.Length)
  $stream.Write($bodyBytes, 0, $bodyBytes.Length)
  $stream.Flush()
}

function Read-HttpRequest($stream) {
  $ms = New-Object System.IO.MemoryStream
  $buf = New-Object byte[] 4096
  $headerEnd = -1
  $contentLength = 0
  while ($true) {
    $read = $stream.Read($buf, 0, $buf.Length)
    if ($read -le 0) { break }
    $ms.Write($buf, 0, $read)
    $arr = $ms.ToArray()
    if ($headerEnd -lt 0) {
      $text = [System.Text.Encoding]::UTF8.GetString($arr)
      $idx = $text.IndexOf("`r`n`r`n")
      if ($idx -ge 0) {
        $headerEnd = $idx + 4
        $hdrPart = $text.Substring(0, $idx)
        if ($hdrPart -match '(?i)Content-Length:\s*(\d+)') {
          $contentLength = [int]$Matches[1]
        }
      }
    }
    if ($headerEnd -ge 0 -and $arr.Length -ge ($headerEnd + $contentLength)) {
      break
    }
    if ($arr.Length -gt 2097152) { break }
  }
  $all = $ms.ToArray()
  if ($headerEnd -lt 0) { return $null }
  $hdrStr = [System.Text.Encoding]::UTF8.GetString($all, 0, $headerEnd - 4)
  $lines = $hdrStr -split "`r`n"
  $reqLine = ($lines[0] -split ' ')
  $method = $reqLine[0]
  $pathOnly = ($reqLine[1] -split '\?')[0]
  $headers = @{}
  for ($i = 1; $i -lt $lines.Length; $i++) {
    $c = $lines[$i].IndexOf(':')
    if ($c -gt 0) {
      $k = $lines[$i].Substring(0, $c).Trim().ToLowerInvariant()
      $v = $lines[$i].Substring($c + 1).Trim()
      $headers[$k] = $v
    }
  }
  $bodyStr = ''
  if ($contentLength -gt 0 -and $all.Length -ge ($headerEnd + $contentLength)) {
    $bodyStr = [System.Text.Encoding]::UTF8.GetString($all, $headerEnd, $contentLength)
  }
  return @{ method = $method; path = $pathOnly; headers = $headers; body = $bodyStr }
}

function Get-WalkCombo([string]$direction) {
  if ($direction -cnotmatch '\A(?:(?:up|down)(?:\+(?:left|right))?|left|right)\z') { throw 'INVALID_DIRECTION' }
  $file = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'My Games\Path of Exile 2\poe2_production_Config.ini'
  $section = ''
  $bindings = @{}
  $modes = @{}
  foreach ($row in [IO.File]::ReadAllLines($file)) {
    $line = $row.Trim()
    if ($line.StartsWith('[')) { $section = $line; continue }
    if ($section -ceq '[GENERAL]' -and $line -cmatch '^(last_selected_KBM_input_mode|user_input_mode)\s*=\s*(.*)$') {
      if ($modes.ContainsKey($Matches[1]) -or $Matches[2] -cne 'wasd') { throw 'UNSUPPORTED_INPUT_MODE' }
      $modes[$Matches[1]] = $true
    }
    if ($section -ceq '[WASD_ACTION_KEYS]' -and $line -cmatch '^move_(up|down|left|right)\s*=\s*(.*)$') {
      $name = $Matches[1]
      $code = $Matches[2]
      if ($bindings.ContainsKey($name) -or $code -notmatch '^(6[5-9]|[78][0-9]|90)$') { throw 'INVALID_MOVEMENT_KEY' }
      $key = [char][int]$code
      if ($bindings.ContainsValue($key)) { throw 'DUPLICATE_MOVEMENT_KEY' }
      $bindings[$name] = $key
    }
  }
  if ($modes.Count -ne 2 -or $bindings.Count -ne 4) { throw 'INVALID_MOVEMENT_CONFIG' }
  return (($direction.Split('+') | ForEach-Object { $bindings[$_] }) -join '+')
}

$MUTATING_ACTIONS = @('vision_hold','walk_pulse','market_text','transfer_boots','ice_start','ice_keep','ice_step','channel_start','channel_keep','move_start','move_keep','click', 'ctrl_click', 'mouse_move', 'press_key', 'capture_secondary', 'game_panel', 'mouse_curve', 'tree_zoom', 'stash_deposit', 'inspect_bag', 'open_vendor')
function Test-StrictInt($value) {
  return ($null -ne $value) -and (($value -is [int]) -or ($value -is [long]))
}
function Test-VisionSkillKey([string]$Key, [string]$ConfigPath = '') {
  if ($Key -cnotmatch '^[A-Z0-9]$') { return $false }
  if ($Key -cin @('W','A','S','D','X','I','C')) { return $false }
  $code = [int][char]$Key
  $file = if ($ConfigPath) { $ConfigPath } else { Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'My Games\Path of Exile 2\poe2_production_Config.ini' }
  if (-not [IO.File]::Exists($file)) { return $false }
  $lines = [IO.File]::ReadAllLines($file)
  $section = if ($lines -contains 'last_selected_KBM_input_mode=wasd') { '[WASD_ACTION_KEYS]' } else { '[ACTION_KEYS]' }
  $inWasd = $false
  $inActive = $false
  $boundSkill = $false
  foreach ($raw in $lines) {
    $line = $raw.Trim()
    if ($line.StartsWith('[')) {
      $inWasd = ($line -ceq '[WASD_ACTION_KEYS]')
      $inActive = ($line -ceq $section)
      continue
    }
    if ($inWasd -and $line -cmatch '^move_(up|down|left|right)\s*=\s*(.*)$' -and $Matches[2] -ceq "$code") {
      return $false
    }
    if ($inActive -and $line -cmatch '^use_bound_skill(?:[1-9]|1[0-3])=(.+)$' -and $Matches[1] -ceq "$code") {
      $boundSkill = $true
    }
  }
  return $boundSkill
}
function Test-GuidedSnapshot([string]$Expected, [string]$ConfigPath = '') {
  if ($Expected -cnotmatch '^[a-f0-9]{64}$') { return $false }
  if (-not $ConfigPath) {
    $ConfigPath = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'My Games\Path of Exile 2\poe2_production_Config.ini'
  }
  $sha = [Security.Cryptography.SHA256]::Create()
  try {
    $content = [IO.File]::ReadAllText($ConfigPath).Replace("`r`n", "`n").Replace("`r", "`n")
    $digest = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($content))
    return [BitConverter]::ToString($digest).Replace('-', '').ToLowerInvariant() -ceq $Expected
  } catch {
    return $false
  } finally {
    $sha.Dispose()
  }
}

function Test-GuidedBinding([string]$Key, [string]$LogicalAction, [string]$ConfigPath = '') {
  if ($Key -cnotmatch '^(?:[A-Z0-9]|Space|tab|right|left|x1)$') { return $false }
  $code = switch -CaseSensitive ($Key) {
    'Space' { 32 }
    'tab' { 9 }
    'right' { 2 }
    'left' { 1 }
    'x1' { 5 }
    default { [int][char]$Key }
  }
  $name = switch -CaseSensitive -Regex ($LogicalAction) {
    '^move_(up|down|left|right)$' {
      if ($InputOptionStep -cne $LogicalAction) { return $false }
      $LogicalAction
    }
    '^flask$' { 'use_flask_in_slot1' }
    '^open_tab_map$' { 'open_map' }
    '^dodge$' { 'use_dodge_roll' }
    '^skill_([1-8])$' { 'use_bound_skill' + $Matches[1] }
    default { return $false }
  }
  if (-not $ConfigPath) {
    $ConfigPath = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'My Games\Path of Exile 2\poe2_production_Config.ini'
  }
  if (-not [IO.File]::Exists($ConfigPath)) { return $false }
  $section = ''
  $selected = $false
  $mode = $false
  $matched = $false
  foreach ($rawLine in [IO.File]::ReadAllLines($ConfigPath)) {
    $line = $rawLine.Trim()
    if ($line.StartsWith('[')) { $section = $line; continue }
    if ($section -ceq '[GENERAL]') {
      if ($line -ceq 'last_selected_KBM_input_mode=wasd') { $selected = $true }
      if ($line -ceq 'user_input_mode=wasd') { $mode = $true }
    }
    if ($section -cne '[WASD_ACTION_KEYS]' -or $line -cnotmatch '^([a-zA-Z0-9_]+)\s*=\s*(\d+)(?:\s+0)?$') { continue }
    if ([int]$Matches[2] -ne $code) { continue }
    if ($code -eq 32 -and $LogicalAction -ceq 'dodge' -and $Matches[1] -ceq 'close_panels') { continue }
    if ($matched -or $Matches[1] -cne $name) { return $false }
    $matched = $true
  }
  return $selected -and $mode -and $matched
}

function Test-SkillBinding([string]$Key, [bool]$Dodge = $false) {
  if (-not $Dodge -and ($Key -cin @('1','2','Space') -or $Key -ieq 'tab' -or $Key -ieq 't' -or $Key -ieq 'esc')) { return $true }
  if ($Dodge -and $Key -cnotmatch '^(Space|[A-Z])$') { return $false }
  if ($Key -ceq 'Space') { $code = 32 } else {
  if ($Key -cnotmatch '^(?:(Ctrl|Shift)\+)?([A-Z0-9]|F(?:[1-9]|1[0-2]))$') { return $false }
  $keyName = $Matches[2]
  $modifier = if ($Matches[1] -eq 'Ctrl') { ' 2' } elseif ($Matches[1] -eq 'Shift') { ' 1' } else { '' }
  $code = if ($keyName.Length -eq 1) { [int][char]$keyName } else { 111 + [int]$keyName.Substring(1) }
  }
  $file = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'My Games\Path of Exile 2\poe2_production_Config.ini'
  if (-not [IO.File]::Exists($file)) { return $false }
  $lines = [IO.File]::ReadAllLines($file)
  $section = if ($lines -contains 'last_selected_KBM_input_mode=wasd') { '[WASD_ACTION_KEYS]' } else { '[ACTION_KEYS]' }
  $active = $false
  if (-not $Dodge -and $Key -ceq 'Ctrl+U') {
    $modes = @($lines | Where-Object { $_ -match '^last_selected_KBM_input_mode=' } | Select-Object -Unique)
    if ($modes.Count -gt 1) { return $false }
    $boundAtlas = $false
    foreach ($line in $lines) {
      if ($line.Trim().StartsWith('[')) { $active = $line.Trim() -ceq $section }
      if ($active -and $line -match '^\s*([^=\s]+)\s*=\s*85\s+2\s*$') {
        if ($boundAtlas -or $Matches[1] -ne 'open_atlas_passives_screen') { return $false }
        $boundAtlas = $true
      }
    }
    return $boundAtlas
  }
  foreach ($line in $lines) {
    if ($line.StartsWith('[')) { $active = $line -eq $section }
    if ($Dodge) {
      if ($active -and $line -eq "use_dodge_roll=$code") { return $true }
      continue
    }
    if ($active -and $line -match '^(?:use_bound_skill(?:[1-9]|1[0-3])|open_portal)=(.+)$' -and $Matches[1] -eq "$code$modifier") { return $true }
  }
  return $false
}
function Save-WorkerScreenshot {
  param($p, $shots)
  if (-not [AgComputerUseNative]::IsGame($shots.Hwnd, $shots.Pid)) { throw 'GAME_NOT_FOREGROUND' }
  [int]$x=0; [int]$y=0; [int]$w=0; [int]$h=0
  if (-not [AgComputerUseNative]::GetWindowBounds($shots.Hwnd, '', [ref]$x, [ref]$y, [ref]$w, [ref]$h)) { throw 'NO_WINDOW' }
  if ($null -ne $p -and ($p.PSObject.Properties.Name -contains 'portalRoi')) {
      $roi = $p.portalRoi
      if ($roi.Count -ne 6) { throw 'INVALID_PORTAL_RECT' }
      foreach ($value in $roi) {
          if ($value -isnot [int] -and $value -isnot [long]) { throw 'INVALID_PORTAL_RECT' }
      }
      $roiLeft, $roiTop, $roiWidth, $roiHeight, $roiSourceWidth, $roiSourceHeight = [int[]]$roi
      if ($roiSourceWidth -le 0 -or $roiSourceHeight -le 0 -or $roiWidth -le 0 -or $roiHeight -le 0) {
          throw 'Invalid portalRoi: dimensions must be positive'
      }
      if ($roiLeft -lt 0 -or $roiTop -lt 0 -or (([int64]$roiLeft + [int64]$roiWidth) -gt [int64]$roiSourceWidth) -or (([int64]$roiTop + [int64]$roiHeight) -gt [int64]$roiSourceHeight)) {
          throw 'Invalid portalRoi: out of source bounds'
      }
      if (([int64]$roiWidth * 100) -gt ([int64]$roiSourceWidth * 30) -or ([int64]$roiHeight * 100) -gt ([int64]$roiSourceHeight * 20)) {
          throw 'Invalid portalRoi: exceeds maximum allowed dimensions (0.30 width, 0.20 height)'
      }
      if ($w -le 0 -or $h -le 0) {
          throw 'Invalid game bounds for portalRoi capture'
      }

      $projLeft = $x + [int][math]::Floor(([double]$roiLeft * [double]$w) / [double]$roiSourceWidth)
      $projTop = $y + [int][math]::Floor(([double]$roiTop * [double]$h) / [double]$roiSourceHeight)
      $projRight = $x + [int][math]::Ceiling(([double]($roiLeft + $roiWidth) * [double]$w) / [double]$roiSourceWidth)
      $projBottom = $y + [int][math]::Ceiling(([double]($roiTop + $roiHeight) * [double]$h) / [double]$roiSourceHeight)

      $left = [math]::Max($x, [math]::Min($x + $w - 1, $projLeft))
      $top = [math]::Max($y, [math]::Min($y + $h - 1, $projTop))
      $right = [math]::Max($left + 1, [math]::Min($x + $w, $projRight))
      $bottom = [math]::Max($top + 1, [math]::Min($y + $h, $projBottom))
      $width = $right - $left
      $height = $bottom - $top
      if ($width -le 0 -or $height -le 0) {
          throw 'Invalid portalRoi: projected dimensions must be positive'
      }

      $outPath = Join-Path $shots.Dir 'portal_detail.png'
      if (($p.PSObject.Properties.Name -contains 'barDetail') -and $p.barDetail) {
          $outPath = Join-Path $shots.Dir 'bar_detail.png'
      }
      $capResult = [AgComputerUseNative]::CaptureScreenEx($outPath, $left, $top, $width, $height, -1, 'png', 0, 100)
      if (($capResult -is [bool] -and -not $capResult) -or -not (Test-Path -LiteralPath $outPath)) {
          throw 'Failed to capture portalRoi screenshot'
      }
      if (-not [AgComputerUseNative]::IsGame($shots.Hwnd, $shots.Pid)) {
          Remove-Item -LiteralPath $outPath -Force -ErrorAction SilentlyContinue
          throw 'Target window failed IsGame verification after portalRoi capture'
      }
      return @{ ok = $true; path = $outPath; imageWidth = $width; imageHeight = $height; format = 'png' }
  }
  $cropFallback = $false
  $fmtNorm = 'jpeg'
  $outPath = Join-Path $shots.Dir ('frame_' + ($shots.Slot % 12) + '.jpg')
  $shots.Slot++
  if ($p.PSObject.Properties.Name -contains 'gemDetail' -and $p.gemDetail -eq $true) {
    $outPath = Join-Path $shots.Dir 'gem_detail.jpg'
    $dims = [AgComputerUseNative]::CaptureScreenEx($outPath,$x,$y,$w,$h,-1,$fmtNorm,2560,97)
  } else {
    $dims = [AgComputerUseNative]::CaptureScreenEx($outPath,$x,$y,$w,$h,-1,$fmtNorm,960,90)
  }
  if (-not [AgComputerUseNative]::IsGame($shots.Hwnd, $shots.Pid)) { throw 'GAME_NOT_FOREGROUND' }
  $size = (Get-Item -LiteralPath $outPath).Length
  $cursor = [AgComputerUseNative]::GetVirtualScreenAndMouse()
  return @{
    cursorX = $cursor[4]
    cursorY = $cursor[5]
    ok           = $true
    path         = $outPath
    format       = $fmtNorm
    mimeType     = if ($fmtNorm -eq 'jpeg') { 'image/jpeg' } else { 'image/png' }
    originX      = $dims[0]
    originY      = $dims[1]
    cropX        = $dims[0]
    cropY        = $dims[1]
    cropWidth    = $dims[2]
    cropHeight   = $dims[3]
    cropFallback = $cropFallback
    width        = $dims[2]
    height       = $dims[3]
    screenWidth  = $dims[2]
    screenHeight = $dims[3]
    imageWidth   = $dims[4]
    imageHeight  = $dims[5]
    bytes        = $size
    monitors     = $shots.Monitors
  }
}

$shots = @{ Monitors = (Get-MonitorsArray); Dir = $ShotDir; Hwnd = $GameHwnd; Pid = $GamePid; Slot = 0 }
$captureSession = [System.Management.Automation.Runspaces.InitialSessionState]::CreateDefault()
foreach ($name in 'Save-WorkerScreenshot', 'Get-MonitorsArray', 'Write-HttpJson') {
  $source = (Get-Item -LiteralPath "Function:$name").Definition
  $captureSession.Commands.Add([System.Management.Automation.Runspaces.SessionStateFunctionEntry]::new($name, $source))
}
$capturePool = [runspacefactory]::CreateRunspacePool(1, 1, $captureSession, $Host)
$capturePool.Open()
$captures = [System.Collections.Generic.Queue[object]]::new()

function Complete-WorkerCaptures {
  param([switch]$Wait)
  while ($captures.Count -and ($Wait -or $captures.Peek().Pending.IsCompleted)) {
    $entry = $captures.Dequeue()
    try { $null = $entry.Pipeline.EndInvoke($entry.Pending) }
    finally { $entry.Pipeline.Dispose() }
  }
}

function Start-WorkerCapture($client, $params) {
  $pipeline = [powershell]::Create()
  $pipeline.RunspacePool = $capturePool
  $null = $pipeline.AddScript({
    param($connection, $request, $shots)
    $ErrorActionPreference = 'Stop'
    try {
      $stream = $connection.GetStream()
      $response = Save-WorkerScreenshot $request $shots
      Write-HttpJson $stream 200 $response
    } catch {
      try { Write-HttpJson $stream 400 @{ ok = $false; error = $_.Exception.Message } } catch {}
    } finally {
      $connection.Close()
    }
  }).AddArgument($client).AddArgument($params).AddArgument($shots)
  $captures.Enqueue(@{ Pipeline = $pipeline; Pending = $pipeline.BeginInvoke() })
}

function Get-HoldStateSnapshot {
  return @{
    iceHeld          = [bool][AgComputerUseNative]::IceHeld
    channelHeld      = [bool][AgComputerUseNative]::ChannelHeld
    moveHeld         = [bool][AgComputerUseNative]::MoveHeld
    visionHeld       = [bool][AgComputerUseNative]::VisionHeld
    iceEpoch         = [long][AgComputerUseNative]::IceEpoch
    releaseSeq       = [long][AgComputerUseNative]::IceReleaseSeq
    workerPid        = [int]$PID
    lastIceKeepAgeMs = [int][AgComputerUseNative]::LastIceKeepAgeMs
  }
}

function Test-InputOptionCommand([string]$step, [string]$action, $p) {
  if ($action -cin 'emergency_stop','status','shutdown') { return $true }
  if ($step -cin 'point_node','select_node','point_inventory_close','close_inventory') {
    if ($p.approvedAction -cne $step -or $p.ctrl -or $null -ne $p.keys) { return $false }
    if ($step -cin 'point_node','point_inventory_close') { return ($action -ceq 'mouse_curve' -and $p.duration -eq 90) }
    return ($action -ceq 'click' -and $p.approvedGesture -ceq 'click' -and $p.aimed -eq $true -and
            $p.button -ceq 'left' -and $p.holdMs -eq 40)
  }
  if ($step -cin 'move_up','move_down','move_left','move_right') {
    return ($action -ceq 'press_key' -and $p.approvedAction -ceq $step -and
            $p.keys -cin 'W','A','S','D' -and $p.approvedKey -ceq $p.keys -and $p.holdMs -eq 180 -and
            $null -eq $p.aimX -and $null -eq $p.aimY -and -not $p.ctrl)
  }
  if ($step -ceq 'open') {
    return ($action -ceq 'press_key' -and $p.keys -ceq 'O' -and $p.approvedKey -ceq 'O' -and
            $p.approvedAction -ceq 'open_options' -and $p.holdMs -eq 40)
  }
  if ($step -cnotin 'input','selector','point_wasd','wasd','apply','close','restore_selector','restore_mouse','point_stash','open_stash','point_close','close_stash','point_device','open_device','point_atlas_close','close_atlas' -or $p.approvedAction -cne $step) { return $false }
  if ($action -ceq 'mouse_curve') { return $step -cnotin 'wasd','open_stash','close_stash','open_device','close_atlas' -and $p.duration -eq 90 }
  if ($step -cin 'point_wasd','point_stash','point_close','point_device','point_atlas_close') { return $false }
  return ($action -ceq 'click' -and $p.approvedGesture -ceq 'click' -and $p.aimed -eq $true -and
          $p.button -ceq 'left' -and -not $p.ctrl -and $p.holdMs -eq 40)
}

function Handle-Action([string]$action, $p) {
  if ($InputOptionStep -and -not (Test-InputOptionCommand $InputOptionStep $action $p)) {
    return @{ok=$false;vetoed='not_an_option_control'}
  }
  if ($GuidedOnly -and $action -in $MUTATING_ACTIONS) {
    if (-not (Test-GuidedSnapshot $ApprovedBindingHash)) {
      [AgComputerUseNative]::ReleaseVisionHold()
      return @{ok=$false;vetoed='binding_changed'}
    }
    if (-not (Test-StrictInt $p.observedMs) -or @($p.observedClient).Count -ne 4) {
      [AgComputerUseNative]::ReleaseVisionHold()
      return @{ok=$true;vetoed='missing_observation'}
    }
    [AgComputerUseNative]::Observe($GameHwnd, [long]$p.observedMs, [int[]]$p.observedClient)
    if (-not [AgComputerUseNative]::ObservationCurrent()) {
      [AgComputerUseNative]::ReleaseVisionHold()
      return @{ok=$true;vetoed='stale_observation'}
    }
  }
  if ($GuidedOnly -and $action -in $MUTATING_ACTIONS -and $action -notin 'vision_hold','mouse_curve','click','press_key') {
    [AgComputerUseNative]::ReleaseVisionHold()
    return @{ok=$false;vetoed='unsupported_guided_action'}
  }
  if ($action -eq 'ice_release') {
    $reqSeq = 0
    if ($null -ne $p) {
      if ($p.PSObject.Properties.Name -contains 'releaseSeq' -and $null -ne $p.releaseSeq) { $reqSeq = [long]$p.releaseSeq }
      elseif ($p.PSObject.Properties.Name -contains 'cmdSeq' -and $null -ne $p.cmdSeq) { $reqSeq = [long]$p.cmdSeq }
    }
    $null = [AgComputerUseNative]::ReleaseIceWithSeq($reqSeq)
    $snap = Get-HoldStateSnapshot
    $snap['ok'] = (-not $snap.iceHeld)
    return $snap
  }
  if ($action -eq 'channel_release') {
    [AgComputerUseNative]::ReleaseChannel()
    $snap = Get-HoldStateSnapshot
    $snap['ok'] = (-not $snap.channelHeld)
    return $snap
  }
  if ($action -eq 'move_release') {
    [AgComputerUseNative]::ReleaseMove()
    $snap = Get-HoldStateSnapshot
    $snap['ok'] = (-not $snap.moveHeld)
    return $snap
  }
  if ($action -eq 'vision_release') {
    if ($null -eq $p -or -not ($p.PSObject.Properties.Name -contains 'owner') -or -not ($p.owner -is [string])) {
      return @{ ok = $false; error = 'INVALID_OWNER' }
    }
    if (-not ($p.PSObject.Properties.Name -contains 'seq') -or -not (Test-StrictInt $p.seq)) {
      return @{ ok = $false; error = 'INVALID_SEQ' }
    }
    [string]$relErr = ''
    $relOk = [AgComputerUseNative]::VisionRelease([string]$p.owner, [long]$p.seq, [ref]$relErr)
    if (-not $relOk) {
      return @{ ok = $false; error = $relErr }
    }
    return @{ ok = $true; direction = ''; attack = ''; seq = [long]$p.seq; visionAttackStats = [AgComputerUseNative]::VisionAttackStats }
  }
  $keepIceFlask = ($action -eq 'press_key' -and $p.keys -in '1','2' -and [AgComputerUseNative]::IceHeld)
  if (-not $keepIceFlask -and $action -in $MUTATING_ACTIONS -and $action -notin 'walk_pulse','ice_keep','ice_step','mouse_curve','mouse_move','ice_start') {
    [AgComputerUseNative]::ReleaseIce()
  }
  if ($action -in $MUTATING_ACTIONS -and $action -notin 'channel_keep','mouse_move','mouse_curve','channel_start') {
    [AgComputerUseNative]::ReleaseChannel()
  }
  if ($action -in $MUTATING_ACTIONS -and $action -notin 'move_start','move_keep','mouse_move','mouse_curve') {
    [AgComputerUseNative]::ReleaseMove()
  }
  if ($action -in $MUTATING_ACTIONS -and $action -notin 'vision_hold','mouse_curve') {
    [AgComputerUseNative]::ReleaseVisionHold()
  }
  if ($MUTATING_ACTIONS -contains $action -and [AgComputerUseNative]::EmergencyStopped) {
    [AgComputerUseNative]::ReleaseVisionHold()
    return @{
      ok      = $false
      error   = 'EMERGENCY_STOPPED'
      message = 'Esc 키로 긴급 중지되었습니다. 재개하려면 computer_resume을 호출하세요.'
    }
  }

  if ($action -in $MUTATING_ACTIONS -or $action -eq 'release_interrupted_movement') {
    if (-not [AgComputerUseNative]::IsGame($GameHwnd, $GamePid)) { [AgComputerUseNative]::ReleaseVisionHold(); throw 'GAME_NOT_FOREGROUND' }
    foreach ($stop in 'reflex_stop.flag','reflex_pause.flag','continuous_stream_stop.flag','debug_overlay_stop.flag') {
      if ([IO.File]::Exists((Join-Path $StateDir $stop))) { [AgComputerUseNative]::ReleaseVisionHold(); throw 'STOPPED' }
    }
    if ($action -eq 'press_key') {
      if ($GuidedOnly) {
        if ($InputOptionStep -cne 'open' -and -not (Test-GuidedBinding ([string]$p.keys) ([string]$p.approvedAction))) {
          return @{ok=$false;vetoed='binding_changed'}
        }
      } elseif (-not (Test-SkillBinding ([string]$p.keys) ($p.PSObject.Properties.Name -contains 'dodge' -and $p.dodge -eq $true))) {
        throw 'INVALID_KEY'
      }
    }
    if ($action -eq 'channel_start' -and -not (Test-SkillBinding ([string]$p.keys) $false)) { throw 'INVALID_KEY' }
    if ($action -in 'transfer_boots','ice_start','ice_step','move_start','move_keep','click','ctrl_click','mouse_curve','stash_deposit','inspect_bag','open_vendor' -or ($action -in 'channel_start','channel_keep' -and $null -ne $p.x -and $null -ne $p.y)) {
      [int]$left=0; [int]$top=0; [int]$width=0; [int]$height=0
      if (-not [AgComputerUseNative]::GetWindowBounds($GameHwnd, '', [ref]$left,[ref]$top,[ref]$width,[ref]$height)) { throw 'NO_WINDOW' }
      if ([int]$p.x -lt $left+5 -or [int]$p.x -ge $left+$width-5 -or [int]$p.y -lt $top+35 -or [int]$p.y -ge $top+$height-5) { throw 'OUTSIDE_GAME' }

    }
  }
  switch ($action) {
    'release_interrupted_movement' {
      if (-not (Test-StrictInt $p.inputSeq) -or -not (Test-StrictInt $p.mouseSeq)) { throw 'INVALID_SEQ' }
      $ok = [AgComputerUseNative]::ReleaseInterruptedMovement($GameHwnd, $GamePid, [uint16[]]$p.keys, [int]$p.inputSeq, [int]$p.mouseSeq)
      return @{ ok = $ok }
    }
    'focus_window' {
      return @{ ok = [AgComputerUseNative]::ActivateGame($GameHwnd, $GamePid) }
    }
    'reset_user_input' {
      [AgComputerUseNative]::ResetUserInputTracking()
      [long]$lastMs = 0
      $seqSnap = [AgComputerUseNative]::SnapshotUserInputState([ref]$lastMs)
      return @{
        ok = $true
        userInputSeq = $seqSnap[0]
        userKeySeq = $seqSnap[1]
        userMouseSustainedSeq = $seqSnap[2]
        userMouseTouchSeq = $seqSnap[3]
      }
    }
    'status' {
      $sm = [AgComputerUseNative]::GetVirtualScreenAndMouse()
      $monitors = $shots.Monitors
      [long]$lastMs = 0
      $seqSnap = [AgComputerUseNative]::SnapshotUserInputState([ref]$lastMs)
      return @{
        ok               = $true
        pid              = $PID
        workerPid        = [int]$PID
        port             = $BoundPort
        elevated         = $IsElevated
        width            = $sm[2]
        height           = $sm[3]
        virtualScreen    = @{ x = $sm[0]; y = $sm[1]; width = $sm[2]; height = $sm[3] }
        monitors         = $monitors
        mouseX           = $sm[4]
        mouseY           = $sm[5]
        iceHeld          = [bool][AgComputerUseNative]::IceHeld
        channelHeld      = [bool][AgComputerUseNative]::ChannelHeld
        moveHeld         = [bool][AgComputerUseNative]::MoveHeld
        visionAttackStats = [AgComputerUseNative]::VisionAttackStats
        visionHeld       = [bool][AgComputerUseNative]::VisionHeld
        visionDirection  = [string][AgComputerUseNative]::VisionDirection
        visionAttack     = [string][AgComputerUseNative]::VisionAttack
        iceEpoch         = [long][AgComputerUseNative]::IceEpoch
        releaseSeq       = [long][AgComputerUseNative]::IceReleaseSeq
        lastIceKeepAgeMs = [int][AgComputerUseNative]::LastIceKeepAgeMs
        overlayActive    = [bool][AgComputerUseNative]::OverlayActive
        cursorActive     = [bool][AgComputerUseNative]::CursorApplied
        emergencyStopped = [bool][AgComputerUseNative]::EmergencyStopped
        userInputSeq     = [int]$seqSnap[0]
        userKeySeq       = [int]$seqSnap[1]
        userMouseSustainedSeq = [int]$seqSnap[2]
        userMouseTouchSeq = [int]$seqSnap[3]
        lastUserInputMs  = [long]$lastMs
        uptimeMs         = ([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() - $StartedAt)
      }
    }
    'market_text' {
      if ($p.text -cnotmatch '^[가-힣A-Za-z0-9 ]{2,64}$') { throw 'INVALID_BASE_TYPE' }
      return @{ok=[AgComputerUseNative]::MarketText([string]$p.text,$GameHwnd,$GamePid,$StateDir)}
    }
    'transfer_boots' {
      $col=[int]$p.col
      $row=[int]$p.row
      if ($col -lt 0 -or $col -gt 10 -or $row -lt 0 -or $row -gt 3 -or [Math]::Round($height*960/$width) -ne 576) { throw 'INVALID_BAG_CELL' }
      $bagX=$left+[Math]::Round((636+27*$col)*$width/960)
      $bagY=$top+[Math]::Round((334+27*$row)*$height/576)
      if ($p.mode -eq 'equip') {
        if ($p.x -ne $bagX -or $p.y -ne $bagY) { throw 'INVALID_BOOT_SOURCE' }
        $tx=$left+[Math]::Round(854*$width/960)
        $ty=$top+[Math]::Round(220*$height/576)
      } elseif ($p.mode -eq 'buy' -and $p.x -lt $left+$width*.60 -and $p.y -gt $top+$height*.13 -and $p.y -lt $top+$height*.8) {
        $tx=$bagX
        $ty=$bagY
      } else { throw 'INVALID_BOOT_TRANSFER' }
      return @{ok=[AgComputerUseNative]::TransferBoots([int]$p.x,[int]$p.y,$tx,$ty,$GameHwnd,$GamePid,$StateDir)}
    }
    'game_panel' {
      $keys = @{world='U'; town_portal='B'; market='/'; inventory='I'; character='C'; skills='G'; passives='P'; options='O'}[[string]$p.panel]
      if (-not $keys) { throw 'INVALID_PANEL' }
      $ok = [AgComputerUseNative]::PressKeys($keys, 0, $GameHwnd, $GamePid, $StateDir)
      return @{ ok = $ok }
    }
    'capture_secondary' {
      if (-not [AgComputerUseNative]::SetSecondaryBar($true)) { throw 'MODIFIER_BUSY' }
      try {
        [Threading.Thread]::Sleep(90)
        if ([AgComputerUseNative]::EmergencyStopped) { throw 'EMERGENCY_STOPPED' }
        return Save-WorkerScreenshot $p $shots
      } finally {
        $null = [AgComputerUseNative]::SetSecondaryBar($false)
      }
    }
    'mouse_curve' {
      $moved = [AgComputerUseNative]::MoveCurve([int]$p.x, [int]$p.y, [int]$p.duration, $GameHwnd, $GamePid, $StateDir)
      if (($InputOptionStep -or $GuidedOnly) -and -not $moved) {
        $why = 'cursor_move_failed'
        if ([AgComputerUseNative]::EmergencyStopped) { $why = 'emergency_stop' }
        elseif (-not [AgComputerUseNative]::IsGame($GameHwnd, $GamePid)) { $why = 'lost_focus' }
        elseif (-not [AgComputerUseNative]::IsVisionStateDirHealthy($StateDir)) { $why = 'guard_unavailable' }
        elseif (-not [AgComputerUseNative]::ObservationCurrent()) { $why = 'stale_observation' }
        if (-not $InputOptionStep) { return @{ok=$false;error=$why} }
        return @{ok=$false;vetoed=$why}
      }
      return @{ok=$moved}
    }
    'tree_zoom' {
      return @{ ok = [AgComputerUseNative]::ZoomOut($GameHwnd, $GamePid, $StateDir) }
    }
    'inventory_gold' {
      $numbers = [AgComputerUseNative]::InventoryGold($GameHwnd,$GamePid,$StateDir)
      return @{ ok = [bool]$numbers; image = $numbers }
    }
    'open_vendor' {
      return @{ ok = [AgComputerUseNative]::OpenVendor([int]$p.x,[int]$p.y,$GameHwnd,$GamePid,$StateDir) }
    }
    { $_ -in 'stash_deposit','inspect_bag' } {
      $col = [int]$p.col
      $row = [int]$p.row
      if ($null -eq $p.col -or $null -eq $p.row -or $col -lt 0 -or $col -ge 12 -or $row -lt 0 -or $row -ge 5 -or
          [Math]::Round($height*960/$width) -ne 576 -or
          [int]$p.x -ne $left+[Math]::Round((636+27*$col)*$width/960) -or
          [int]$p.y -ne $top+[Math]::Round((334+27*$row)*$height/576)) { throw 'INVALID_BAG_CELL' }
      if ($action -eq 'inspect_bag') {
        [string]$copyError = ""
        $item = [AgComputerUseNative]::CopyBagItem([int]$p.x,[int]$p.y,$GameHwnd,$GamePid,$StateDir,[ref]$copyError)
        return @{ ok = [bool]$item; item = $item; error = $copyError }
      }
      return @{ ok = [AgComputerUseNative]::Deposit([int]$p.x,[int]$p.y,$GameHwnd,$GamePid,$StateDir) }
    }
    'mouse_move' {
      [AgComputerUseNative]::MouseMove([int]$p.x, [int]$p.y)
      return @{ ok = $true; x = [int]$p.x; y = [int]$p.y }
    }
    'ctrl_click' {
      $x = [int]$p.x
      $y = [int]$p.y
      [AgComputerUseNative]::MouseMove($x, $y)
      return @{ ok = [AgComputerUseNative]::Deposit($x, $y, $GameHwnd, $GamePid, $StateDir); x = $x; y = $y }
    }
    { $_ -in 'ice_start','ice_keep','ice_step' } {
      $expEpoch = -1
      $cmdSeq = 0
      if ($null -ne $p) {
        if ($p.PSObject.Properties.Name -contains 'iceEpoch' -and $null -ne $p.iceEpoch) { $expEpoch = [long]$p.iceEpoch }
        if ($p.PSObject.Properties.Name -contains 'cmdSeq' -and $null -ne $p.cmdSeq) { $cmdSeq = [long]$p.cmdSeq }
      }
      $ok=[AgComputerUseNative]::IceAttackGen([int]$p.x,[int]$p.y,$GameHwnd,$GamePid,$StateDir,($action -eq 'ice_start'),$expEpoch,$cmdSeq)
      if ($ok -and $action -eq 'ice_step') {
        [AgComputerUseNative]::MouseClick([int]$p.x,[int]$p.y,$false,'left',1,25)
      }
      $snap = Get-HoldStateSnapshot
      $snap['ok'] = [bool]$ok
      if ($action -eq 'ice_start' -and $ok) { $snap['rightDownMs'] = [AgComputerUseNative]::LastRightDownMs }
      if (-not $ok -and $expEpoch -gt 0 -and $expEpoch -ne $snap.iceEpoch) {
        $snap['staleEpoch'] = $true
      }
      return $snap
    }
    { $_ -in 'channel_start','channel_keep' } {
      $hasPos = ($null -ne $p.x -and $null -ne $p.y)
      $cx = if ($hasPos) { [int]$p.x } else { 0 }
      $cy = if ($hasPos) { [int]$p.y } else { 0 }
      $keys = if ($p.PSObject.Properties.Name -contains 'keys' -and $p.keys) { [string]$p.keys } else { '' }
      $ok = [AgComputerUseNative]::ChannelSkill($keys, $cx, $cy, $hasPos, $GameHwnd, $GamePid, $StateDir, ($action -eq 'channel_start'))
      $snap = Get-HoldStateSnapshot
      $snap['ok'] = [bool]$ok
      return $snap
    }
    { $_ -in 'move_start','move_keep' } {
      $ok = [AgComputerUseNative]::MoveSteer([int]$p.x, [int]$p.y, $GameHwnd, $GamePid, $StateDir, ($action -eq 'move_start'))
      return @{ ok = $ok; moveHeld = [bool][AgComputerUseNative]::MoveHeld }
    }
    'click' {
      $hasPos = ($null -ne $p.x -and $null -ne $p.y)
      $x = if ($hasPos) { [int]$p.x } else { 0 }
      $y = if ($hasPos) { [int]$p.y } else { 0 }
      $btn = if ($p.button) { [string]$p.button } else { 'left' }
      $clicks = 1
      $holdMs = if ($null -ne $p.holdMs) { [int]$p.holdMs } else { 10 }
      if ($holdMs -lt 5) { $holdMs = 5 } elseif ($holdMs -gt 200) { $holdMs = 200 }
      if ($GuidedOnly) {
        if (-not $hasPos -or $p.aimed -ne $true) { return @{ok=$false;vetoed='unaimed_click'} }
        $transfer = ($p.PSObject.Properties.Name -contains 'ctrl') -and $p.ctrl -eq $true
        if ($p.approvedGesture -ceq 'play') {
          if ($transfer -or $p.approvedAction -cnotmatch '^skill_[1-8]$' -or
              -not (Test-GuidedBinding $btn ([string]$p.approvedAction))) {
            return @{ok=$false;vetoed='binding_changed'}
          }
        } elseif ($btn -cne 'left' -or $p.approvedGesture -cnotin 'click','transfer' -or
                  $transfer -ne ($p.approvedGesture -ceq 'transfer') -or
                  ($transfer -and $p.approvedAction -cne 'stone')) {
          return @{ok=$false;vetoed='unexpected_click'}
        }
        $ok = [AgComputerUseNative]::TryGuidedClick($x,$y,$btn,$holdMs,$transfer,$GameHwnd,$GamePid,$StateDir)
        if ([AgComputerUseNative]::EmergencyStopped) {
          return @{ok=$false; error='EMERGENCY_STOPPED'; pendingReleases=[AgComputerUseNative]::PendingGuidedReleases}
        }
        if (-not $ok) { return @{ok=$true;vetoed='guarded_click'} }
        if ($InputOptionStep) {
          return @{ok=$true;button=$btn;clicks=1;ctrl=$false;holdMs=$holdMs;releasedAtTick=[AgComputerUseNative]::LastGuidedLeftUpTick}
        }
        return @{ok=$true;button=$btn;clicks=1;ctrl=$transfer;holdMs=$holdMs}
      }
      if ($btn -eq 'right' -and $hasPos -and ($p.PSObject.Properties.Name -contains 'aimed') -and $p.aimed) {
        $ok = [AgComputerUseNative]::ClickAimed($x,$y,$holdMs,$GameHwnd,$GamePid,$StateDir)
        if (-not $ok) { return @{ ok = $false; error = 'INPUT_BLOCKED' } }
        return @{ ok = $true; rightDownMs = [AgComputerUseNative]::LastRightDownMs }
      }
      if (($p.PSObject.Properties.Name -contains 'ctrl') -and $p.ctrl) {
        [AgComputerUseNative]::CtrlMouseClick($x, $y, $hasPos, $btn, $clicks, $holdMs)
        return @{ ok = $true; button = $btn; clicks = $clicks; holdMs = $holdMs; ctrl = $true }
      }
      [AgComputerUseNative]::MouseClick($x, $y, $hasPos, $btn, $clicks, $holdMs)
      if ($btn -eq 'right') { return @{ ok = $true; button = $btn; clicks = $clicks; holdMs = $holdMs; rightDownMs = [AgComputerUseNative]::LastRightDownMs } }
      return @{ ok = $true; button = $btn; clicks = $clicks; holdMs = $holdMs }
    }
    'walk_pulse' {
      $hold = [int]$p.holdMs
      if ($hold -lt 100 -or $hold -gt 180) { throw 'INVALID_WALK_DURATION' }
      $combo = Get-WalkCombo ([string]$p.direction)
      if ($p.PSObject.Properties.Name -contains 'iceEpoch') {
        if ([long]$p.iceEpoch -le 0 -or -not [AgComputerUseNative]::IceAttackGen(0,0,$GameHwnd,$GamePid,$StateDir,$false,[long]$p.iceEpoch,[long]$p.cmdSeq)) {
          return @{ok=$false;error='LOCK_LOST'}
        }
      }
      $ok = [AgComputerUseNative]::PressKeys($combo,$hold,$GameHwnd,$GamePid,$StateDir)
      $snap = Get-HoldStateSnapshot
      $snap['ok'] = [bool]$ok
      $snap['keys'] = $combo
      return $snap
    }
    'press_key' {
      $keys = [string]$p.keys
      if ($GuidedOnly -and ($p.approvedKey -isnot [string] -or $p.approvedKey -cne $keys -or
          $keys -cnotmatch '^(?:[A-Z0-9]|Space|tab)$')) {
        return @{ok=$false;vetoed='key_not_approved'}
      }
      $hold = [Math]::Max(0, [Math]::Min(1500, [int]$p.holdMs))
      $aimX = [int]::MinValue
      $aimY = [int]::MinValue
      $walkDemo = $InputOptionStep -cin 'move_up','move_down','move_left','move_right'
      if ($GuidedOnly -and $InputOptionStep -cne 'open' -and -not $walkDemo -and ($p.approvedAction -notin 'flask','open_tab_map' -or $null -ne $p.aimX -or $null -ne $p.aimY)) {
        if (-not (Test-StrictInt $p.aimX) -or -not (Test-StrictInt $p.aimY)) {
          return @{ok=$false; vetoed='unverified_aim'}
        }
        $aimX = [int]$p.aimX
        $aimY = [int]$p.aimY
      }
      if (-not [AgComputerUseNative]::PressKeys($keys,$hold,$GameHwnd,$GamePid,$StateDir,$aimX,$aimY)) {
          return @{ok=$false}
      }
      if ([AgComputerUseNative]::EmergencyStopped) { return @{ok=$false; error='EMERGENCY_STOPPED'} }
      if ($walkDemo) {
        return @{ok=$true;keys=$keys;holdMs=$hold;releasedAtTick=[AgComputerUseNative]::LastGuidedKeyUpTick}
      }
      return @{ok=$true;keys=$keys;holdMs=$hold}
    }
    'vision_hold' {
      if ($null -eq $p -or -not ($p.PSObject.Properties.Name -contains 'owner') -or -not ($p.owner -is [string])) {
        return @{ ok = $false; error = 'INVALID_OWNER' }
      }
      $ownerVal = [string]$p.owner
      if (-not [AgComputerUseNative]::IsValidVisionOwner($ownerVal)) {
        return @{ ok = $false; error = 'INVALID_OWNER' }
      }
      if (-not ($p.PSObject.Properties.Name -contains 'seq') -or -not (Test-StrictInt $p.seq)) {
        return @{ ok = $false; error = 'INVALID_SEQ' }
      }
      $seqVal = [long]$p.seq
      if (-not ($p.PSObject.Properties.Name -contains 'leaseMs') -or -not (Test-StrictInt $p.leaseMs)) {
        return @{ ok = $false; error = 'INVALID_LEASE' }
      }
      $leaseVal = [int]$p.leaseMs
      if ($leaseVal -lt 1 -or $leaseVal -gt 350) {
        return @{ ok = $false; error = 'INVALID_LEASE' }
      }
      if (-not ($p.PSObject.Properties.Name -contains 'direction') -or -not ($p.direction -is [string])) {
        return @{ ok = $false; error = 'INVALID_DIRECTION' }
      }
      $dirVal = [string]$p.direction
      if (-not [AgComputerUseNative]::IsCanonicalVisionDirection($dirVal)) {
        return @{ ok = $false; error = 'INVALID_DIRECTION' }
      }
      if (-not ($p.PSObject.Properties.Name -contains 'attack') -or -not ($p.attack -is [string])) {
        return @{ ok = $false; error = 'INVALID_ATTACK' }
      }
      $atkVal = [string]$p.attack
      if ([IO.File]::Exists((Join-Path $StateDir 'panel_hold.flag'))) {
        [AgComputerUseNative]::ReleaseVisionHold()
        return @{ ok = $false; error = 'PANEL_HOLD' }
      }
      [uint16[]]$moveVks = @()
      if ($dirVal.Length -gt 0) {
        $combo = Get-WalkCombo $dirVal
        $moveVks = [uint16[]]@($combo.Split('+') | ForEach-Object { [uint16][char]$_ })
      }
      $attackIsRight = $false
      [uint16]$attackVk = 0
      if ($atkVal -ceq 'right') {
        $attackIsRight = $true
      } elseif ($atkVal -cmatch '^channel:([A-Z0-9])$') {
        $skillKey = $Matches[1]
        if (-not (Test-VisionSkillKey $skillKey)) {
          return @{ ok = $false; error = 'INVALID_KEY' }
        }
        $attackVk = [uint16][char]$skillKey
        if ($moveVks -contains $attackVk) {
          return @{ ok = $false; error = 'INVALID_ATTACK' }
        }
      } elseif ($atkVal.Length -gt 0) {
        return @{ ok = $false; error = 'INVALID_ATTACK' }
      }
      [string]$holdErr = ''
      if ($GuidedOnly -and $atkVal.Length -gt 0) {
        $attackKey = if ($attackIsRight) { 'right' } else { [string][char]$attackVk }
        if ($p.approvedAction -cnotmatch '^skill_[1-8]$' -or
            -not (Test-GuidedBinding $attackKey ([string]$p.approvedAction))) {
          [AgComputerUseNative]::ReleaseVisionHold()
          return @{ok=$false;vetoed='binding_changed'}
        }
      }
      $aimX = [int]::MinValue
      $aimY = [int]::MinValue
      if ($GuidedOnly -and $atkVal.Length -gt 0) {
        if (-not (Test-StrictInt $p.aimX) -or -not (Test-StrictInt $p.aimY)) {
          [AgComputerUseNative]::ReleaseVisionHold()
          return @{ok=$false;error='ATTACK_CURSOR_BLOCKED'}
        }
        $aimX = [int]$p.aimX
        $aimY = [int]$p.aimY
      }
      $ok = [AgComputerUseNative]::VisionHold($ownerVal, $seqVal, $dirVal, $moveVks, $atkVal, $attackIsRight, $attackVk, $leaseVal, $GameHwnd, $GamePid, $StateDir, [ref]$holdErr, $aimX, $aimY)
      if (-not $ok) {
        return @{ ok = $false; error = $holdErr }
      }
      return @{ ok = $true; direction = $dirVal; attack = $atkVal; seq = $seqVal; visionAttackStats = [AgComputerUseNative]::VisionAttackStats }
    }
    default {
      return @{ ok = $false; error = "Unknown action: $action" }
    }
  }
}

try {
  $tmpState = "$StateFile.$PID.tmp"
  [System.IO.File]::WriteAllText($tmpState, ($stateObj | ConvertTo-Json -Compress), [System.Text.UTF8Encoding]::new($false))
  Move-Item -LiteralPath $tmpState -Destination $StateFile -Force
  while ($true) {
    $client = $null
    try {
      $accept = $Listener.AcceptTcpClientAsync()
      while (-not $accept.Wait(300)) {
        if ($owner.HasExited) { [AgComputerUseNative]::ReleaseVisionHold(); return }
      }
      $client = $accept.Result
    } catch {
      Start-Sleep -Milliseconds 100
      continue
    }
    try {
      $client.ReceiveTimeout = 10000
      $client.SendTimeout = 10000
      $stream = $client.GetStream()
      $req = Read-HttpRequest $stream
      if ($owner.HasExited) { [AgComputerUseNative]::ReleaseVisionHold(); return }
      if (-not $req) { continue }
      Complete-WorkerCaptures

      if ($req.path -eq '/health' -and $req.method -eq 'GET') {
        $sm = [AgComputerUseNative]::GetVirtualScreenAndMouse()
        Write-HttpJson $stream 200 @{
          ok               = $true
          service          = 'antigravity-computer-use-worker'
          pid              = $PID
          port             = $BoundPort
          elevated         = $IsElevated
          width            = $sm[2]
          height           = $sm[3]
          emergencyStopped = [bool][AgComputerUseNative]::EmergencyStopped
        }
        continue
      }

      if ($req.path -eq '/action' -and $req.method -eq 'POST') {
        $hdrTok = $req.headers['x-ag-cu-token']
        if ($hdrTok -ne $Token) {
          Write-HttpJson $stream 401 @{ ok = $false; error = 'Unauthorized' }
          continue
        }
        $payload = $req.body | ConvertFrom-Json
        $act = [string]$payload.action
        $params = if ($payload.params) { $payload.params } else { @{} }
        if ($act -eq 'screenshot') {
          if ($captures.Count -ge 2) {
            Write-HttpJson $stream 200 @{ ok = $false; error = 'CAPTURE_BUSY' }
            continue
          }
          Start-WorkerCapture $client $params
          $client = $null
          continue
        }
        if ($act -notin @('status', 'emergency_stop', 'ice_release', 'channel_release', 'move_release', 'vision_release', 'vision_hold', 'mouse_curve', 'ice_start', 'ice_keep', 'ice_step', 'walk_pulse', 'click', 'press_key')) { Complete-WorkerCaptures -Wait }
        if ($act -eq 'shutdown') {
          [AgComputerUseNative]::ReleaseVisionHold()
          $drained = [AgComputerUseNative]::DrainGuidedReleases(250)
          if (-not $drained) {
            [IO.File]::WriteAllText((Join-Path $StateDir 'guided_release_failed.flag'),
              ('vk:' + ([AgComputerUseNative]::PendingGuidedKeys -join ',')))
          }
          Write-HttpJson $stream 200 @{ ok = $drained; shutdown = $true; pendingReleases = [AgComputerUseNative]::PendingGuidedReleases }
          break
        }
        $receivedMs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
        if ($InputOptionStep) {
          try { $res = Handle-Action $act $params }
          catch {
            $why = $_.Exception.Message
            if ($why -cnotin 'GAME_NOT_FOREGROUND','NO_WINDOW','OUTSIDE_GAME','STOPPED','INVALID_KEY') {
              $why = $_.Exception.GetType().Name
            }
            $res = @{ok=$false;vetoed=$why}
          }
        } else {
          $res = Handle-Action $act $params
        }
        if ($act -in "click","ice_start") { $res["receivedMs"] = $receivedMs }
        Write-HttpJson $stream 200 $res
        continue
      }

      Write-HttpJson $stream 404 @{ ok = $false; error = 'Not found' }
    } catch {
      try { Write-HttpJson $stream 400 @{ ok = $false; error = $_.Exception.Message } } catch {}
    } finally {
      if ($client) { $client.Close() }
    }
  }
} finally {
  [AgComputerUseNative]::ReleaseVisionHold()
  [AgComputerUseNative]::ReleaseIce()
  [AgComputerUseNative]::ReleaseChannel()
  [AgComputerUseNative]::ReleaseMove()
  Complete-WorkerCaptures -Wait
  $capturePool.Dispose()

  if (-not [AgComputerUseNative]::DrainGuidedReleases(800)) {
    $failure = Join-Path $StateDir 'guided_release_failed.flag'
    [IO.File]::WriteAllText($failure, ('vk:' + ([AgComputerUseNative]::PendingGuidedKeys -join ',')))
  }
  [AgComputerUseNative]::StopMonitor()

  try { $Listener.Stop() } catch {}
  try {
    if (Test-Path $StateFile) {
      $cur = Get-Content $StateFile -Raw | ConvertFrom-Json
      if ($cur.pid -eq $PID) { Remove-Item -Force $StateFile -ErrorAction SilentlyContinue }
    }
  } catch {}
}
