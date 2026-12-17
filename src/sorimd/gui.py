"""User-friendly Windows/macOS/Linux GUI for recording .m4a, mic check, and local STT."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import subprocess
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, simpledialog, ttk
from typing import Any

import numpy as np

from sorimd import __version__
from sorimd.audio import probe_audio
from sorimd.crispasr_runtime import (
    find_crispasr_library,
    install_crispasr_runtime,
    is_crispasr_vulkan,
)
from sorimd.doctor import default_cpu_threads
from sorimd.engines import TranscribeConfig, create_engine, resolve_engine_name
from sorimd.formatter import (
    FormatOptions,
    dump_json,
    render_json_document,
    render_markdown,
)
from sorimd.gui_prefs import (
    GuiPreferences,
    list_recordings_in_dir,
    load_gui_prefs,
    rename_recording_and_transcripts,
    save_gui_prefs,
)
from sorimd.models import (
    COHERE_HIGH_QUALITY_ALIAS,
    COHERE_LOW_MEM_ALIAS,
    COHERE_NANO_ALIAS,
    DEFAULT_MODEL,
    SUPPORTED_AUDIO_EXTENSIONS,
    format_hms,
    pull_crispasr_model,
)
from sorimd.power import ThreadSleepGuard, prevent_system_sleep
from sorimd.recorder import (
    MIN_DB,
    WAV_PART_SUFFIX,
    AudioMeterSnapshot,
    AudioPlayer,
    AudioRecorder,
    InputDeviceInfo,
    LoopbackDeviceInfo,
    MicCheckResult,
    analyze_mic_samples,
    encode_wav_to_m4a,
    find_unfinished_recordings,
    is_loopback_supported,
    list_input_devices,
    list_loopback_devices,
    recover_unfinished_recording,
)
from sorimd.telemetry import (
    ProgressTracker,
    ResourceMonitor,
    format_clock,
    format_duration_short,
)
from sorimd.updater import (
    apply_update,
    check_for_updates,
    collect_gui_status_snapshot,
)
from sorimd.vulkan import detect_vulkan_devices


def _open_path_in_os(target: Path) -> None:
    system = platform.system()
    if system == "Windows":
        os.startfile(str(target))  # type: ignore[attr-defined]
    elif system == "Darwin":
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])


def _open_in_text_editor(target: Path) -> None:
    """Open a transcript in a lightweight OS text editor (Notepad / TextEdit)."""
    system = platform.system()
    if system == "Windows":
        subprocess.Popen(["notepad.exe", str(target)])
    elif system == "Darwin":
        subprocess.Popen(["open", "-a", "TextEdit", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])


def _strip_frontmatter(markdown_text: str) -> str:
    if markdown_text.startswith("---\n") or markdown_text.startswith("---\r\n"):
        lines = markdown_text.splitlines()
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                return "\n".join(lines[idx + 1 :]).lstrip()
    return markdown_text


_TS_HMS_RE = re.compile(r"\[(\d{2}:\d{2}:\d{2})(?:\s*-\s*\d{2}:\d{2}:\d{2})?\]")
_LOW_DISK_WARNING_BYTES = 1024 * 1024 * 1024  # 1 GB


def _parse_hms_to_seconds(hms: str) -> float:
    parts = hms.strip().split(":")
    if len(parts) != 3:
        return 0.0
    hh, mm, ss = (int(p) for p in parts)
    return float(hh * 3600 + mm * 60 + ss)


def _find_paired_audio_for_transcript(md_path: Path) -> Path | None:
    """Locate the sibling audio recording file for `<stem>.transcript.md`."""
    resolved = md_path.expanduser().resolve()
    name = resolved.name
    if name.lower().endswith(".transcript.md"):
        stem = name[: -len(".transcript.md")]
    else:
        stem = resolved.stem
    for ext in SUPPORTED_AUDIO_EXTENSIONS:
        cand = resolved.with_name(f"{stem}{ext}")
        if cand.is_file():
            return cand
    return None


def _build_llm_meeting_prompt(
    markdown_text: str,
    *,
    context_path: Path | None = None,
) -> str:
    """Combine a structured meeting-notes prompt + optional correction context + transcript body."""
    body = _strip_frontmatter(markdown_text)
    sections: list[str] = [
        "아래 음성 전사 원문을 바탕으로 구조화된 한국어 회의록을 작성해 주세요.",
        "",
        "## 정리 지침",
        "1. 원문의 시간대(`[HH:MM:SS]`) 근거를 유지하며 안건별로 요약해 주세요.",
        "2. 결정 사항 / 보류·확인 필요 사항 / 액션 아이템(담당·기한)을 구분해 정리해 주세요.",
        "3. 발음 오인식이 의심되는 고유명사는 아래 컨텍스트/교정표를 우선 적용하고, 불확실한 숫자·명칭은 `*(STT 확인 필요)*`로 표시해 주세요.",
    ]
    if context_path is not None and context_path.is_file():
        ctx_text = context_path.read_text(encoding="utf-8", errors="replace").strip()
        if ctx_text:
            sections.extend(
                [
                    "",
                    f"## 참고 컨텍스트 / 오인식 교정표 ({context_path.name})",
                    ctx_text,
                ]
            )
    sections.extend(["", "## 전사 원문", body])
    return "\n".join(sections).strip() + "\n"


class TranscriptViewerDialog(tk.Toplevel):
    """Built-in transcript viewer with clickable timestamp audio seek and one-click LLM copy."""

    def __init__(
        self,
        master: tk.Misc,
        md_path: Path,
        *,
        audio_path: Path | None = None,
        player: AudioPlayer | None = None,
        context_file: str = "",
    ) -> None:
        super().__init__(master)
        self._md_path = md_path
        self._content = md_path.read_text(encoding="utf-8")
        self._audio_path = audio_path or _find_paired_audio_for_transcript(md_path)
        self._owns_player = player is None
        self._player = player or AudioPlayer()
        self._context_path = (
            Path(context_file).expanduser().resolve()
            if context_file and context_file.strip()
            else None
        )

        self.title(f"전사 결과 - {md_path.name}")
        self.geometry("880x680")
        self.minsize(680, 500)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._copy_feedback_var = tk.StringVar(value="")
        self._play_status_var = tk.StringVar(
            value=(
                "💡 [HH:MM:SS] 타임스탬프를 클릭하면 해당 시점의 녹음을 바로 재생합니다."
                if self._audio_path is not None
                else ""
            )
        )
        self._build_ui()

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)

        # Top file info
        info_row = ttk.Frame(outer)
        info_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(
            info_row,
            text=f"{self._md_path.name}  ({len(self._content):,}자)",
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT)
        ttk.Label(
            info_row,
            textvariable=self._copy_feedback_var,
            foreground="#15803d",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.RIGHT)

        # Action toolbar
        bar = ttk.Frame(outer)
        bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(
            bar, text="🤖 LLM 회의록용 복사", style="Primary.TButton", command=self._copy_for_llm
        ).pack(side=tk.LEFT)
        ttk.Button(
            bar, text="📋 본문만 복사", style="Action.TButton", command=self._copy_body
        ).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(
            bar, text="📋 전체 복사", style="Action.TButton", command=self._copy_all
        ).pack(side=tk.LEFT, padx=(6, 0))
        editor_label = (
            "📝 메모장" if platform.system() == "Windows" else "📝 편집기"
        )
        ttk.Button(
            bar,
            text=editor_label,
            style="Action.TButton",
            command=lambda: _open_in_text_editor(self._md_path),
        ).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(
            bar,
            text="🔗 기본 앱",
            style="Action.TButton",
            command=lambda: _open_path_in_os(self._md_path),
        ).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(
            bar,
            text="📂 폴더 열기",
            style="Action.TButton",
            command=lambda: _open_path_in_os(self._md_path.parent),
        ).pack(side=tk.RIGHT)

        # Audio jump playback bar (shown when paired audio recording exists)
        if self._audio_path is not None:
            play_bar = ttk.Frame(outer)
            play_bar.pack(fill=tk.X, pady=(0, 6))
            ttk.Label(
                play_bar,
                textvariable=self._play_status_var,
                foreground="#2563eb",
                font=("Segoe UI", 9),
            ).pack(side=tk.LEFT)
            self._stop_play_btn = ttk.Button(
                play_bar,
                text="■ 재생 정지",
                style="Action.TButton",
                command=self._stop_audio,
                state=tk.DISABLED,
            )
            self._stop_play_btn.pack(side=tk.RIGHT)
        else:
            self._stop_play_btn = None

        # Readable text view with clickable [HH:MM:SS] timestamp tags
        viewer = scrolledtext.ScrolledText(
            outer,
            wrap=tk.WORD,
            font=("Segoe UI", 10),
            spacing1=2,
            spacing3=4,
            padx=10,
            pady=8,
        )
        viewer.pack(fill=tk.BOTH, expand=True)
        viewer.insert("1.0", self._content)

        if self._audio_path is not None:
            self._bind_timestamp_links(viewer)

        viewer.configure(state=tk.DISABLED)

    def _bind_timestamp_links(self, viewer: scrolledtext.ScrolledText) -> None:
        lines = self._content.splitlines()
        for line_no, line in enumerate(lines, start=1):
            for match in _TS_HMS_RE.finditer(line):
                hms = match.group(1)
                sec = _parse_hms_to_seconds(hms)
                tag_name = f"ts_{line_no}_{match.start()}"
                start_idx = f"{line_no}.{match.start()}"
                end_idx = f"{line_no}.{match.end()}"
                viewer.tag_add(tag_name, start_idx, end_idx)
                viewer.tag_config(
                    tag_name,
                    foreground="#2563eb",
                    underline=True,
                )
                viewer.tag_bind(
                    tag_name,
                    "<Button-1>",
                    lambda _e, s=sec, label=hms: self._play_from(s, label),
                )
                viewer.tag_bind(
                    tag_name, "<Enter>", lambda _e: viewer.configure(cursor="hand2")
                )
                viewer.tag_bind(
                    tag_name, "<Leave>", lambda _e: viewer.configure(cursor="")
                )

    def _play_from(self, start_seconds: float, label: str) -> None:
        if self._audio_path is None or not self._audio_path.is_file():
            return
        self._play_status_var.set(f"▶ {label} 부터 재생 중... ({self._audio_path.name})")
        if self._stop_play_btn is not None:
            self._stop_play_btn.configure(state=tk.NORMAL)

        def _done() -> None:
            try:
                self.after(0, self._on_audio_stopped)
            except tk.TclError:
                pass

        def _err(msg: str) -> None:
            try:
                self.after(0, lambda: self._play_status_var.set(f"재생 오류: {msg}"))
            except tk.TclError:
                pass

        self._player.play_file_from(
            self._audio_path,
            start_seconds,
            on_finished=_done,
            on_error=_err,
        )

    def _stop_audio(self) -> None:
        self._player.stop()
        self._on_audio_stopped()

    def _on_audio_stopped(self) -> None:
        if self._audio_path is not None:
            self._play_status_var.set(
                "💡 [HH:MM:SS] 타임스탬프를 클릭하면 해당 시점의 녹음을 바로 재생합니다."
            )
        if self._stop_play_btn is not None:
            self._stop_play_btn.configure(state=tk.DISABLED)

    def _copy_text(self, text: str, label: str) -> None:
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update_idletasks()
        self._copy_feedback_var.set(f"✓ {label} ({len(text):,}자)")
        self.after(2500, lambda: self._copy_feedback_var.set(""))

    def _copy_all(self) -> None:
        self._copy_text(self._content, "전체 복사 완료")

    def _copy_body(self) -> None:
        self._copy_text(_strip_frontmatter(self._content), "본문 복사 완료")

    def _copy_for_llm(self) -> None:
        ctx_valid = self._context_path if (self._context_path and self._context_path.is_file()) else None
        payload = _build_llm_meeting_prompt(self._content, context_path=ctx_valid)
        tag = (
            f"LLM 회의록용 복사 완료 (교정표 {ctx_valid.name} 포함)"
            if ctx_valid is not None
            else "LLM 회의록용 복사 완료"
        )
        self._copy_text(payload, tag)

    def _on_close(self) -> None:
        self._player.stop()
        self.destroy()


def _open_os_sound_settings() -> None:
    system = platform.system()
    try:
        if system == "Windows":
            os.startfile("ms-settings:sound")  # type: ignore[attr-defined]
        elif system == "Darwin":
            subprocess.Popen(
                ["open", "x-apple.systempreferences:com.apple.Sound-Settings.extension"]
            )
        else:
            subprocess.Popen(["pavucontrol"])
    except Exception as exc:
        messagebox.showinfo("소리 설정", f"시스템 소리 설정을 직접 열어 주세요.\n({exc})")


class DbMeterCanvas(tk.Canvas):
    """Intuitive dBFS VU meter (-60 dB to 0 dB) with clipping zone & peak marker."""

    def __init__(self, master: tk.Misc, height: int = 24, **kwargs: Any) -> None:
        super().__init__(
            master,
            height=height,
            bg="#e2e8f0",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
            **kwargs,
        )
        self._rms_db = MIN_DB
        self._peak_db = MIN_DB
        self._is_clip = False
        self.bind("<Configure>", lambda _e: self._redraw())

    def update_meter(self, snap: AudioMeterSnapshot) -> None:
        self._rms_db = snap.rms_db
        self._peak_db = snap.peak_db
        self._is_clip = snap.is_clipping_now
        self._redraw()

    def reset(self) -> None:
        self._rms_db = MIN_DB
        self._peak_db = MIN_DB
        self._is_clip = False
        self._redraw()

    def _db_to_x(self, db: float, width: int) -> int:
        clamped = max(MIN_DB, min(0.0, db))
        ratio = (clamped - MIN_DB) / (0.0 - MIN_DB)
        return int(ratio * width)

    def _redraw(self) -> None:
        self.delete("all")
        w = max(10, self.winfo_width())
        h = max(10, self.winfo_height())

        # Subtle background zone guides
        for mark_db in (-50.0, -35.0, -20.0, -6.0):
            mx = self._db_to_x(mark_db, w)
            self.create_line(mx, 0, mx, h, fill="#cbd5e1")

        # Main RMS bar
        rms_x = self._db_to_x(self._rms_db, w)
        if rms_x > 1:
            if self._is_clip or self._peak_db >= -1.0:
                color = "#dc2626"  # red (clip)
            elif self._peak_db >= -6.0:
                color = "#d97706"  # amber (loud)
            elif self._rms_db >= -48.0 or self._peak_db >= -42.0:
                color = "#16a34a"  # green (good)
            else:
                color = "#64748b"  # slate (low)
            self.create_rectangle(0, 2, rms_x, h - 2, fill=color, width=0)

        # Peak hold tick
        peak_x = self._db_to_x(self._peak_db, w)
        if peak_x > 2:
            p_color = "#dc2626" if self._peak_db >= -1.0 else "#0f172a"
            self.create_rectangle(max(0, peak_x - 2), 1, min(w, peak_x + 1), h - 1, fill=p_color, width=0)

        # Scale labels
        for label_db, text in ((-50.0, "-50"), (-35.0, "-35"), (-20.0, "-20"), (-6.0, "-6dB")):
            lx = self._db_to_x(label_db, w)
            self.create_text(lx + 3, h // 2, text=text, anchor=tk.W, fill="#334155", font=("Segoe UI", 7))


class MicCheckDialog(tk.Toplevel):
    """5-second mic level/clipping/noise-gate check + Windows/macOS/Linux setup guide."""

    def __init__(
        self,
        master: tk.Misc,
        *,
        device_index: int | None,
        device_label: str,
        player: AudioPlayer,
    ) -> None:
        super().__init__(master)
        self.title("마이크 점검 & OS 설정 가이드")
        self.geometry("620x530")
        self.minsize(560, 480)
        self.transient(master)
        self.grab_set()

        self._device_index = device_index
        self._device_label = device_label
        self._player = player
        self._recorder: AudioRecorder | None = None
        self._test_samples: np.ndarray | None = None
        self._test_sr: int = 44100
        self._testing = False
        self._test_end_mono = 0.0

        self.status_var = tk.StringVar(
            value=f"현재 마이크: {device_label} — 회의실 평소 목소리로 5초 테스트해 보세요."
        )
        self.db_var = tk.StringVar(value="-60.0 dB (피크 -60.0 dB) | 대기 중")
        self.headline_var = tk.StringVar(value="아직 테스트하지 않았습니다.")
        self.metrics_var = tk.StringVar(value="")

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)

        # Section 1: 5-second live test + playback
        test_box = ttk.LabelFrame(outer, text="1) 5초 마이크 실측 테스트 & 다시 듣기", padding=10)
        test_box.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(test_box, textvariable=self.status_var, wraplength=570).pack(
            anchor=tk.W, pady=(0, 6)
        )

        self.meter = DbMeterCanvas(test_box, height=24)
        self.meter.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(test_box, textvariable=self.db_var, font=("Consolas", 9)).pack(
            anchor=tk.W, pady=(0, 8)
        )

        btn_row = ttk.Frame(test_box)
        btn_row.pack(fill=tk.X, pady=(0, 8))
        self.test_btn = ttk.Button(
            btn_row,
            text="● 5초 테스트 녹음 시작",
            style="Primary.TButton",
            command=self._start_5s_test,
        )
        self.test_btn.pack(side=tk.LEFT)
        self.play_btn = ttk.Button(
            btn_row,
            text="▶ 방금 녹음 들어보기",
            style="Action.TButton",
            command=self._toggle_playback,
            state=tk.DISABLED,
        )
        self.play_btn.pack(side=tk.LEFT, padx=(8, 0))

        self.headline_lbl = ttk.Label(
            test_box, textvariable=self.headline_var, font=("Segoe UI", 9, "bold"), wraplength=570
        )
        self.headline_lbl.pack(anchor=tk.W)
        ttk.Label(
            test_box, textvariable=self.metrics_var, foreground="#475569", wraplength=570
        ).pack(anchor=tk.W, pady=(2, 4))

        self.advice_text = tk.Text(
            test_box, height=4, wrap=tk.WORD, font=("Segoe UI", 9), bg="#f8fafc", relief=tk.FLAT
        )
        self.advice_text.pack(fill=tk.X)
        self.advice_text.configure(state=tk.DISABLED)

        # Section 2: OS-specific mic setup guide (Windows / macOS / Linux)
        guide_box = ttk.LabelFrame(outer, text="2) OS별 회의실 마이크 권장 설정 가이드", padding=8)
        guide_box.pack(fill=tk.BOTH, expand=True)

        nb = ttk.Notebook(guide_box)
        nb.pack(fill=tk.BOTH, expand=True)

        win_tab = ttk.Frame(nb, padding=8)
        mac_tab = ttk.Frame(nb, padding=8)
        linux_tab = ttk.Frame(nb, padding=8)
        nb.add(win_tab, text="Windows 11")
        nb.add(mac_tab, text="macOS")
        nb.add(linux_tab, text="Linux")

        self._fill_guide_tab(
            win_tab,
            "• 권장 입력 볼륨: 80~85% (100%는 찢어짐/팬 소음 주의, 70% 미만은 원거리 약함)\n"
            "• Windows 설정 → 시스템 → 소리 → 입력(마이크) → '오디오 향상' 끄기(OFF)\n"
            "• 제조사 앱 확인 (매우 중요!): HP Audio Control / Lenovo Vantage / Dell Optimizer\n"
            "   → AI 잡음 감소(지능형) OFF, 마이크 모드를 '개인(1인)'에서 '회의(다중 화자)'로 변경\n"
            "   (개인 모드가 켜져 있으면 회의실 멀리 있는 목소리를 잡음으로 오인해 잘라냅니다)\n"
            "• 마이크 선택: 'Microsoft 사운드 매퍼' 대신 실제 장치(WASAPI 기본 마이크) 사용",
            open_btn_label="Windows 소리 설정 바로 열기",
            show_btn=(platform.system() == "Windows"),
        )
        self._fill_guide_tab(
            mac_tab,
            "• 권장 입력 음량: 시스템 설정 → 사운드 → 입력에서 75~85% 수준\n"
            "• 녹음 중 상단 메뉴 막대의 주황색 마이크 아이콘 클릭\n"
            "   → 마이크 모드가 '음성 분리(Voice Isolation)'라면 '표준(Standard)'으로 변경\n"
            "   (음성 분리는 1인 화상통화용이라 회의실 원거리 참석자 목소리를 깎아냅니다)\n"
            "• '주변 소음 줄이기' 옵션이 있다면 넓은 회의실에서는 해제 권장",
            open_btn_label="macOS 사운드 설정 열기",
            show_btn=(platform.system() == "Darwin"),
        )
        self._fill_guide_tab(
            linux_tab,
            "• PipeWire / PulseAudio 볼륨 제어(pavucontrol 또는 시스템 설정) → 입력 80~85%\n"
            "• 회의실 다중 화자 녹음 시 소프트웨어 노이즈 캔슬링(rnnoise / module-echo-cancel) 비활성화\n"
            "• 기본 입력 장치 확인: pactl get-default-source / wpctl status\n"
            "• 녹음 테스트 후 파형이 0 dB에 닿아 찢어지면 입력 게인을 10%씩 낮춰 조정",
            open_btn_label="pavucontrol 열기",
            show_btn=(platform.system() == "Linux"),
        )

        # Auto-select tab matching current OS
        sys_name = platform.system()
        if sys_name == "Darwin":
            nb.select(mac_tab)
        elif sys_name == "Linux":
            nb.select(linux_tab)
        else:
            nb.select(win_tab)

    def _fill_guide_tab(
        self,
        parent: ttk.Frame,
        body: str,
        *,
        open_btn_label: str,
        show_btn: bool,
    ) -> None:
        ttk.Label(parent, text=body, justify=tk.LEFT, wraplength=560).pack(
            anchor=tk.W, pady=(0, 8)
        )
        if show_btn:
            ttk.Button(parent, text=open_btn_label, command=_open_os_sound_settings).pack(
                anchor=tk.W
            )

    def _start_5s_test(self) -> None:
        if self._testing:
            return
        self._player.stop()
        try:
            self._recorder = AudioRecorder(device_index=self._device_index)
            self._recorder.start()
        except Exception as exc:
            messagebox.showerror("마이크 오류", f"마이크를 열 수 없습니다:\n{exc}", parent=self)
            return

        self._testing = True
        self._test_end_mono = time.monotonic() + 5.0
        self.test_btn.configure(state=tk.DISABLED, text="● 녹음 중... (5초)")
        self.play_btn.configure(state=tk.DISABLED)
        self.headline_var.set("평소 회의 목소리로 5초간 말씀해 보세요...")
        self.metrics_var.set("")
        self._poll_test()

    def _poll_test(self) -> None:
        if not self._testing or self._recorder is None:
            return
        remaining = max(0.0, self._test_end_mono - time.monotonic())
        snap = self._recorder.meter_snapshot()
        self.meter.update_meter(snap)
        clip_txt = f" | ⚠ 클리핑 {snap.clip_count}회" if snap.clip_count > 0 else ""
        self.db_var.set(
            f"현재 {snap.rms_db:5.1f} dB (피크 {snap.peak_db:5.1f} dB) | {snap.status_label()}{clip_txt}"
        )
        self.test_btn.configure(text=f"● 녹음 중... ({remaining:.1f}초)")

        if remaining <= 0.0:
            self._finish_5s_test()
        else:
            self.after(80, self._poll_test)

    def _finish_5s_test(self) -> None:
        self._testing = False
        self.test_btn.configure(state=tk.NORMAL, text="● 5초 테스트 녹음 시작")
        if self._recorder is None:
            return
        try:
            samples, sr = self._recorder.stop_and_get_samples()
        except Exception as exc:
            self.headline_var.set(f"테스트 실패: {exc}")
            return
        finally:
            self._recorder = None
            self.meter.reset()

        self._test_samples = samples
        self._test_sr = sr
        result: MicCheckResult = analyze_mic_samples(samples, sr)

        color_map = {"good": "#15803d", "warning": "#b45309", "error": "#b91c1c"}
        icon_map = {"good": "✓", "warning": "⚠", "error": "✕"}
        self.headline_lbl.configure(foreground=color_map[result.status])
        self.headline_var.set(f"{icon_map[result.status]} {result.headline}")
        self.metrics_var.set(
            f"평균 {result.rms_db:.1f} dB | 발화(p90) {result.speech_p90_db:.1f} dB | "
            f"피크 {result.peak_db:.1f} dB | 무음바닥(p10) {result.noise_p10_db:.1f} dB | "
            f"클리핑 {result.clipped_samples}샘플"
        )
        self.advice_text.configure(state=tk.NORMAL)
        self.advice_text.delete("1.0", tk.END)
        for line in result.advice:
            self.advice_text.insert(tk.END, f"• {line}\n")
        self.advice_text.configure(state=tk.DISABLED)
        self.play_btn.configure(state=tk.NORMAL, text="▶ 방금 녹음 들어보기")

    def _toggle_playback(self) -> None:
        if self._player.is_playing:
            self._player.stop()
            self.play_btn.configure(text="▶ 방금 녹음 들어보기")
            return
        if self._test_samples is None:
            return
        self.play_btn.configure(text="■ 재생 정지")

        def _done() -> None:
            try:
                self.after(0, lambda: self.play_btn.configure(text="▶ 방금 녹음 들어보기"))
            except tk.TclError:
                pass

        self._player.play_samples(self._test_samples, self._test_sr, on_finished=_done)

    def _on_close(self) -> None:
        self._testing = False
        if self._recorder is not None:
            self._recorder.abort()
            self._recorder = None
        self._player.stop()
        self.destroy()


class SettingsDialog(tk.Toplevel):
    """Settings modal with General options and one-click Status / Up-to-date / Runtime & Model setup."""

    def __init__(self, master: tk.Misc, app: "SorimdApp") -> None:
        super().__init__(master)
        self.title("sorimd 설정 & 상태")
        self.geometry("620x480")
        self.resizable(False, False)
        self.transient(master)
        self.grab_set()

        self._app = app
        self._busy = False
        self._can_update = False

        self.engine_var = tk.StringVar(value=app.engine_var.get())
        self.model_var = tk.StringVar(value=app.model_var.get())
        self.lang_var = tk.StringVar(value=app.lang_var.get())
        self.offline_var = tk.BooleanVar(value=app.offline_var.get())
        self.out_dir_var = tk.StringVar(value=app.out_dir_var.get())
        self.prompt_var = tk.StringVar(value=app.prompt_var.get())
        self.glossary_var = tk.StringVar(value=app.glossary_var.get())
        self.context_var = tk.StringVar(value=app.context_var.get())

        # Status / Up-to-date / Model management vars
        self._app_ver_var = tk.StringVar(value="")
        self._update_status_var = tk.StringVar(
            value="오프라인 기본 (아래 버튼으로 최신 여부를 확인할 수 있습니다)"
        )
        self._runtime_status_var = tk.StringVar(value="")
        self._ram_pref_var = tk.StringVar(value="")
        self._op_status_var = tk.StringVar(value="")
        self._model_status_vars: dict[str, tk.StringVar] = {
            COHERE_HIGH_QUALITY_ALIAS: tk.StringVar(value=""),
            COHERE_LOW_MEM_ALIAS: tk.StringVar(value=""),
            COHERE_NANO_ALIAS: tk.StringVar(value=""),
        }
        self._model_dl_btns: dict[str, ttk.Button] = {}

        self._build_ui()
        self._refresh_status_tab()

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)

        notebook = ttk.Notebook(outer)
        notebook.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        # --- Tab 1: General Settings ---
        tab_general = ttk.Frame(notebook, padding=12)
        notebook.add(tab_general, text="⚙ 기본 설정")

        grid = ttk.Frame(tab_general)
        grid.pack(fill=tk.X)

        ttk.Label(grid, text="엔진:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Combobox(
            grid,
            textvariable=self.engine_var,
            values=("auto", "crispasr", "whisper-cpp", "faster-whisper"),
            width=18,
            state="readonly",
        ).grid(row=0, column=1, sticky=tk.W, padx=(8, 16), pady=5)

        ttk.Label(grid, text="언어:").grid(row=0, column=2, sticky=tk.W, pady=5)
        ttk.Combobox(
            grid,
            textvariable=self.lang_var,
            values=("ko", "en", "auto"),
            width=10,
            state="readonly",
        ).grid(row=0, column=3, sticky=tk.W, padx=(8, 0), pady=5)

        ttk.Label(grid, text="모델:").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Combobox(
            grid,
            textvariable=self.model_var,
            values=(
                "cohere-2",
                "cohere-2-q8_0",
                "cohere-2-q5_k",
                "cohere-2-nano",
                "large-v3-turbo",
                "large-v3-turbo-q5_0",
                "large-v3",
                "medium",
                "small",
                "tiny",
            ),
            width=22,
            state="readonly",
        ).grid(row=1, column=1, columnspan=2, sticky=tk.W, padx=(8, 0), pady=5)

        ttk.Checkbutton(
            grid, text="오프라인 전용 (외부 통신 0)", variable=self.offline_var
        ).grid(row=2, column=0, columnspan=4, sticky=tk.W, pady=(6, 10))

        # Paths
        ttk.Label(tab_general, text="녹음 & 결과 저장 폴더:").pack(anchor=tk.W)
        r_out = ttk.Frame(tab_general)
        r_out.pack(fill=tk.X, pady=(2, 8))
        ttk.Entry(r_out, textvariable=self.out_dir_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(r_out, text="찾아보기", command=self._pick_out_dir).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(tab_general, text="STT 용어집 파일 (.txt, 선택):").pack(anchor=tk.W)
        r_gl = ttk.Frame(tab_general)
        r_gl.pack(fill=tk.X, pady=(2, 8))
        ttk.Entry(r_gl, textvariable=self.glossary_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(r_gl, text="선택", command=self._pick_glossary).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(r_gl, text="지우기", command=lambda: self.glossary_var.set("")).pack(
            side=tk.LEFT, padx=(4, 0)
        )

        ttk.Label(
            tab_general, text="LLM 오인식 교정표 / 컨텍스트 파일 (.md, 뷰어 원클릭 복사에 자동 포함):"
        ).pack(anchor=tk.W)
        r_ctx = ttk.Frame(tab_general)
        r_ctx.pack(fill=tk.X, pady=(2, 8))
        ttk.Entry(r_ctx, textvariable=self.context_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(r_ctx, text="선택", command=self._pick_context).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(r_ctx, text="지우기", command=lambda: self.context_var.set("")).pack(
            side=tk.LEFT, padx=(4, 0)
        )

        ttk.Label(tab_general, text="주제 힌트 (Whisper 엔진 전용, 선택):").pack(anchor=tk.W)
        ttk.Entry(tab_general, textvariable=self.prompt_var).pack(fill=tk.X, pady=(2, 4))

        # --- Tab 2: Status, Up-to-date, One-Click Setup ---
        tab_status = ttk.Frame(notebook, padding=12)
        notebook.add(tab_status, text="🔄 상태 · 업데이트 · 모델")

        # App version & up-to-date check
        ver_box = ttk.LabelFrame(tab_status, text="앱 버전 & 최신 여부 (Up-to-date)", padding=8)
        ver_box.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(ver_box, textvariable=self._app_ver_var, font=("Segoe UI", 9, "bold")).pack(
            anchor=tk.W
        )
        ttk.Label(
            ver_box,
            textvariable=self._update_status_var,
            foreground="#334155",
            wraplength=540,
        ).pack(anchor=tk.W, pady=(2, 6))
        ver_btns = ttk.Frame(ver_box)
        ver_btns.pack(fill=tk.X)
        self._check_upd_btn = ttk.Button(
            ver_btns, text="🔄 최신 여부 확인", command=self._check_updates
        )
        self._check_upd_btn.pack(side=tk.LEFT)
        self._apply_upd_btn = ttk.Button(
            ver_btns,
            text="⬇ 업데이트 적용",
            command=self._apply_updates,
            state=tk.DISABLED,
        )
        self._apply_upd_btn.pack(side=tk.LEFT, padx=(8, 0))

        # Runtime status & one-click install
        rt_box = ttk.LabelFrame(tab_status, text="Cohere Transcribe 2.0 런타임 (CrispASR)", padding=8)
        rt_box.pack(fill=tk.X, pady=(0, 8))
        rt_row = ttk.Frame(rt_box)
        rt_row.pack(fill=tk.X)
        ttk.Label(rt_row, textvariable=self._runtime_status_var, wraplength=410).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        self._install_rt_btn = ttk.Button(
            rt_row, text="⬇ 런타임 설치", command=self._install_runtime
        )
        self._install_rt_btn.pack(side=tk.RIGHT)

        # Model cache status & one-click pull
        mod_box = ttk.LabelFrame(tab_status, text="로컬 모델 캐시 (완전 오프라인용)", padding=8)
        mod_box.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(
            mod_box, textvariable=self._ram_pref_var, foreground="#0369a1", font=("Segoe UI", 8)
        ).pack(anchor=tk.W, pady=(0, 4))

        model_rows = (
            (COHERE_HIGH_QUALITY_ALIAS, "cohere-2-q8_0  (2.3GB · 고품질 기본)"),
            (COHERE_LOW_MEM_ALIAS, "cohere-2-q5_k  (1.5GB · 16GB 저메모리)"),
            (COHERE_NANO_ALIAS, "cohere-2-nano  (504MB · 초고속 35×)"),
        )
        for alias, title in model_rows:
            r = ttk.Frame(mod_box)
            r.pack(fill=tk.X, pady=2)
            ttk.Label(r, text=title, width=34).pack(side=tk.LEFT)
            ttk.Label(r, textvariable=self._model_status_vars[alias], width=12).pack(side=tk.LEFT)
            btn = ttk.Button(
                r,
                text="⬇ 다운로드",
                width=11,
                command=lambda a=alias: self._pull_model(a),
            )
            btn.pack(side=tk.RIGHT)
            self._model_dl_btns[alias] = btn

        ttk.Label(
            tab_status,
            textvariable=self._op_status_var,
            foreground="#0f766e",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W, pady=(4, 0))

        # Dialog footer buttons
        btns = ttk.Frame(outer)
        btns.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Button(btns, text="닫기 / 취소", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(btns, text="설정 저장", command=self._save).pack(side=tk.RIGHT, padx=(0, 8))

    def _set_status_busy(self, busy: bool, msg: str = "") -> None:
        self._busy = busy
        self._op_status_var.set(msg)
        state = tk.DISABLED if busy else tk.NORMAL
        self._check_upd_btn.configure(state=state)
        self._apply_upd_btn.configure(
            state=(tk.NORMAL if (not busy and self._can_update) else tk.DISABLED)
        )
        self._install_rt_btn.configure(state=state)
        for btn in self._model_dl_btns.values():
            btn.configure(state=state)

    def _refresh_status_tab(self) -> None:
        snap = collect_gui_status_snapshot()
        inst = snap["install"]
        if inst.mode == "git-repo":
            dirty_tag = " · 수정 중" if inst.dirty else ""
            self._app_ver_var.set(
                f"sorimd v{inst.version}  [로컬 Git 저장소 · {inst.branch or '?'} @ {inst.commit_short or '?'}{dirty_tag}]"
            )
        else:
            self._app_ver_var.set(f"sorimd v{inst.version}  [설치형 패키지 · Python {snap['python']}]")

        if snap["crispasr_ready"]:
            gpu_tag = "Vulkan GPU" if snap["crispasr_vulkan"] else "CPU"
            self._runtime_status_var.set(
                f"✓ 준비됨 [{gpu_tag}] ({snap['crispasr_release']})"
            )
            self._install_rt_btn.configure(text="🔄 재설치")
        else:
            vk_note = (
                f"Vulkan 감지: {snap['vulkan_devices'][0]}"
                if snap["vulkan_devices"]
                else "CPU 빌드 자동 선택"
            )
            self._runtime_status_var.set(f"✗ 미설치 ({vk_note})")
            self._install_rt_btn.configure(text="⬇ 런타임 설치")

        self._ram_pref_var.set(
            f"현재 RAM: 가용 {snap['available_ram_gb']:.1f}GB / 전체 {snap['total_ram_gb']:.1f}GB "
            f"→ 'cohere-2' 기본 실행 시 {snap['preferred_model']} 자동 선택"
        )
        for alias, var in self._model_status_vars.items():
            cached = snap["models_cached"].get(alias, False)
            var.set("✓ 캐시됨" if cached else "미설치")
            if alias in self._model_dl_btns:
                self._model_dl_btns[alias].configure(text="✓ 완료" if cached else "⬇ 다운로드")

        self._app._update_runtime_banner()

    def _check_updates(self) -> None:
        if self._busy:
            return
        self._set_status_busy(True, "GitHub 최신 버전 확인 중...")

        def _worker() -> None:
            res = check_for_updates()

            def _done() -> None:
                if not self.winfo_exists():
                    return
                self._can_update = bool(res.can_auto_update)
                self._update_status_var.set(res.summary)
                self._set_status_busy(False, "")

            try:
                self.after(0, _done)
            except tk.TclError:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_updates(self) -> None:
        if self._busy or not self._can_update:
            return
        self._set_status_busy(True, "업데이트 진행 중 (git pull / uv sync 또는 재설치)...")

        def _worker() -> None:
            ok, msg = apply_update()

            def _done() -> None:
                if not self.winfo_exists():
                    return
                self._can_update = False
                self._update_status_var.set(msg)
                self._set_status_busy(False, "✓ 업데이트 완료" if ok else "")
                self._refresh_status_tab()
                if ok:
                    messagebox.showinfo("업데이트 완료", msg, parent=self)
                else:
                    messagebox.showerror("업데이트 오류", msg, parent=self)

            try:
                self.after(0, _done)
            except tk.TclError:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _install_runtime(self) -> None:
        if self._busy:
            return
        self._set_status_busy(True, "CrispASR 런타임 다운로드 및 SHA-256 검증 중...")

        def _worker() -> None:
            try:
                lib_path, variant = install_crispasr_runtime()
                ok, msg = True, f"CrispASR ({variant}) 설치 완료: {lib_path.name}"
            except Exception as exc:
                ok, msg = False, f"런타임 설치 실패: {exc}"

            def _done() -> None:
                if not self.winfo_exists():
                    return
                self._set_status_busy(False, f"✓ {msg}" if ok else "")
                self._refresh_status_tab()
                if not ok:
                    messagebox.showerror("설치 오류", msg, parent=self)

            try:
                self.after(0, _done)
            except tk.TclError:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _pull_model(self, alias: str) -> None:
        if self._busy:
            return
        self._set_status_busy(True, f"모델 '{alias}' 다운로드 중 (네트워크에 따라 1~4분 소요)...")

        def _worker() -> None:
            try:
                resolved, mpath = pull_crispasr_model(alias)
                ok, msg = True, f"모델 '{resolved}' 캐시 완료 ({mpath.name})"
            except Exception as exc:
                ok, msg = False, f"모델 다운로드 실패: {exc}"

            def _done() -> None:
                if not self.winfo_exists():
                    return
                self._set_status_busy(False, f"✓ {msg}" if ok else "")
                self._refresh_status_tab()
                if not ok:
                    messagebox.showerror("다운로드 오류", msg, parent=self)

            try:
                self.after(0, _done)
            except tk.TclError:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _pick_out_dir(self) -> None:
        chosen = filedialog.askdirectory(
            initialdir=self.out_dir_var.get() or str(Path.home()), parent=self
        )
        if chosen:
            self.out_dir_var.set(str(Path(chosen).resolve()))

    def _pick_glossary(self) -> None:
        chosen = filedialog.askopenfilename(
            title="용어집 파일 선택",
            filetypes=[("Text files", "*.txt *.md"), ("All files", "*.*")],
            parent=self,
        )
        if chosen:
            self.glossary_var.set(str(Path(chosen).resolve()))

    def _pick_context(self) -> None:
        chosen = filedialog.askopenfilename(
            title="LLM 오인식 교정표 / 컨텍스트 파일 선택",
            filetypes=[("Markdown / Text", "*.md *.txt"), ("All files", "*.*")],
            parent=self,
        )
        if chosen:
            self.context_var.set(str(Path(chosen).resolve()))

    def _save(self) -> None:
        self._app.apply_settings(
            engine=self.engine_var.get(),
            model=self.model_var.get(),
            language=self.lang_var.get(),
            offline=self.offline_var.get(),
            output_dir=self.out_dir_var.get(),
            glossary_file=self.glossary_var.get(),
            context_file=self.context_var.get(),
            prompt=self.prompt_var.get(),
        )
        self.destroy()


class SorimdApp:
    """User-friendly GUI: accident-proof recording + dBFS meter + mic check + file list + STT."""

    def __init__(
        self,
        root: tk.Tk,
        *,
        initial_engine: str = "auto",
        initial_model: str = DEFAULT_MODEL,
        initial_language: str = "ko",
        initial_output_dir: Path | None = None,
        initial_offline: bool = True,
    ) -> None:
        self.root = root
        self.root.title(f"sorimd v{__version__} - 로컬 음성 녹음 & STT")
        self.root.geometry("980x800")
        self.root.minsize(880, 700)

        prefs = load_gui_prefs()
        resolved_out = (
            initial_output_dir.expanduser().resolve()
            if initial_output_dir is not None
            else prefs.resolved_output_dir()
        )
        resolved_engine = (
            initial_engine
            if initial_engine != "auto"
            else (prefs.engine or "auto")
        )
        resolved_model = (
            initial_model
            if initial_model != DEFAULT_MODEL
            else (prefs.model or DEFAULT_MODEL)
        )
        resolved_lang = (
            initial_language
            if initial_language != "ko"
            else (prefs.language or "ko")
        )

        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._monitor = ResourceMonitor()
        self._player = AudioPlayer()
        self._recorder: AudioRecorder | None = None
        self._sleep_guard = ThreadSleepGuard()
        self._devices: list[InputDeviceInfo] = []
        self._loopback_devices: list[LoopbackDeviceInfo] = []
        self._loopback_supported = is_loopback_supported()
        self._recordings: list[dict[str, Any]] = []
        self._queued_files: list[Path] = []
        self._last_md_path: Path | None = None
        self._is_transcribing = False
        self._is_saving = False
        self._log_expanded = False
        self._threads = default_cpu_threads()
        vk_devs = detect_vulkan_devices()
        self._vulkan_gpu_name = vk_devs[0].name if vk_devs else None
        self._saved_device_name = prefs.device_name
        self._saved_loopback_name = prefs.loopback_device_name

        # Settings variables (persisted via gui-prefs.json)
        self.engine_var = tk.StringVar(value=resolved_engine)
        self.model_var = tk.StringVar(value=resolved_model)
        self.lang_var = tk.StringVar(value=resolved_lang)
        self.offline_var = tk.BooleanVar(value=initial_offline and prefs.offline)
        self.auto_stt_var = tk.BooleanVar(value=prefs.auto_stt)
        self.out_dir_var = tk.StringVar(value=str(resolved_out))
        self.prompt_var = tk.StringVar(value=prefs.prompt)
        self.glossary_var = tk.StringVar(value=prefs.glossary_file)
        self.context_var = tk.StringVar(value=prefs.context_file)
        self.device_var = tk.StringVar(value="")
        self.capture_loopback_var = tk.BooleanVar(
            value=bool(prefs.capture_loopback and self._loopback_supported)
        )
        self.loopback_device_var = tk.StringVar(value="")
        self._last_health_status = "ok"

        # Live UI state variables
        self.runtime_banner_var = tk.StringVar(value="")
        self.rec_timer_var = tk.StringVar(value="00:00:00")
        self.rec_state_var = tk.StringVar(value="대기 중")
        self.db_readout_var = tk.StringVar(value="-60.0 dB | 대기 중")
        self.clip_warn_var = tk.StringVar(value="")
        self.health_warn_var = tk.StringVar(value="")
        self.selected_files_var = tk.StringVar(value="변환할 외부 파일을 선택하거나 왼쪽에서 바로 녹음하세요.")
        self.status_var = tk.StringVar(value="준비됨")
        self.init_est_var = tk.StringVar(value="-")
        self.elapsed_var = tk.StringVar(value="-")
        self.remaining_var = tk.StringVar(value="-")
        self.eta_var = tk.StringVar(value="-")
        self.resource_var = tk.StringVar(value="CPU -% | 앱 RAM - GB | 시스템 RAM -")
        self.folder_label_var = tk.StringVar(value=f"저장 폴더: {resolved_out}")
        self.progress_var = tk.DoubleVar(value=0.0)

        self._build_ui()
        self._refresh_devices()
        self._update_runtime_banner()
        self._refresh_recording_list()

        self.device_var.trace_add("write", lambda *_: self._persist_prefs())
        self.auto_stt_var.trace_add("write", lambda *_: self._persist_prefs())
        self.capture_loopback_var.trace_add("write", lambda *_: self._on_loopback_toggle())
        self.loopback_device_var.trace_add("write", lambda *_: self._persist_prefs())
        self._sync_loopback_combo_state()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(150, self._poll_events)
        self.root.after(100, self._poll_audio_meter)
        self.root.after(800, self._poll_resources)
        self.root.after(450, self._check_unfinished_recordings)

    def _effective_engine(self) -> str:
        return resolve_engine_name(self.engine_var.get(), self.model_var.get())

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("vista")
        except tk.TclError:
            pass
        style.configure("Record.TButton", font=("Segoe UI", 13, "bold"), padding=(18, 12))
        style.configure("Primary.TButton", font=("Segoe UI", 11, "bold"), padding=(16, 10))
        style.configure("Action.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 8))
        style.configure("Header.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 7))

        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill=tk.BOTH, expand=True)

        # 1) Clean Top Header
        header = ttk.Frame(outer)
        header.pack(fill=tk.X, pady=(0, 10))

        title_col = ttk.Frame(header)
        title_col.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(title_col, text="sorimd", font=("Segoe UI", 15, "bold")).pack(anchor=tk.W)
        ttk.Label(
            title_col,
            textvariable=self.runtime_banner_var,
            foreground="#334155",
            font=("Segoe UI", 9),
        ).pack(anchor=tk.W)

        header_btns = ttk.Frame(header)
        header_btns.pack(side=tk.RIGHT)
        ttk.Button(
            header_btns,
            text="🎤 마이크 점검",
            style="Header.TButton",
            command=self._open_mic_check,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(
            header_btns,
            text="⚙ 설정",
            style="Header.TButton",
            command=self._open_settings,
        ).pack(side=tk.LEFT)

        # 2) Two Primary Action Cards
        cards = ttk.Frame(outer)
        cards.pack(fill=tk.X, pady=(0, 10))

        # Left Card: Accident-proof Recording + live dBFS & clipping meter
        rec_card = ttk.LabelFrame(cards, text="회의 녹음", padding=10)
        rec_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        mic_row = ttk.Frame(rec_card)
        mic_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(mic_row, text="마이크:").pack(side=tk.LEFT)
        self.device_combo = ttk.Combobox(
            mic_row, textvariable=self.device_var, state="readonly"
        )
        self.device_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        lb_check_row = ttk.Frame(rec_card)
        lb_check_row.pack(fill=tk.X, pady=(0, 2))
        self.loopback_check = ttk.Checkbutton(
            lb_check_row,
            text=(
                "화상회의 소리(PC 출력) 함께 녹음 (이어폰·헤드셋 호환)"
                if self._loopback_supported
                else "화상회의 소리(PC 출력) 함께 녹음 (Windows 전용)"
            ),
            variable=self.capture_loopback_var,
            state=tk.NORMAL if self._loopback_supported else tk.DISABLED,
        )
        self.loopback_check.pack(side=tk.LEFT)

        lb_row = ttk.Frame(rec_card)
        lb_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(lb_row, text="PC 출력:").pack(side=tk.LEFT)
        self.loopback_combo = ttk.Combobox(
            lb_row, textvariable=self.loopback_device_var, state="readonly"
        )
        self.loopback_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        timer_row = ttk.Frame(rec_card)
        timer_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(
            timer_row, textvariable=self.rec_timer_var, font=("Consolas", 14, "bold")
        ).pack(side=tk.LEFT)
        self.rec_state_lbl = ttk.Label(
            timer_row, textvariable=self.rec_state_var, foreground="#475569"
        )
        self.rec_state_lbl.pack(side=tk.LEFT, padx=(10, 0))
        ttk.Label(
            timer_row, textvariable=self.clip_warn_var, foreground="#dc2626", font=("Segoe UI", 9, "bold")
        ).pack(side=tk.RIGHT)

        self.vu_meter = DbMeterCanvas(rec_card, height=22)
        self.vu_meter.pack(fill=tk.X, pady=(0, 2))
        ttk.Label(
            rec_card, textvariable=self.db_readout_var, font=("Consolas", 8), foreground="#475569"
        ).pack(anchor=tk.W, pady=(0, 2))
        self.health_warn_lbl = ttk.Label(
            rec_card,
            textvariable=self.health_warn_var,
            font=("Segoe UI", 9, "bold"),
            foreground="#b45309",
        )
        self.health_warn_lbl.pack(anchor=tk.W, pady=(0, 6))

        rec_btns = ttk.Frame(rec_card)
        rec_btns.pack(fill=tk.X, pady=(2, 8))
        self.rec_start_btn = ttk.Button(
            rec_btns,
            text="● 녹음 시작",
            style="Record.TButton",
            command=self._start_recording,
        )
        self.rec_start_btn.pack(side=tk.LEFT)
        self.rec_pause_btn = ttk.Button(
            rec_btns,
            text="⏸ 일시정지",
            style="Record.TButton",
            command=self._toggle_pause,
            state=tk.DISABLED,
        )
        self.rec_pause_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.rec_stop_btn = ttk.Button(
            rec_btns,
            text="■ 녹음 종료",
            style="Record.TButton",
            command=self._stop_recording,
            state=tk.DISABLED,
            takefocus=0,  # prevent accidental Space/Enter stop
        )
        self.rec_stop_btn.pack(side=tk.LEFT, padx=(8, 0))

        ttk.Checkbutton(
            rec_card, text="녹음 종료 시 바로 텍스트(STT)로 변환", variable=self.auto_stt_var
        ).pack(anchor=tk.W)

        # Right Card: Open External Audio Files
        file_card = ttk.LabelFrame(cards, text="녹음 파일 불러오기", padding=10)
        file_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))

        ttk.Label(
            file_card, textvariable=self.selected_files_var, wraplength=350, justify=tk.LEFT
        ).pack(anchor=tk.W, pady=(0, 12))

        file_btns = ttk.Frame(file_card)
        file_btns.pack(fill=tk.X, pady=(0, 8))
        self.pick_btn = ttk.Button(
            file_btns,
            text="📁 파일 선택 (.m4a/.mp3/.wav)",
            style="Primary.TButton",
            command=self._choose_audio_files,
        )
        self.pick_btn.pack(side=tk.LEFT)
        self.run_btn = ttk.Button(
            file_btns,
            text="⚡ 변환 시작",
            style="Primary.TButton",
            command=self._start_queued_files,
            state=tk.DISABLED,
        )
        self.run_btn.pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(
            file_card,
            text="팁: 아래 녹음 목록에서 파일을 고른 뒤 들어보기·이름 변경·변환을 바로 할 수 있습니다.",
            foreground="#64748b",
            wraplength=340,
            font=("Segoe UI", 8),
        ).pack(anchor=tk.W, side=tk.BOTTOM)

        # 3) Progress, ETA & Resource Card
        prog_card = ttk.LabelFrame(outer, text="진행 상태 · 완료 예상 시간 · 리소스", padding=8)
        prog_card.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(prog_card, textvariable=self.status_var).pack(anchor=tk.W, pady=(0, 4))
        ttk.Progressbar(
            prog_card, variable=self.progress_var, maximum=100.0, mode="determinate"
        ).pack(fill=tk.X, pady=(0, 6))

        eta_row = ttk.Frame(prog_card)
        eta_row.pack(fill=tk.X, pady=(0, 4))
        for col_idx, (label, var) in enumerate(
            (
                ("초기 예상:", self.init_est_var),
                ("경과:", self.elapsed_var),
                ("남은 시간:", self.remaining_var),
                ("완료 예상 시각:", self.eta_var),
            )
        ):
            ttk.Label(eta_row, text=label, font=("Segoe UI", 9, "bold")).grid(
                row=0, column=col_idx * 2, sticky=tk.W, padx=(0, 4)
            )
            ttk.Label(eta_row, textvariable=var).grid(
                row=0, column=col_idx * 2 + 1, sticky=tk.W, padx=(0, 14)
            )

        ttk.Label(prog_card, textvariable=self.resource_var, foreground="#475569").pack(
            anchor=tk.W
        )

        # 4) Recording File List + Playback + Rename + STT Actions
        list_card = ttk.LabelFrame(outer, text="녹음 파일 목록", padding=8)
        list_card.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        list_top = ttk.Frame(list_card)
        list_top.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(
            list_top, textvariable=self.folder_label_var, foreground="#475569", font=("Segoe UI", 8)
        ).pack(side=tk.LEFT)
        ttk.Button(list_top, text="↻ 새로고침", width=9, command=self._refresh_recording_list).pack(
            side=tk.RIGHT
        )

        tree_frame = ttk.Frame(list_card)
        tree_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        self.tree = ttk.Treeview(
            tree_frame,
            columns=("name", "size", "stt", "mtime"),
            show="headings",
            height=7,
            selectmode="browse",
        )
        self.tree.heading("name", text="파일명")
        self.tree.heading("size", text="용량")
        self.tree.heading("stt", text="STT 상태")
        self.tree.heading("mtime", text="수정 시각")
        self.tree.column("name", width=390, anchor=tk.W)
        self.tree.column("size", width=80, anchor=tk.E)
        self.tree.column("stt", width=95, anchor=tk.CENTER)
        self.tree.column("mtime", width=155, anchor=tk.CENTER)

        vsb = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<Double-1>", lambda _e: self._open_selected_transcript())

        list_btns = ttk.Frame(list_card)
        list_btns.pack(fill=tk.X, pady=(2, 0))
        self.list_play_btn = ttk.Button(
            list_btns,
            text="▶ 들어보기",
            style="Action.TButton",
            command=self._toggle_play_selected,
        )
        self.list_play_btn.pack(side=tk.LEFT)
        self.list_rename_btn = ttk.Button(
            list_btns,
            text="✏ 이름 변경",
            style="Action.TButton",
            command=self._rename_selected,
        )
        self.list_rename_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.list_stt_btn = ttk.Button(
            list_btns,
            text="⚡ 선택 파일 STT 변환",
            style="Action.TButton",
            command=self._transcribe_selected_in_list,
        )
        self.list_stt_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.open_md_btn = ttk.Button(
            list_btns,
            text="📄 결과 열기",
            style="Action.TButton",
            command=self._open_selected_transcript,
        )
        self.open_md_btn.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(
            list_btns,
            text="📂 폴더 열기",
            style="Action.TButton",
            command=self._open_output_dir,
        ).pack(side=tk.RIGHT)

        # 5) Collapsible Detail Logs (hidden by default for clean user UX)
        log_header = ttk.Frame(outer)
        log_header.pack(fill=tk.X)
        self.log_toggle_btn = ttk.Button(
            log_header, text="▸ 상세 로그 보기", command=self._toggle_log_drawer
        )
        self.log_toggle_btn.pack(side=tk.LEFT)

        self.log_frame = ttk.Frame(outer)
        self.log_text = scrolledtext.ScrolledText(
            self.log_frame, height=7, font=("Consolas", 9), state=tk.DISABLED
        )
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=(4, 0))

    def _toggle_log_drawer(self) -> None:
        self._log_expanded = not self._log_expanded
        if self._log_expanded:
            self.log_toggle_btn.configure(text="▾ 상세 로그 숨기기")
            self.log_frame.pack(fill=tk.BOTH, expand=False)
        else:
            self.log_toggle_btn.configure(text="▸ 상세 로그 보기")
            self.log_frame.pack_forget()

    def _update_runtime_banner(self) -> None:
        eff_eng = self._effective_engine()
        if eff_eng == "crispasr":
            crisp_lib = find_crispasr_library()
            if crisp_lib and is_crispasr_vulkan(crisp_lib):
                gpu_tag = f"Cohere 2 Vulkan ({self._vulkan_gpu_name})" if self._vulkan_gpu_name else "Cohere 2 Vulkan"
            elif crisp_lib:
                gpu_tag = f"Cohere 2 CPU ({self._threads}T)"
            else:
                gpu_tag = "Cohere 2 (setup-crispasr 필요)"
        elif eff_eng == "whisper-cpp":
            gpu_tag = f"GPU 가속 ({self._vulkan_gpu_name})" if self._vulkan_gpu_name else "Vulkan GPU"
        else:
            gpu_tag = f"CPU int8 ({self._threads}T)"
        gl_tag = " · 용어집 ON" if self.glossary_var.get().strip() else ""
        model_disp = (
            "cohere-2 (RAM 자동)" if self.model_var.get() == "cohere-2" else self.model_var.get()
        )
        self.runtime_banner_var.set(
            f"● 준비됨  ·  모델: {model_disp}  ·  언어: {self.lang_var.get()}  ·  "
            f"{gpu_tag}  ·  오프라인: {'ON' if self.offline_var.get() else 'OFF'}{gl_tag}"
        )
        self.folder_label_var.set(f"저장 폴더: {self.out_dir_var.get()}")

    def _persist_prefs(self) -> None:
        prefs = GuiPreferences(
            engine=self.engine_var.get(),
            model=self.model_var.get(),
            language=self.lang_var.get(),
            offline=self.offline_var.get(),
            auto_stt=self.auto_stt_var.get(),
            output_dir=self.out_dir_var.get(),
            glossary_file=self.glossary_var.get(),
            context_file=self.context_var.get(),
            prompt=self.prompt_var.get(),
            device_name=self.device_var.get(),
            capture_loopback=self.capture_loopback_var.get(),
            loopback_device_name=self.loopback_device_var.get(),
        )
        try:
            save_gui_prefs(prefs)
        except Exception:
            pass

    def apply_settings(
        self,
        *,
        engine: str,
        model: str,
        language: str,
        offline: bool,
        output_dir: str,
        glossary_file: str,
        context_file: str = "",
        prompt: str,
    ) -> None:
        self.engine_var.set(engine)
        self.model_var.set(model)
        self.lang_var.set(language)
        self.offline_var.set(offline)
        if output_dir.strip():
            self.out_dir_var.set(str(Path(output_dir).expanduser().resolve()))
        self.glossary_var.set(glossary_file.strip())
        self.context_var.set(context_file.strip())
        self.prompt_var.set(prompt.strip())
        self._update_runtime_banner()
        self._persist_prefs()
        self._refresh_recording_list()

    def _append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{ts}] {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _on_loopback_toggle(self) -> None:
        self._sync_loopback_combo_state()
        self._persist_prefs()

    def _sync_loopback_combo_state(self) -> None:
        recording = self._recorder is not None and self._recorder.is_recording
        if not self._loopback_supported:
            self.loopback_check.configure(state=tk.DISABLED)
            self.loopback_combo.configure(state=tk.DISABLED)
            return
        self.loopback_check.configure(state=tk.DISABLED if recording else tk.NORMAL)
        if recording or not self.capture_loopback_var.get() or not self._loopback_devices:
            self.loopback_combo.configure(state=tk.DISABLED)
        else:
            self.loopback_combo.configure(state="readonly")

    def _refresh_devices(self) -> None:
        try:
            self._devices = list_input_devices()
        except Exception as exc:
            self._devices = []
            self._append_log(f"마이크 목록 조회 실패: {exc}")
        labels = [d.display_label() for d in self._devices]
        self.device_combo["values"] = labels
        if self._saved_device_name and self._saved_device_name in labels:
            self.device_var.set(self._saved_device_name)
        elif labels:
            self.device_var.set(labels[0])

        if self._loopback_supported:
            try:
                self._loopback_devices = list_loopback_devices()
            except Exception as exc:
                self._loopback_devices = []
                self._append_log(f"PC 출력 장치 목록 조회 실패: {exc}")
            lb_labels = [d.display_label() for d in self._loopback_devices]
            self.loopback_combo["values"] = lb_labels
            if self._saved_loopback_name and self._saved_loopback_name in lb_labels:
                self.loopback_device_var.set(self._saved_loopback_name)
            elif lb_labels:
                self.loopback_device_var.set(lb_labels[0])
        self._sync_loopback_combo_state()

    def _selected_device_index(self) -> int | None:
        label = self.device_var.get()
        for dev in self._devices:
            if dev.display_label() == label:
                return dev.index
        return None

    def _selected_loopback_index(self) -> int | None:
        label = self.loopback_device_var.get()
        for dev in self._loopback_devices:
            if dev.display_label() == label:
                return dev.index
        return None

    def _open_mic_check(self) -> None:
        if self._recorder is not None and self._recorder.is_recording:
            messagebox.showinfo("녹음 중", "현재 회의 녹음이 진행 중입니다. 녹음 종료 후 점검해 주세요.")
            return
        MicCheckDialog(
            self.root,
            device_index=self._selected_device_index(),
            device_label=self.device_var.get() or "기본 마이크",
            player=self._player,
        )

    def _open_settings(self) -> None:
        SettingsDialog(self.root, self)

    # --- Recording list actions ---

    def _refresh_recording_list(self) -> None:
        folder = Path(self.out_dir_var.get() or ".").expanduser().resolve()
        self._recordings = list_recordings_in_dir(folder)
        for item_id in self.tree.get_children():
            self.tree.delete(item_id)
        for idx, row in enumerate(self._recordings):
            mtime_str = datetime.fromtimestamp(row["mtime"]).strftime("%Y-%m-%d %H:%M")
            stt_badge = "✓ 완료" if row["has_transcript"] else "대기"
            self.tree.insert(
                "",
                tk.END,
                iid=str(idx),
                values=(row["name"], f"{row['size_mb']:.1f} MB", stt_badge, mtime_str),
            )

    def _get_selected_recording(self) -> dict[str, Any] | None:
        sel = self.tree.selection()
        if not sel:
            return None
        idx = int(sel[0])
        if 0 <= idx < len(self._recordings):
            return self._recordings[idx]
        return None

    def _toggle_play_selected(self) -> None:
        if self._player.is_playing:
            self._player.stop()
            self.list_play_btn.configure(text="▶ 들어보기")
            return
        row = self._get_selected_recording()
        if row is None:
            messagebox.showinfo("선택 필요", "목록에서 들어볼 녹음 파일을 먼저 선택해 주세요.")
            return
        audio_path: Path = row["path"]
        self.list_play_btn.configure(text="■ 재생 정지")
        self._append_log(f"재생 시작: {audio_path.name}")

        def _done() -> None:
            try:
                self.root.after(0, lambda: self.list_play_btn.configure(text="▶ 들어보기"))
            except tk.TclError:
                pass

        def _err(msg: str) -> None:
            try:
                self.root.after(
                    0, lambda: messagebox.showerror("재생 오류", f"재생할 수 없습니다:\n{msg}")
                )
            except tk.TclError:
                pass

        self._player.play_file(audio_path, on_finished=_done, on_error=_err)

    def _rename_selected(self) -> None:
        row = self._get_selected_recording()
        if row is None:
            messagebox.showinfo("선택 필요", "이름을 바꿀 녹음 파일을 목록에서 선택해 주세요.")
            return
        if self._is_transcribing:
            messagebox.showinfo("진행 중", "변환이 끝난 뒤에 이름을 변경해 주세요.")
            return
        self._player.stop()
        audio_path: Path = row["path"]
        new_name = simpledialog.askstring(
            "녹음 파일 이름 변경",
            f"새 파일 이름을 입력하세요 (확장자 {audio_path.suffix} 자동 유지,\n"
            "연결된 .transcript.md / .json 파일도 함께 변경됩니다):",
            initialvalue=audio_path.stem,
            parent=self.root,
        )
        if not new_name:
            return
        try:
            res = rename_recording_and_transcripts(audio_path, new_name)
            if res["changed"]:
                self._append_log(f"이름 변경: {audio_path.name} -> {res['audio_path'].name}")
                if res["markdown_path"]:
                    self._last_md_path = res["markdown_path"]
                self._refresh_recording_list()
        except Exception as exc:
            messagebox.showerror("이름 변경 오류", str(exc))

    def _transcribe_selected_in_list(self) -> None:
        row = self._get_selected_recording()
        if row is None:
            messagebox.showinfo("선택 필요", "변환할 녹음 파일을 목록에서 선택해 주세요.")
            return
        self._begin_transcription([row["path"]], overwrite=row["has_transcript"])

    def _open_selected_transcript(self) -> None:
        row = self._get_selected_recording()
        target: Path | None = None
        audio_target: Path | None = None
        if row is not None and row.get("markdown_path"):
            target = row["markdown_path"]
            audio_target = row.get("path")
        elif self._last_md_path and self._last_md_path.is_file():
            target = self._last_md_path
        if target is None or not target.is_file():
            messagebox.showinfo("결과 없음", "아직 변환된 .transcript.md 파일이 없습니다.")
            return
        TranscriptViewerDialog(
            self.root,
            target,
            audio_path=audio_target,
            player=self._player,
            context_file=self.context_var.get(),
        )

    # --- External file selection ---

    def _choose_audio_files(self) -> None:
        chosen = filedialog.askopenfilenames(
            title="녹음 파일 선택 (최대 3개 권장)",
            filetypes=[
                ("Audio files", "*.m4a *.mp3 *.wav *.flac *.ogg *.mp4 *.aac"),
                ("All files", "*.*"),
            ],
        )
        if not chosen:
            return
        paths = [Path(p).resolve() for p in chosen]
        self._queued_files = paths
        try:
            total_sec = sum(probe_audio(p).duration_seconds for p in paths)
            eff_eng = self._effective_engine()
            tracker = ProgressTracker(
                total_sec, self.model_var.get(), self._monitor, engine_name=eff_eng
            )
            est = tracker.initial_estimate()
            names = ", ".join(p.name for p in paths[:2])
            if len(paths) > 2:
                names += f" 외 {len(paths) - 2}개"
            self.selected_files_var.set(
                f"선택됨 ({len(paths)}개, 총 {format_hms(total_sec)}): {names}"
            )
            self.init_est_var.set(
                f"~{format_duration_short(est.mid_seconds)} "
                f"({format_duration_short(est.low_seconds)}~{format_duration_short(est.high_seconds)})"
            )
            self.remaining_var.set(f"~{format_duration_short(est.mid_seconds)}")
            self.eta_var.set(f"~{format_clock(est.eta_mid)}")
            self.elapsed_var.set("0s")
            self.status_var.set(f"변환 준비됨 ({len(paths)}개 파일)")
            self._append_log(
                f"파일 선택 ({len(paths)}개, {format_hms(total_sec)}) | 초기 예상: {est.format_summary()}"
            )
            if not self._is_transcribing:
                self.run_btn.configure(state=tk.NORMAL)
        except Exception as exc:
            messagebox.showerror("파일 오류", f"오디오 파일을 읽을 수 없습니다:\n{exc}")

    def _start_queued_files(self) -> None:
        if not self._queued_files:
            return
        self._begin_transcription(list(self._queued_files), overwrite=True)

    # --- Accident-proof Streaming Recording & Crash Recovery ---

    def _check_unfinished_recordings(self) -> None:
        out_dir = Path(self.out_dir_var.get() or ".").expanduser().resolve()
        active_part = self._recorder.part_path if self._recorder is not None else None
        parts = find_unfinished_recordings(out_dir, exclude=active_part)
        if not parts:
            return

        names_preview = "\n".join(f"• {p.name}" for p in parts[:5])
        if len(parts) > 5:
            names_preview += f"\n… 외 {len(parts) - 5}개"
        ok = messagebox.askyesno(
            "미완료 녹음 복구",
            f"이전 비정상 종료로 저장되지 않은 녹음 {len(parts)}건이 발견되었습니다:\n\n"
            f"{names_preview}\n\n"
            "지금 표준 .m4a 파일로 복구할까요?",
            default=messagebox.YES,
            parent=self.root,
        )
        if not ok:
            return

        self._is_saving = True
        self._set_controls_busy(True)
        self.progress_var.set(0.0)
        self.status_var.set(f"미완료 녹음 {len(parts)}건 복구 중...")
        self._append_log(f"미완료 녹음 복구 시작 ({len(parts)}건)...")

        def _recover_worker() -> None:
            recovered: list[tuple[Path, float]] = []
            errors: list[str] = []
            with prevent_system_sleep():
                for idx, part in enumerate(parts, start=1):
                    try:
                        saved, dur = recover_unfinished_recording(part)
                        recovered.append((saved, dur))
                        self._events.put(
                            ("save_progress", (saved.name, (idx / float(len(parts))) * 100.0))
                        )
                    except Exception as exc:
                        errors.append(f"{part.name}: {exc}")
            self._events.put(("recover_done", (recovered, errors)))

        threading.Thread(target=_recover_worker, daemon=True).start()

    def _start_recording(self) -> None:
        if self._is_transcribing or self._is_saving:
            messagebox.showinfo("진행 중", "현재 저장 또는 STT 변환이 진행 중입니다.")
            return
        self._player.stop()
        out_dir = Path(self.out_dir_var.get() or ".").expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            free_bytes = shutil.disk_usage(out_dir).free
            if free_bytes < _LOW_DISK_WARNING_BYTES:
                free_mb = free_bytes / (1024 * 1024)
                ok_disk = messagebox.askyesno(
                    "디스크 여유 공간 부족 경고",
                    f"저장 드라이브의 여유 공간이 {free_mb:.0f} MB로 부족합니다.\n"
                    "(1시간 녹음 임시 파일에 약 320MB가 필요합니다.)\n\n"
                    "그래도 녹음을 시작할까요?",
                    default=messagebox.NO,
                    parent=self.root,
                )
                if not ok_disk:
                    return
        except OSError:
            pass
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        part_path = out_dir / f"{stamp}_recording{WAV_PART_SUFFIX}"
        use_loopback = bool(self.capture_loopback_var.get() and self._loopback_supported)
        try:
            self._recorder = AudioRecorder(
                device_index=self._selected_device_index(),
                part_path=part_path,
                capture_loopback=use_loopback,
                loopback_device_index=self._selected_loopback_index() if use_loopback else None,
            )
            self._recorder.start()
        except Exception as exc:
            self._recorder = None
            messagebox.showerror("녹음 오류", f"마이크 녹음을 시작할 수 없습니다:\n{exc}")
            return

        self._sleep_guard.acquire()
        self.rec_start_btn.configure(state=tk.DISABLED)
        self.rec_pause_btn.configure(state=tk.NORMAL, text="⏸ 일시정지")
        self.rec_stop_btn.configure(state=tk.NORMAL)
        self.device_combo.configure(state=tk.DISABLED)
        self._sync_loopback_combo_state()
        self.rec_state_var.set("● 녹음 중")
        self.rec_state_lbl.configure(foreground="#dc2626")
        self.clip_warn_var.set("")
        self.health_warn_var.set("")
        self._last_health_status = "ok"
        if use_loopback:
            self.status_var.set("회의 녹음 중... (마이크 + PC 출력 · 실시간 저장 · 절전 방지 ON)")
            self._append_log(
                f"녹음 시작 (마이크={self.device_var.get()}, "
                f"PC 출력={self._recorder.loopback_device_name or self.loopback_device_var.get()}, "
                f"{self._recorder.sample_rate}Hz, 실시간 저장={part_path.name}, 절전 방지 ON)"
            )
        else:
            self.status_var.set("회의 녹음 중... (실시간 디스크 저장 · 절전 방지 ON)")
            self._append_log(
                f"녹음 시작 (마이크={self.device_var.get()}, {self._recorder.sample_rate}Hz, "
                f"실시간 저장={part_path.name}, 절전 방지 ON)"
            )

    def _toggle_pause(self) -> None:
        if self._recorder is None or not self._recorder.is_recording:
            return
        if self._recorder.is_paused:
            self._recorder.resume()
            self.rec_pause_btn.configure(text="⏸ 일시정지")
            self.rec_state_var.set("● 녹음 중")
            self.rec_state_lbl.configure(foreground="#dc2626")
            self._append_log("녹음 재개")
        else:
            self._recorder.pause()
            self.rec_pause_btn.configure(text="▶ 이어서 녹음")
            self.rec_state_var.set("⏸ 일시정지됨")
            self.rec_state_lbl.configure(foreground="#d97706")
            self._append_log("녹음 일시정지")

    def _stop_recording(self) -> None:
        if self._recorder is None or not self._recorder.is_recording:
            return
        elapsed = self._recorder.elapsed_seconds
        # Accident-proof guard: ask confirmation if recording > 10 seconds
        if elapsed >= 10.0:
            ok = messagebox.askyesno(
                "녹음 종료 확인",
                f"현재 {format_hms(elapsed)} 녹음 중입니다.\n"
                "녹음을 종료하고 파일로 저장할까요?",
                default=messagebox.NO,
                parent=self.root,
            )
            if not ok:
                return

        recorder = self._recorder
        try:
            wav_part, _sr, _samples = recorder.stop_and_finalize_wav()
        except Exception as exc:
            messagebox.showerror("저장 오류", str(exc))
            wav_part = None
        finally:
            self._recorder = None
            self._sleep_guard.release()
            self.rec_start_btn.configure(state=tk.NORMAL)
            self.rec_pause_btn.configure(state=tk.DISABLED, text="⏸ 일시정지")
            self.rec_stop_btn.configure(state=tk.DISABLED)
            self.device_combo.configure(state="readonly")
            self._sync_loopback_combo_state()
            self.rec_state_var.set("대기 중")
            self.rec_state_lbl.configure(foreground="#475569")
            self.rec_timer_var.set("00:00:00")
            self.db_readout_var.set("-60.0 dB | 대기 중")
            self.clip_warn_var.set("")
            self.health_warn_var.set("")
            self._last_health_status = "ok"
            self.vu_meter.reset()

        if wav_part is None:
            return

        stem = (
            wav_part.name[: -len(WAV_PART_SUFFIX)]
            if wav_part.name.lower().endswith(WAV_PART_SUFFIX)
            else wav_part.stem
        )
        m4a_path = wav_part.with_name(f"{stem}.m4a")
        auto_stt = self.auto_stt_var.get()

        self._is_saving = True
        self._set_controls_busy(True)
        self.progress_var.set(0.0)
        self.status_var.set(f"녹음 파일 저장 중 (.m4a 인코딩): {m4a_path.name}")
        self._append_log(f"녹음 종료 -> 백그라운드 .m4a 인코딩 시작 ({m4a_path.name})")

        def _save_worker() -> None:
            try:
                last_pct = -5.0

                def _on_enc_prog(pct: float) -> None:
                    nonlocal last_pct
                    if pct - last_pct >= 2.0 or pct >= 99.5:
                        last_pct = pct
                        self._events.put(("save_progress", (m4a_path.name, pct)))

                with prevent_system_sleep():
                    saved = encode_wav_to_m4a(
                        wav_part,
                        m4a_path,
                        on_progress=_on_enc_prog,
                        remove_source=True,
                    )
                self._events.put(("save_done", (saved, auto_stt)))
            except Exception as exc:
                self._events.put(("save_error", (wav_part, str(exc))))

        threading.Thread(target=_save_worker, daemon=True).start()

    # --- STT Worker ---

    def _set_controls_busy(self, busy: bool) -> None:
        self._is_transcribing = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.rec_start_btn.configure(state=state)
        self.pick_btn.configure(state=state)
        self.list_stt_btn.configure(state=state)
        self.list_rename_btn.configure(state=state)
        self.run_btn.configure(
            state=tk.DISABLED if (busy or not self._queued_files) else tk.NORMAL
        )

    def _begin_transcription(self, audio_paths: list[Path], *, overwrite: bool = True) -> None:
        if self._is_transcribing or not audio_paths:
            return
        self._player.stop()
        self._set_controls_busy(True)
        self.progress_var.set(0.0)

        engine_name = self._effective_engine()
        model = self.model_var.get()
        lang_raw = self.lang_var.get()
        lang = None if lang_raw == "auto" else lang_raw
        offline = self.offline_var.get()
        out_dir = Path(self.out_dir_var.get() or audio_paths[0].parent).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        prompt = self.prompt_var.get().strip() or None

        hotwords = None
        glossary_text = self.glossary_var.get().strip()
        if glossary_text:
            gpath = Path(glossary_text)
            if gpath.is_file():
                terms = [
                    line.strip()
                    for line in gpath.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.strip().startswith("#")
                ]
                hotwords = ", ".join(terms) or None

        def _worker() -> None:
            try:
                config = TranscribeConfig(
                    model=model,
                    language=lang,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=self._threads,
                    vad_filter=True,
                    condition_on_previous_text=False,
                    initial_prompt=prompt,
                    hotwords=hotwords,
                    offline=offline,
                )
                engine = create_engine(engine_name, config)
                with prevent_system_sleep():
                    try:
                        total = len(audio_paths)
                        last_md: Path | None = None
                        last_json: Path | None = None
                        last_meta: dict[str, Any] = {}

                        for idx, audio_path in enumerate(audio_paths, start=1):
                            target_dir = audio_path.parent if audio_path.parent == out_dir else out_dir
                            md_path = target_dir / f"{audio_path.stem}.transcript.md"
                            json_path = target_dir / f"{audio_path.stem}.transcript.json"

                            if not overwrite and md_path.is_file():
                                self._events.put(("log", f"[{idx}/{total}] 이미 존재해 스킵: {md_path.name}"))
                                last_md = md_path
                                continue

                            info = probe_audio(audio_path)
                            tracker = ProgressTracker(
                                info.duration_seconds, model, self._monitor, engine_name=engine_name
                            )
                            est = tracker.initial_estimate()
                            self._events.put(
                                ("init", (idx, total, audio_path, info, est, engine_name, model, lang_raw, offline))
                            )

                            last_pct = -1.0

                            def _on_prog(pos: float, dur: float, segs: int) -> None:
                                nonlocal last_pct
                                snap = tracker.update(pos, segs)
                                if snap.percent - last_pct >= 1.0 or snap.percent >= 99.5:
                                    last_pct = snap.percent
                                    self._events.put(("progress", (idx, total, audio_path.name, snap)))

                            result = engine.transcribe(audio_path, on_progress=_on_prog)
                            if getattr(engine, "last_selection", None) is not None:
                                sel = engine.last_selection
                                self._events.put(("log", f"  메모리 기반 선택: {sel.selected_model} ({sel.reason})"))
                            for wmsg in result.warnings:
                                self._events.put(("log", f"  경고: {wmsg}"))
                            fmt = FormatOptions()
                            md_path.write_text(render_markdown(result, options=fmt), encoding="utf-8")
                            json_path.write_text(
                                dump_json(render_json_document(result, options=fmt)),
                                encoding="utf-8",
                            )
                            last_md = md_path
                            last_json = json_path
                            last_meta = result.to_metadata_dict()
                            self._events.put(("file_done", (idx, total, last_meta, md_path, json_path)))

                        self._events.put(("all_done", (total, last_meta, last_md, last_json)))
                    finally:
                        close_fn = getattr(engine, "close", None)
                        if callable(close_fn):
                            close_fn()
            except Exception as exc:
                self._events.put(("error", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    # --- UI Polling ---

    def _poll_events(self) -> None:
        try:
            while True:
                kind, data = self._events.get_nowait()
                if kind == "log":
                    self._append_log(data)
                elif kind == "init":
                    idx, total, audio_path, info, est, engine_name, model, lang_raw, offline = data
                    self.init_est_var.set(
                        f"~{format_duration_short(est.mid_seconds)} "
                        f"({format_duration_short(est.low_seconds)}~{format_duration_short(est.high_seconds)})"
                    )
                    self.remaining_var.set(f"~{format_duration_short(est.mid_seconds)}")
                    self.eta_var.set(f"~{format_clock(est.eta_mid)}")
                    self.elapsed_var.set("0s")
                    self.status_var.set(
                        f"[{idx}/{total}] 변환 중: {audio_path.name} ({engine_name} · {model} · {lang_raw})"
                    )
                    self._append_log(
                        f"[{idx}/{total}] STT 시작 | {audio_path.name} ({format_hms(info.duration_seconds)}) | "
                        f"엔진={engine_name} | 모델={model} | 언어={lang_raw} | 오프라인={'ON' if offline else 'OFF'}"
                    )
                    self._append_log(f"  초기 예상: {est.format_summary()}")
                elif kind == "progress":
                    idx, total, fname, snap = data
                    self.progress_var.set(snap.percent)
                    self.elapsed_var.set(format_duration_short(snap.elapsed_seconds))
                    self.remaining_var.set(f"~{format_duration_short(snap.remaining_seconds)}")
                    self.eta_var.set(format_clock(snap.eta))
                    self.resource_var.set(snap.resources.format_compact())
                    self.status_var.set(
                        f"[{idx}/{total}] {fname}: {snap.percent:.1f}% "
                        f"({format_hms(snap.pos_seconds)} / {format_hms(snap.duration_seconds)}, {snap.segment_count}구간)"
                    )
                elif kind == "file_done":
                    idx, total, meta, md_path, json_path = data
                    self._last_md_path = md_path
                    self._append_log(
                        f"[{idx}/{total}] 완료 ({format_duration_short(meta['elapsed_seconds'])}, "
                        f"RTF={meta['realtime_factor']}x, {meta['char_count']}자) -> {md_path.name}"
                    )
                    self._refresh_recording_list()
                elif kind == "all_done":
                    total, meta, md_path, _json_path = data
                    self.progress_var.set(100.0)
                    if meta:
                        self.elapsed_var.set(format_duration_short(meta["elapsed_seconds"]))
                    self.remaining_var.set("0s")
                    self.eta_var.set(format_clock(datetime.now().astimezone()))
                    self.status_var.set(f"변환 완료! ({total}개 파일)")
                    if md_path:
                        self._last_md_path = md_path
                    self._set_controls_busy(False)
                    self._refresh_recording_list()
                elif kind == "save_progress":
                    fname, pct = data
                    self.progress_var.set(pct)
                    self.status_var.set(f"녹음 파일 저장 중 (.m4a 인코딩): {fname} ({pct:.0f}%)")
                elif kind == "save_done":
                    saved_path, auto_stt = data
                    self._is_saving = False
                    self._set_controls_busy(False)
                    self.progress_var.set(100.0)
                    self._append_log(f"녹음 저장 완료: {saved_path}")
                    self._refresh_recording_list()
                    if auto_stt:
                        self._begin_transcription([saved_path], overwrite=True)
                    else:
                        self.status_var.set(f"녹음 저장 완료: {saved_path.name}")
                elif kind == "save_error":
                    wav_part, err_msg = data
                    self._is_saving = False
                    self._set_controls_busy(False)
                    self.status_var.set("녹음 저장 오류")
                    self._append_log(f"저장 오류 ({wav_part.name} 보존됨): {err_msg}")
                    messagebox.showerror(
                        "저장 오류",
                        f".m4a 변환 중 오류가 발생했습니다:\n{err_msg}\n\n"
                        f"원본 녹음 데이터는 보존되어 있습니다:\n{wav_part}",
                        parent=self.root,
                    )
                elif kind == "recover_done":
                    recovered, errors = data
                    self._is_saving = False
                    self._set_controls_busy(False)
                    self.progress_var.set(100.0 if recovered else 0.0)
                    self._refresh_recording_list()
                    for saved_p, dur in recovered:
                        self._append_log(f"복구 완료: {saved_p.name} ({format_hms(dur)})")
                    for err in errors:
                        self._append_log(f"복구 실패: {err}")
                    summary_lines = [f"복구 완료: {len(recovered)}건"]
                    if errors:
                        summary_lines.append(f"복구 실패: {len(errors)}건")
                    self.status_var.set(" · ".join(summary_lines))
                    messagebox.showinfo(
                        "녹음 복구 완료",
                        "\n".join(summary_lines)
                        + (
                            "\n\n목록에서 복구된 파일을 바로 재생하거나 STT 변환할 수 있습니다."
                            if recovered
                            else ""
                        ),
                        parent=self.root,
                    )
                elif kind == "error":
                    self._set_controls_busy(False)
                    self.status_var.set("오류 발생")
                    self._append_log(f"오류: {data}")
                    messagebox.showerror("변환 오류", data)
        except queue.Empty:
            pass

        self.root.after(150, self._poll_events)

    def _poll_audio_meter(self) -> None:
        if self._recorder is not None and self._recorder.is_recording:
            self.rec_timer_var.set(format_hms(self._recorder.elapsed_seconds))
            snap = self._recorder.meter_snapshot()
            self.vu_meter.update_meter(snap)
            if self._recorder.capture_loopback:
                lb_db = self._recorder.loopback_rms_db
                lb_txt = "무음" if lb_db <= MIN_DB + 0.5 else f"{lb_db:5.1f} dB"
                self.db_readout_var.set(
                    f"마이크 {snap.rms_db:5.1f} dB | PC 출력 {lb_txt} | {snap.status_label()}"
                )
            else:
                self.db_readout_var.set(
                    f"현재 {snap.rms_db:5.1f} dB (피크 {snap.peak_db:5.1f} dB) | {snap.status_label()}"
                )
            if snap.clip_count > 0:
                self.clip_warn_var.set(f"⚠ 찢어짐(클리핑) {snap.clip_count}회")
            else:
                self.clip_warn_var.set("")

            health = self._recorder.health_snapshot()
            if health.status != "ok":
                self.health_warn_var.set(health.headline)
                self.health_warn_lbl.configure(
                    foreground="#dc2626" if health.status == "stream_stalled" else "#b45309"
                )
                if self._last_health_status != health.status:
                    self._append_log(f"녹음 경고: {health.headline}")
            else:
                if self.health_warn_var.get():
                    self.health_warn_var.set("")
            self._last_health_status = health.status
        self.root.after(100, self._poll_audio_meter)

    def _poll_resources(self) -> None:
        snap = self._monitor.sample()
        self.resource_var.set(snap.format_compact())
        self.root.after(800, self._poll_resources)

    def _open_output_dir(self) -> None:
        target = Path(self.out_dir_var.get() or ".").expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        _open_path_in_os(target)

    def _on_close(self) -> None:
        if self._is_saving:
            messagebox.showinfo(
                "저장 중",
                "녹음 파일을 .m4a로 저장하는 중입니다. 잠시 후 다시 닫아 주세요.",
                parent=self.root,
            )
            return
        if self._recorder is not None and self._recorder.is_recording:
            ok = messagebox.askyesno(
                "녹음 중 종료 확인",
                "현재 녹음이 진행 중입니다. 저장하지 않고 창을 닫을까요?",
                default=messagebox.NO,
                parent=self.root,
            )
            if not ok:
                return
            self._recorder.abort()
        self._sleep_guard.release()
        self._player.stop()
        self._persist_prefs()
        self.root.destroy()


def launch_gui(
    *,
    engine: str = "auto",
    model: str = DEFAULT_MODEL,
    language: str = "ko",
    output_dir: Path | None = None,
    offline: bool = True,
) -> None:
    """Launch the sorimd Tkinter GUI window."""
    root = tk.Tk()
    SorimdApp(
        root,
        initial_engine=engine,
        initial_model=model,
        initial_language=language,
        initial_output_dir=output_dir,
        initial_offline=offline,
    )
    root.mainloop()
