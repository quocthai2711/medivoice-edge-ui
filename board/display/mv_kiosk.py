#!/usr/bin/env python3
"""MediVoice kiosk window: one fullscreen WebKitGTK view for Weston kiosk-shell.

The Wayland app_id (--app-id) decides which output Weston puts the window on
(weston.ini [output] app-ids=...). Shows a local "starting" page until the app
server answers, reloads if the web process dies, and saves a PNG of what it
shows to /tmp/mv_kiosk_<app-id>.png on SIGUSR1 (for remote checks).
"""
import argparse
import signal
import sys
import urllib.request

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.1")
from gi.repository import GLib, Gtk, WebKit2  # noqa: E402

WAIT_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;background:#f6f7f9;color:#1d2733;
font-family:'Noto Sans','DejaVu Sans',sans-serif;display:flex;
align-items:center;justify-content:center;text-align:center}
h1{font-size:6vmin;margin:0 0 2vmin}p{font-size:3vmin;color:#5b6775;margin:0}
</style></head><body><div><h1>MediVoice Edge</h1>
<p>Đang khởi động ứng dụng…</p></div></body></html>"""


def hdmi_native_width(path: str = "/sys/class/drm/card0-HDMI-A-1/edid") -> int:
    """Horizontal active pixels of the EDID's first detailed timing (0 if unreadable)."""
    try:
        with open(path, "rb") as f:
            e = f.read(128)
        return e[56] + ((e[58] & 0xF0) << 4) if len(e) >= 59 else 0
    except OSError:
        return 0


def server_up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.status < 500
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--app-id", required=True)
    ap.add_argument("--probe", default="http://127.0.0.1:8765/api/system")
    ap.add_argument("--zoom", type=float, default=0.0, help="page zoom; 0 = pick from the screen")
    ap.add_argument("--auto", action="store_true",
                    help="pick the UI profile from the screen's physical width (EDID): under 30 cm -> "
                         "?display=panel (7\" touch, layout ~853 px wide), else ?display=board "
                         "(24\" read from 2-3 m, layout 1280 px wide)")
    ap.add_argument("--route", default="#/dich")
    args = ap.parse_args()

    GLib.set_prgname(args.app_id)  # becomes the xdg_toplevel app_id
    Gtk.init(sys.argv[:1])

    url, zoom = args.url, args.zoom
    if args.auto:
        from gi.repository import Gdk

        disp = Gdk.Display.get_default()
        mon = disp.get_primary_monitor() or (disp.get_monitor(0) if disp.get_n_monitors() else None)
        width = mon.get_geometry().width * mon.get_scale_factor() if mon else 1920
        native = hdmi_native_width()
        # A panel whose own resolution is under 1280 px wide (the 7" MPI7002: 1024x600) is the
        # small touch panel, whatever mode Weston sends it; its EDID size (41 cm) is not real.
        small = 0 < native < 1280 or (native == 0 and width < 1100)
        print(f"[kiosk {args.app_id}] HDMI native width {native} px", flush=True)
        # The layout width each profile was drawn for: 853 px (7") or 1280 px (24").
        profile, layout_w = ("panel", 853) if small else ("board", 1280)
        auto_zoom = round(width / layout_w, 2)
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}display={profile}{args.route}"
        zoom = zoom or auto_zoom
        print(f"[kiosk {args.app_id}] screen {width} px wide -> {profile}, zoom {zoom}", flush=True)
    args.url, args.zoom = url, zoom or 1.0

    ctx = WebKit2.WebContext.get_default()
    ctx.set_cache_model(WebKit2.CacheModel.DOCUMENT_VIEWER)
    view = WebKit2.WebView.new_with_context(ctx)
    s = view.get_settings()
    s.set_hardware_acceleration_policy(WebKit2.HardwareAccelerationPolicy.NEVER)
    s.set_enable_media_stream(True)
    s.set_enable_mediasource(True)
    s.set_enable_webaudio(True)
    s.set_media_playback_requires_user_gesture(False)
    s.set_enable_write_console_messages_to_stdout(True)
    s.set_enable_back_forward_navigation_gestures(False)
    view.set_zoom_level(args.zoom)

    def on_permission(_view, req):
        req.allow()  # local app only: camera/mic/notifications
        return True

    view.connect("permission-request", on_permission)
    view.connect("context-menu", lambda *_: True)  # no right-click menu

    state = {"app_loaded": False}

    def load_app():
        if server_up(args.probe):
            state["app_loaded"] = True
            print(f"[kiosk {args.app_id}] loading {args.url}", flush=True)
            view.load_uri(args.url)
            return False
        return True  # keep polling

    def on_load_failed(_view, _event, uri, err):
        print(f"[kiosk {args.app_id}] load failed {uri}: {err.message}", flush=True)
        if state["app_loaded"]:
            state["app_loaded"] = False
            view.load_html(WAIT_HTML, "about:blank")
            GLib.timeout_add_seconds(2, load_app)
        return True

    def on_crash(_view, reason):
        print(f"[kiosk {args.app_id}] web process terminated ({reason}), reloading", flush=True)
        state["app_loaded"] = False
        GLib.timeout_add_seconds(1, load_app)

    view.connect("load-failed", on_load_failed)
    view.connect("web-process-terminated", on_crash)

    def snapshot(*_):
        path = f"/tmp/mv_kiosk_{args.app_id}.png"

        def done(v, res):
            try:
                surf = v.get_snapshot_finish(res)
                surf.write_to_png(path)
                print(f"[kiosk {args.app_id}] snapshot {path}", flush=True)
            except Exception as e:  # pragma: no cover - diagnostics only
                print(f"[kiosk {args.app_id}] snapshot failed: {e}", flush=True)

        view.get_snapshot(WebKit2.SnapshotRegion.VISIBLE, WebKit2.SnapshotOptions.NONE, None, done)
        return True

    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGUSR1, snapshot)
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, lambda *_: (Gtk.main_quit(), False)[1])

    win = Gtk.Window(title="MediVoice")
    win.set_decorated(False)
    win.add(view)
    win.connect("destroy", Gtk.main_quit)
    win.show_all()
    win.fullscreen()

    view.load_html(WAIT_HTML, "about:blank")
    if load_app():
        GLib.timeout_add_seconds(2, load_app)
    Gtk.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
