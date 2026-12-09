"""People Counter + Plate Reader web interface.

Run:   python web\\people_counter_server.py        (or double-click "People Counter.bat")
Open:  http://127.0.0.1:8000          people IN / OUT counting
       http://127.0.0.1:8000/plates   number-plate detection + reading
       http://127.0.0.1:8000/weapons  weapon detection (gun, knife, bat) on people
       http://127.0.0.1:8000/fire     fire and smoke detection
       http://127.0.0.1:8000/crowd    crowd size over time + crowd-rush alerts

Upload a video in the browser, press Start: build-mingw\\cctv_edge.exe analyses it with the
person detector and the counting line from config\\video.yaml, and the page shows the live
picture and the IN / OUT / TOTAL counts. Python standard library only, nothing to install.
The server listens on this PC only (127.0.0.1). With --lan it can also be opened from a
phone on the same Wi-Fi: it then prints a link with an access key, and only browsers that
opened that link (or this PC itself) get in.
"""
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build-mingw" / "cctv_edge.exe"
BASE_CONFIG = ROOT / "config" / "video.yaml"
UPLOADS = ROOT / "uploads"
WORK = Path(tempfile.gettempdir()) / "people_counter"
PREVIEW = WORK / "live.jpg"
PAGES = {"/": "index.html", "/index.html": "index.html", "/plates": "plates.html", "/plates.html": "plates.html",
         "/weapons": "weapons.html", "/weapons.html": "weapons.html",
         "/fire": "fire.html", "/fire.html": "fire.html",
         "/crowd": "crowd.html", "/crowd.html": "crowd.html"}
CROWD_ZONE = """
    zones:
      - name: "whole picture"
        type: "crowd"
        points: [ 0.0, 0.0,  1.0, 0.0,  1.0, 1.0,  0.0, 1.0 ]"""
CROWD_RE = re.compile(r"CROWD people=(\d+)")
FIRE_BLOCK = """
  fire_smoke:
    path: "models/fire_smoke.onnx"
    format: "yolo"
    provider: "cuda"
    conf: 0.30
    labels: [ "smoke", "fire" ]
"""
WEAPON_BLOCK = """
  weapon:
    path: "models/weapon.onnx"
    format: "yolo"
    provider: "cuda"
    conf: 0.50
    nms_iou: 0.5
    labels: [ "gun", "knife", "bat" ]
"""
WEB = Path(__file__).resolve().parent
PORT = int(os.environ.get("PEOPLE_COUNTER_PORT", "8000"))
LAN = "--lan" in sys.argv
LAN_KEY = secrets.token_urlsafe(6) if LAN else None  # new key on every start
VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".m4v", ".webm", ".mpg", ".mpeg", ".ts"}

LINES = {
    "vertical": "[ 0.50, 0.05,  0.50, 0.95 ]",    # people walk left / right
    "horizontal": "[ 0.05, 0.50,  0.95, 0.50 ]",  # people walk up / down
}


class Job:
    """The one analysis that can run at a time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.reset("", "count", None)
        self.state = "idle"

    def reset(self, video, mode="count", run_dir=None):
        self.mode = mode          # count | plates | weapons | fire | crowd
        self.crowd = []           # crowd: people in view, one value per second
        self.run_dir = run_dir    # plates: this run's output folder (events + snapshots)
        self.state = "loading"  # loading -> running -> finished | stopped | error
        self.video = video
        self.n_in = self.n_out = 0
        self.types = {}           # vehicles: {"car": {"in": 2, "out": 1}, ...}
        self.message = ""
        self.result = False
        self.ended = False
        self.started = time.time()

    def snapshot(self):
        with self.lock:
            plates = read_plates(self.run_dir) if self.mode == "plates" else []
            return {
                "mode": self.mode,
                "plates": plates,
                "weapons": read_weapons(self.run_dir) if self.mode == "weapons" else [],
                "fires": read_fires(self.run_dir) if self.mode == "fire" else [],
                "crowd": crowd_summary(self.crowd, self.run_dir) if self.mode == "crowd" else None,
                "state": self.state,
                "video": self.video,
                "in": self.n_in,
                "out": self.n_out,
                "total": self.n_in + self.n_out,
                "types": self.types,
                "message": self.message,
                "seconds": round(time.time() - self.started) if self.state in ("loading", "running") else None,
            }


JOB = Job()
VEHICLE_RE = re.compile(r"EVENT .*\bvehicle_(?:entry|exit) .* (IN|OUT) (\w+)\s*$")
RESULT_RE = re.compile(r"RESULT\s+people IN: (\d+)\s+OUT: (\d+)")


def read_plates(run_dir):
    """plate_read events of a plates run, oldest first, from its own events-*.jsonl."""
    out = []
    if not run_dir:
        return out
    for f in sorted(Path(run_dir).glob("events-*.jsonl")):
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for ln in lines:
            try:
                e = json.loads(ln)
            except ValueError:
                continue  # a line still being written
            if e.get("type") != "plate_read":
                continue
            m = re.search(r"Plate: (\S+) \(confidence ([\d.]+), read (\d+) times\)", e.get("detail", ""))
            snap = Path(e.get("snapshot") or "").name
            out.append({
                "text": m.group(1) if m else e.get("detail", ""),
                "confidence": float(m.group(2)) if m else e.get("confidence", 0),
                "reads": int(m.group(3)) if m else 0,
                "time": (e.get("timestamp") or "")[11:19],
                "snapshot": f"/snap/{Path(run_dir).name}/{snap}" if snap else "",
            })
    return out


def read_weapons(run_dir):
    """armed_intruder alerts of a weapons run, oldest first."""
    out = []
    if not run_dir:
        return out
    for f in sorted(Path(run_dir).glob("events-*.jsonl")):
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for ln in lines:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if e.get("type") != "armed_intruder":
                continue
            m = re.match(r"(\S+) seen in (\d+) frames", e.get("detail", ""))
            snap = Path(e.get("snapshot") or "").name
            out.append({
                "weapon": m.group(1) if m else "weapon",
                "frames": int(m.group(2)) if m else 0,
                "confidence": e.get("confidence", 0),
                "person": e.get("track_id", -1),
                "time": (e.get("timestamp") or "")[11:19],
                "snapshot": f"/snap/{Path(run_dir).name}/{snap}" if snap else "",
            })
    return out


def crowd_summary(series, run_dir):
    rushes = []
    if run_dir:
        for f in sorted(Path(run_dir).glob("events-*.jsonl")):
            try:
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for ln in lines:
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue
                if e.get("type") in ("crowd_limit", "crowd_rush", "stampede_risk"):
                    snap = Path(e.get("snapshot") or "").name
                    rushes.append({"kind": e["type"], "detail": e.get("detail", ""),
                                   "time": (e.get("timestamp") or "")[11:19],
                                   "snapshot": f"/snap/{Path(run_dir).name}/{snap}" if snap else ""})
    return {
        "now": series[-1] if series else 0,
        "peak": max(series) if series else 0,
        "avg": round(sum(series) / len(series), 1) if series else 0,
        "series": series[-900:],
        "alerts": rushes,
    }


def read_fires(run_dir):
    """fire and smoke alerts of a fire run, oldest first."""
    out = []
    if not run_dir:
        return out
    for f in sorted(Path(run_dir).glob("events-*.jsonl")):
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for ln in lines:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if e.get("type") not in ("fire", "smoke"):
                continue
            snap = Path(e.get("snapshot") or "").name
            out.append({
                "kind": e["type"],
                "detail": e.get("detail", ""),
                "confidence": e.get("confidence", 0),
                "time": (e.get("timestamp") or "")[11:19],
                "snapshot": f"/snap/{Path(run_dir).name}/{snap}" if snap else "",
            })
    return out


def live_url(raw):
    """A live camera link, e.g. from the IP Webcam app. http://IP:8080 becomes http://IP:8080/video."""
    u = urllib.parse.urlparse(raw.strip())
    if u.scheme not in ("http", "https", "rtsp") or not u.hostname:
        raise ValueError("live camera link must start with http://, https:// or rtsp:// (e.g. http://192.168.1.34:8080)")
    if u.scheme in ("http", "https") and u.path in ("", "/"):
        u = u._replace(path="/video")  # IP Webcam's MJPEG stream
    return urllib.parse.urlunparse(u)


def make_config(line, swap, mode="count", run_dir=None, min_people=6, url=None):
    text = BASE_CONFIG.read_text(encoding="utf-8")
    if url:
        # Live camera instead of a file: the camera reads this link until Stop is pressed.
        text, n = re.subn(r'(\n\s+url: )"[^"]*"', lambda m: m.group(1) + json.dumps(url), text, count=1)
        if n != 1:
            raise RuntimeError("could not find the camera url in config/video.yaml")
    if mode == "crowd":
        # Crowd analytics on the whole picture; crowd_min_people from the page.
        text = re.sub(r'analytics: \[[^\]]*\]', lambda m: 'analytics: [ "crowd" ]' + CROWD_ZONE, text, count=1)
        text = re.sub(r"preview_zones: 1", "preview_zones: 0", text)
        text = re.sub(r'output_dir: "[^"]*"', 'output_dir: "' + str(run_dir).replace("\\", "/") + '"', text)
        text = text.rstrip() + (f"\n\nanalytics:\n  crowd_min_people: {int(min_people)}\n  crowd_sustain_s: 2\n"
                                "\nrules:\n  crowd_limit: { min_confidence: 0.0, cooldown_s: 0 }\n")
    elif mode == "fire":
        # The fire/smoke model on the whole picture, 4 times a second; alerts in this run's folder.
        text, n = re.subn(r'(classes: \[ "person"[^\]]*\])', lambda m: m.group(1) + FIRE_BLOCK.rstrip(), text, count=1)
        if n != 1:
            raise RuntimeError("could not find the detector classes in config/video.yaml")
        text = re.sub(r'analytics: \[[^\]]*\]', 'analytics: [ "fire_smoke" ]\n    fire_fps: 4', text)
        text = re.sub(r"preview_zones: 1", "preview_zones: 0", text)
        text = re.sub(r'output_dir: "[^"]*"', 'output_dir: "' + str(run_dir).replace("\\", "/") + '"', text)
    elif mode == "weapons":
        # The weapon model, checked on every person; alerts and snapshots in this run's folder.
        text, n = re.subn(r'(classes: \[ "person"[^\]]*\])', lambda m: m.group(1) + WEAPON_BLOCK.rstrip(), text, count=1)
        if n != 1:
            raise RuntimeError("could not find the detector classes in config/video.yaml")
        text = re.sub(r'analytics: \[[^\]]*\]', 'analytics: [ "armed_intruder" ]', text)
        text = re.sub(r"preview_zones: 1", "preview_zones: 0", text)
        text = re.sub(r'output_dir: "[^"]*"', 'output_dir: "' + str(run_dir).replace("\\", "/") + '"', text)
    elif mode == "plates":
        # No counting line; events and snapshots go to this run's own folder.
        text, n = re.subn(r'analytics: \[[^\]]*\]', "analytics: [ ]", text)
        text = re.sub(r"preview_zones: 1", "preview_zones: 0", text)
        text = re.sub(r'output_dir: "[^"]*"', 'output_dir: "' + str(run_dir).replace("\\", "/") + '"', text)
    if mode == "vehicles":
        # Count cars, motorcycles, buses, trucks and bicycles instead of people.
        text, n = re.subn(r'classes: \[ "person" \][^\r\n]*',
                          'classes: [ "car", "motorcycle", "bus", "truck", "bicycle" ]', text)
        if n != 1:
            raise RuntimeError("could not find the counting line classes in config/video.yaml")
    if mode in ("count", "vehicles") and line in LINES:
        text, n = re.subn(r"points: \[[^\]]*\]   # vertical line[^\r\n]*", "points: " + LINES[line], text)
        if n != 1:
            raise RuntimeError("could not find the counting line in config/video.yaml")
    if swap:
        text = (text.replace('in_direction: "left"', 'in_direction: "TMP"')
                    .replace('in_direction: "right"', 'in_direction: "left"')
                    .replace('in_direction: "TMP"', 'in_direction: "right"'))
    path = WORK / ("run.yaml" if mode == "count" else f"run_{mode}.yaml")
    path.write_text(text, encoding="utf-8")
    return path


def watch(proc):
    """Reads the analyser's log lines and keeps the counts up to date."""
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").rstrip()
        with JOB.lock:
            if JOB.proc is not proc:
                continue
            m = RESULT_RE.search(line)
            c = CROWD_RE.search(line)
            if c:
                JOB.crowd.append(int(c.group(1)))
            elif m:
                JOB.n_in, JOB.n_out, JOB.result = int(m.group(1)), int(m.group(2)), True
            elif VEHICLE_RE.search(line):
                v = VEHICLE_RE.search(line)
                t = JOB.types.setdefault(v.group(2), {"in": 0, "out": 0})
                t["in" if v.group(1) == "IN" else "out"] += 1
                if v.group(1) == "IN":
                    JOB.n_in += 1
                else:
                    JOB.n_out += 1
            elif " person_in " in line and "EVENT" in line:
                JOB.n_in += 1
            elif " person_out " in line and "EVENT" in line:
                JOB.n_out += 1
            elif "running - " in line:
                JOB.state = "running"
            elif "video finished" in line:
                JOB.ended = True
            elif " ERROR " in line:
                JOB.message = line[19:] if len(line) > 19 else line
    proc.wait()
    with JOB.lock:
        if JOB.proc is not proc:
            return
        JOB.proc = None
        if JOB.state == "stopped":
            pass
        elif JOB.result and JOB.ended:
            JOB.state = "finished"
        elif proc.returncode != 0:
            JOB.state = "error"
            JOB.message = JOB.message or f"the analyser stopped with exit code {proc.returncode}"
        else:
            JOB.state = "stopped"


def stop_job():
    with JOB.lock:
        proc = JOB.proc
        if proc and proc.poll() is None:
            JOB.state = "stopped"
    if proc and proc.poll() is None:
        proc.kill()


def start_job(video_name, line, swap, mode="count", min_people=6, url=None):
    if url:
        url = live_url(url)
        video = None
    else:
        video = (UPLOADS / video_name).resolve()
        if video.parent != UPLOADS.resolve() or not video.is_file():
            raise ValueError("video not found - upload it again")
    if not EXE.is_file():
        raise RuntimeError("build-mingw\\cctv_edge.exe not found - build the project first")
    if mode == "plates" and not (ROOT / "models" / "plate_detector.onnx").is_file():
        raise RuntimeError("models/plate_detector.onnx not found")
    if mode == "weapons" and not (ROOT / "models" / "weapon.onnx").is_file():
        raise RuntimeError("models/weapon.onnx not found")
    if mode == "fire" and not (ROOT / "models" / "fire_smoke.onnx").is_file():
        raise RuntimeError("models/fire_smoke.onnx not found")
    stop_job()
    run_dir = None
    if mode in ("plates", "weapons", "fire", "crowd"):
        run_dir = WORK / time.strftime(mode + "-%Y%m%d-%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_config(line, swap, mode, run_dir, min_people, url)
    try:
        PREVIEW.unlink()
    except FileNotFoundError:
        pass
    cmd = [str(EXE), "--config", str(cfg), "--preview-file", str(PREVIEW)]
    if video:
        cmd[3:3] = ["--video", str(video)]
    # Face recognition is off for these runs; plate reading only in plates mode, with the
    # settings of config/plate.yaml (config files are not changed).
    off = WORK / "off.yaml"
    off.write_text("%YAML:1.0\n---\nenabled: 0\n", encoding="utf-8")
    env = dict(os.environ, CCTV_FACE_CONFIG=str(off))
    if mode != "plates":
        env["CCTV_PLATE_CONFIG"] = str(off)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    with JOB.lock:
        JOB.reset(url or video_name, mode, run_dir)
        JOB.proc = proc
    threading.Thread(target=watch, args=(proc,), daemon=True).start()


def safe_name(name):
    base = Path(name).name
    stem, ext = os.path.splitext(base)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "video"
    return f"{time.strftime('%Y%m%d-%H%M%S')}_{stem[:60]}{ext.lower()}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet: no line per request
        pass

    def allowed(self):
        """This PC always; other devices only with the access key (link once, then a cookie)."""
        if LAN_KEY is None or self.client_address[0] in ("127.0.0.1", "::1"):
            return True
        cookies = self.headers.get("Cookie", "")
        if any(c.strip() == f"pc_key={LAN_KEY}" for c in cookies.split(";")):
            return True
        u = urllib.parse.urlparse(self.path)
        if self.command == "GET" and urllib.parse.parse_qs(u.query).get("key", [""])[0] == LAN_KEY:
            self.send_response(302)  # remember the key, then show the page without it in the address
            self.send_header("Set-Cookie", f"pc_key={LAN_KEY}; Path=/; HttpOnly; SameSite=Strict")
            self.send_header("Location", u.path or "/")
            self.end_headers()
            return False
        body = b"<h2>Access key needed</h2><p>Open the link with ?key=... that is shown in the window on the laptop.</p>"
        self.send_response(403)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return False

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if not self.allowed():
            return
        path = urllib.parse.urlparse(self.path).path
        if path in PAGES:
            body = (WEB / PAGES[path]).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/status":
            self.send_json(JOB.snapshot())
        elif path.startswith("/snap/"):
            parts = path.split("/")
            if len(parts) != 4 or not re.fullmatch(r"(plates|weapons|fire|crowd)-\d{8}-\d{6}", parts[2]) or not re.fullmatch(r"[\w.-]+\.jpg", parts[3]):
                self.send_error(404)
                return
            try:
                body = (WORK / parts[2] / "snapshots" / parts[3]).read_bytes()
            except OSError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/frame.jpg":
            try:
                body = PREVIEW.read_bytes()
            except OSError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.allowed():
            return
        path = urllib.parse.urlparse(self.path).path
        try:
            if path == "/upload":
                name = urllib.parse.unquote(self.headers.get("X-Filename", "video.mp4"))
                if os.path.splitext(name)[1].lower() not in VIDEO_EXT:
                    return self.send_json({"error": "not a video file (mp4, avi, mkv, mov, ...)"}, 400)
                left = int(self.headers.get("Content-Length") or 0)
                if left <= 0:
                    return self.send_json({"error": "empty file"}, 400)
                UPLOADS.mkdir(exist_ok=True)
                stored = safe_name(name)
                with open(UPLOADS / stored, "wb") as f:
                    while left > 0:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                if left > 0:
                    (UPLOADS / stored).unlink(missing_ok=True)
                    return self.send_json({"error": "upload interrupted"}, 400)
                return self.send_json({"file": stored})
            if path == "/start":
                req = self.read_json()
                mode = req.get("mode") if req.get("mode") in ("plates", "weapons", "fire", "crowd", "vehicles") else "count"
                min_people = max(1, min(500, int(req.get("min_people") or 6)))
                start_job(str(req.get("file", "")), str(req.get("line", "vertical")), bool(req.get("swap")), mode, min_people,
                          str(req["url"]) if req.get("url") else None)
                return self.send_json({"ok": True})
            if path == "/stop":
                stop_job()
                return self.send_json({"ok": True})
            self.send_error(404)
        except (ValueError, RuntimeError, OSError) as e:
            self.send_json({"error": str(e)}, 400)


def lan_ips():
    """This PC's addresses on the local network (the one a phone on the same Wi-Fi can reach)."""
    ips = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as u:
            u.connect(("192.168.0.1", 9))  # no packet is sent; picks the outgoing interface
            ips.append(u.getsockname()[0])
    except OSError:
        pass
    for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
        ip = info[4][0]
        if ip not in ips and not ip.startswith(("127.", "169.254.")):
            ips.append(ip)
    return ips


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    try:
        server = ThreadingHTTPServer(("0.0.0.0" if LAN else "127.0.0.1", PORT), Handler)
    except OSError:
        print(f"Port {PORT} is busy - is the People Counter already running? Open http://127.0.0.1:{PORT}")
        sys.exit(1)
    url = f"http://127.0.0.1:{PORT}"
    print(f"People Counter running at {url}")
    print(f"Plate Reader running at   {url}/plates")
    print(f"Weapon Detector at        {url}/weapons")
    print(f"Fire & Smoke at           {url}/fire")
    print(f"Crowd Monitor at          {url}/crowd")
    start_page = ("/plates" if "--plates" in sys.argv else "/weapons" if "--weapons" in sys.argv else
                  "/fire" if "--fire" in sys.argv else "/crowd" if "--crowd" in sys.argv else "/")
    if LAN:
        print()
        print("PHONE: connect the phone to the same Wi-Fi, then open in its browser:")
        for ip in lan_ips():
            print(f"    http://{ip}:{PORT}{start_page}?key={LAN_KEY}")
        print("  (the key changes every time this window is started; if the page does not open,")
        print("   allow Python through the Windows firewall for private networks)")
        print()
    print("(close this window or press Ctrl+C to stop)")
    if "--no-browser" not in sys.argv:
        page = url + start_page
        threading.Timer(0.8, lambda: webbrowser.open(page)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_job()


if __name__ == "__main__":
    main()
