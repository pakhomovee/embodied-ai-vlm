"""Explore or export runs, study folders and standalone evaluation reports."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .artifacts import load_progress, portable
from .export import archive
from .preview import preview


ASSETS = Path(__file__).with_name("assets")
# A live process keeps its Python reader until restart. Keep the matching browser
# code too, even if a checkout update replaces the files during a long study.
PAGE = ((ASSETS / "progress.html").read_text(encoding="utf-8")
        .replace("/* DASHBOARD_CSS */", (ASSETS / "progress.css").read_text(encoding="utf-8"))
        .replace("/* RESULTS_JS */", (ASSETS / "results.js").read_text(encoding="utf-8"))
        .replace("/* DASHBOARD_JS */", (ASSETS / "progress.js").read_text(encoding="utf-8")))


def render(data, live=False):
    # Escape '<' so a value containing '</script>' remains inside the JSON block.
    public = portable(data)
    inline = json.dumps(public, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return (PAGE.replace("DASHBOARD_MODE", "live" if live else "snapshot", 1)
            .replace("<!-- STUDY_PREVIEW -->", preview(public), 1)
            .replace(">DASHBOARD_DATA</script>", ">" + inline + "</script>", 1))


def write_snapshot(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(content.encode("utf-8") if isinstance(content, str) else content)
            file.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def serve(directories, port):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in {"/", "/data.json", "/results.zip"}:
                self.send_error(404)
                return
            data = load_progress(directories)
            if self.path == "/":
                payload, content_type = render(data, live=True).encode(), "text/html; charset=utf-8"
            elif self.path == "/results.zip":
                payload, content_type = archive(portable(data), render(data)), "application/zip"
            else:
                payload, content_type = json.dumps(portable(data), allow_nan=False).encode(), "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            if self.path == "/results.zip":
                self.send_header("Content-Disposition", 'attachment; filename="so101-results.zip"')
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler) as server:
        print(f"Training progress at http://127.0.0.1:{server.server_port}", flush=True)
        for directory in directories:
            print(f"Watching {directory}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+",
                        help="Study roots, run directories, evaluator JSON, results.json or exported ZIPs")
    parser.add_argument("--export", type=Path, metavar="RESULTS.zip", help="Save standalone HTML, CSVs and JSON")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, help="HTML snapshot (default runs/training-progress.html)")
    destination.add_argument("--serve", type=int, metavar="PORT", help="Serve a live dashboard on loopback")
    args = parser.parse_args(argv)
    directories = list(dict.fromkeys(path.resolve() for path in args.runs))
    if args.serve is not None:
        if args.export:
            parser.error("Use the live viewer's ZIP download or run --export separately")
        if not 0 <= args.serve <= 65535:
            parser.error("--serve requires a port in 0–65535")
        serve(directories, args.serve)
    else:
        output = args.output or (None if args.export else Path("runs/training-progress.html"))
        if output and output.suffix.lower() != ".html":
            parser.error("--output requires an .html filename")
        if args.export and args.export.suffix.lower() != ".zip":
            parser.error("--export requires a .zip filename")
        data = load_progress(directories)
        if args.export and not any(data[k] for k in ("runs", "standalone", "offline", "replays", "checks")):
            parser.error("No results to export. " + (" ".join(data["warnings"]) or
                         "Check the input directories or wait for the first report."))
        html = render(data)
        if output:
            write_snapshot(output, html)
            print(output.resolve())
        if args.export:
            write_snapshot(args.export, archive(portable(data), html))
            print(args.export.resolve())
