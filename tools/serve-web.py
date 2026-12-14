"""Serves target-web/site on localhost, with no caching, for trying the web build."""
import functools, http.server, sys

http.server.SimpleHTTPRequestHandler.extensions_map.update({".wasm": "application/wasm", ".js": "text/javascript"})


class NoCache(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8790
directory = sys.argv[2] if len(sys.argv) > 2 else "target-web/site"
http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(NoCache, directory=directory)).serve_forever()
