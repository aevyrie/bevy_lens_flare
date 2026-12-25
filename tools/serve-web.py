"""Serves target-web/site, with no caching, for trying the web build.

Usage: serve-web.py [port] [directory] [--lan]

Without --lan, serves http://127.0.0.1:<port>. With --lan, serves HTTPS on every interface, so
other machines on the network can open it: browsers only offer WebGPU to secure pages, which on
another machine means HTTPS. The certificate is self-signed (made once, under target-web/cert),
so browsers ask to accept it on first visit.
"""
import functools, http.server, os, ssl, subprocess, sys

http.server.SimpleHTTPRequestHandler.extensions_map.update({".wasm": "application/wasm", ".js": "text/javascript"})


class NoCache(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


args = [a for a in sys.argv[1:] if a != "--lan"]
lan = "--lan" in sys.argv
port = int(args[0]) if args else 8790
directory = args[1] if len(args) > 1 else "target-web/site"
server = http.server.ThreadingHTTPServer(
    ("0.0.0.0" if lan else "127.0.0.1", port), functools.partial(NoCache, directory=directory)
)
if lan:
    cert_dir = "target-web/cert"
    cert, key = f"{cert_dir}/cert.pem", f"{cert_dir}/key.pem"
    if not os.path.exists(cert):
        os.makedirs(cert_dir, exist_ok=True)
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
             "-subj", "/CN=lens flare demo", "-keyout", key, "-out", cert],
            check=True, capture_output=True,
        )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    # Each connection's thread does its own handshake, so a stalled one doesn't block the rest.
    server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
server.serve_forever()
