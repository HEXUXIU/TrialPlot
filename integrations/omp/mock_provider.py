"""A loopback-only OpenAI-chat SSE fixture. No live model or credentials."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json


class Fixture(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert payload["model"] == "fixture-model" and not payload.get("tools")
        print("received_goal=", "train a digits classifier" in json.dumps(payload["messages"]).lower(), flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        def emit(delta, reason):
            body = {"id":"fixture","object":"chat.completion.chunk","created":1,
                    "model":"fixture-model","choices":[{"index":0,"delta":delta,"finish_reason":reason}]}
            self.wfile.write(("data: "+json.dumps(body)+"\n\n").encode())
        emit({"role":"assistant","content":'{"dataset":"digits","strategy":"entropy"}'}, None)
        emit({}, "stop")
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("port", type=int)
    HTTPServer(("127.0.0.1", p.parse_args().port), Fixture).serve_forever()
