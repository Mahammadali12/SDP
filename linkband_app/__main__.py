import argparse

import uvicorn

p = argparse.ArgumentParser(prog="linkband_app", description="Link Band live dashboard")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=8000)
args = p.parse_args()
print(f"Dashboard: http://{args.host}:{args.port}")
uvicorn.run("linkband_app.server:app", host=args.host, port=args.port, log_level="warning")
