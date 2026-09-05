"""Developer-only subprocess endpoint for match_verified.py.

One fresh process serves one side of one game. Stdout is reserved before
redirecting fd 1 to stderr, so agent prints cannot corrupt the protocol.
"""
import importlib.util
import json
import os
import sys
import traceback


def main():
    protocol = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    path = os.path.abspath(sys.argv[1])
    sys.path.insert(0, os.path.dirname(path))

    def send(message):
        protocol.write(json.dumps(message) + "\n")
        protocol.flush()

    try:
        spec = importlib.util.spec_from_file_location("agent", path)
        agent = importlib.util.module_from_spec(spec)
        sys.modules["agent"] = agent
        spec.loader.exec_module(agent)
        if not callable(getattr(agent, "get_move", None)):
            raise TypeError("agent has no callable get_move")
        send({"ready": True})
    except BaseException:
        send({"error": traceback.format_exc()})
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            move = agent.get_move(request["fen"], request["time_left_ms"])
            if not isinstance(move, str):
                send({"malformed": "get_move must return a string"})
            else:
                send({"move": move})
        except BaseException:
            send({"error": traceback.format_exc()})


if __name__ == "__main__":
    main()
