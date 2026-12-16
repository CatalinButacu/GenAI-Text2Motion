import socket
import subprocess
import sys
import threading

import pytest

from text2motion.app.service.client import await_motion_server
from text2motion.app.service.handlers import MotionInferenceServer
from text2motion.app.service.protocol import MotionStreamProtocol, ServiceAddress
from text2motion.studio.session.model_registry import StudioModelEntry, loadable_entries


class LoadedStub:
    checkpoint = "loaded.pt"

    def hello(self) -> dict:
        return {"type": "hello", "ckpt": self.checkpoint, "backbone": "mamba"}


def failing_loader(request: dict):
    raise AssertionError("the loader must not run when a release file is missing")


def test_a_load_with_a_missing_file_keeps_the_loaded_model(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("x", encoding="utf-8")
    server_side, client_side = socket.socketpair()
    pipeline = LoadedStub()
    server = MotionInferenceServer(pipeline, failing_loader, policy={})  # type: ignore[arg-type]
    thread = threading.Thread(
        target=server.serve_client, args=(server_side, server_side.makefile("rwb")), daemon=True
    )
    thread.start()
    client_side.settimeout(5)
    io = client_side.makefile("rwb")
    MotionStreamProtocol.recv_json(io)
    missing = str(tmp_path / "gone.pt")
    request = {"cmd": "load", "config": str(config), "ckpt": missing}
    MotionStreamProtocol.send_json(io, request | {"tokenizer_ckpt": missing, "backbone": "mamba"})
    reply = MotionStreamProtocol.recv_json(io)
    MotionStreamProtocol.send_json(io, {"cmd": "shutdown"})
    MotionStreamProtocol.recv_json(io)
    thread.join(timeout=5)
    client_side.close()

    assert reply["type"] == "error"
    assert "gone.pt" in reply["message"]
    assert server.pipeline is pipeline


def test_the_registry_leaves_out_entries_whose_files_are_missing(tmp_path):
    present = tmp_path / "present.pt"
    present.write_bytes(b"x")
    good = StudioModelEntry("mamba", "v1", str(present), str(present), str(present), "mamba")
    bad = StudioModelEntry(
        "mamba", "v0", str(present), str(tmp_path / "gone.pt"), str(present), "mamba"
    )

    assert loadable_entries([bad, good]) == [good]


def test_the_spawn_wait_stops_when_the_service_process_exits():
    process = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    process.wait(timeout=30)
    free = socket.create_server(("127.0.0.1", 0))
    port = free.getsockname()[1]
    free.close()

    with pytest.raises(RuntimeError, match="exited with code 3"):
        await_motion_server(ServiceAddress("127.0.0.1", port), 60, "service.log", process)
