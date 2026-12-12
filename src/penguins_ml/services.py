"""Start and stop the project's local model APIs."""

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from penguins_ml.artifacts import DEFAULT_ARTIFACT_DIR
from penguins_ml.serve import DEFAULT_PORTS

STATE_PATH = DEFAULT_ARTIFACT_DIR / ".services.json"
LOG_DIR = DEFAULT_ARTIFACT_DIR / "service_logs"
STARTUP_TIMEOUT_SECONDS = 30
STOP_TIMEOUT_SECONDS = 5
POLL_INTERVAL_SECONDS = 0.25


@dataclass(frozen=True)
class ServiceProcess:
    model: str
    port: int
    pid: int
    log_path: str


def _require_posix_process_tools() -> str:
    if os.name != "posix":
        raise RuntimeError("Managed services require a POSIX operating system.")
    ps_executable = shutil.which("ps")
    if ps_executable is None:
        raise RuntimeError("The 'ps' command is required to manage services.")
    return ps_executable


def _read_state() -> list[ServiceProcess]:
    if not STATE_PATH.exists():
        return []

    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read service state: {STATE_PATH}") from error

    if not isinstance(data, list):
        raise RuntimeError(f"Invalid service state in {STATE_PATH}.")

    records: list[ServiceProcess] = []
    seen_models: set[str] = set()
    seen_pids: set[int] = set()
    for item in data:
        if not isinstance(item, dict):
            raise RuntimeError(f"Invalid service record in {STATE_PATH}.")
        model = item.get("model")
        port = item.get("port")
        pid = item.get("pid")
        log_path = item.get("log_path")
        if (
            not isinstance(model, str)
            or model not in DEFAULT_PORTS
            or port != DEFAULT_PORTS[model]
            or isinstance(pid, bool)
            or not isinstance(pid, int)
            or pid <= 0
            or not isinstance(log_path, str)
            or model in seen_models
            or pid in seen_pids
        ):
            raise RuntimeError(f"Invalid service record in {STATE_PATH}.")
        records.append(ServiceProcess(model, port, pid, log_path))
        seen_models.add(model)
        seen_pids.add(pid)
    return records


def _write_state(records: list[ServiceProcess]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = STATE_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps([asdict(record) for record in records], indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, STATE_PATH)


def _remove_state() -> None:
    STATE_PATH.unlink(missing_ok=True)


def _process_matches(
    record: ServiceProcess,
    ps_executable: str,
) -> bool:
    result = subprocess.run(
        [ps_executable, "-p", str(record.pid), "-o", "args="],
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode != 0:
        return False

    try:
        command = shlex.split(result.stdout)
    except ValueError:
        return False

    expected_arguments = [
        "-m",
        "penguins_ml.serve",
        "--model",
        record.model,
    ]
    return any(
        command[index : index + len(expected_arguments)] == expected_arguments
        for index in range(len(command) - len(expected_arguments) + 1)
    )


def _wait_until_ready(
    record: ServiceProcess,
    ps_executable: str,
    process: subprocess.Popen[bytes] | None = None,
) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    health_url = f"http://127.0.0.1:{record.port}/health"

    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"The {record.model} service exited during startup. "
                f"Check its log: {record.log_path}"
            )
        if process is None and not _process_matches(record, ps_executable):
            raise RuntimeError(
                f"The {record.model} service is no longer running "
                f"(PID {record.pid})."
            )

        try:
            with urlopen(health_url, timeout=1) as response:
                payload = json.loads(response.read())
                if (
                    response.status != 200
                    or not isinstance(payload, dict)
                    or payload.get("status") != "ok"
                    or payload.get("model") != record.model
                ):
                    raise RuntimeError(
                        f"Unexpected health response from {record.model}: "
                        f"{payload}"
                    )
                return
        except (OSError, URLError, json.JSONDecodeError):
            time.sleep(POLL_INTERVAL_SECONDS)

    raise TimeoutError(
        f"The {record.model} service did not become ready at {health_url} "
        f"within {STARTUP_TIMEOUT_SECONDS} seconds. "
        f"Check its log: {record.log_path}"
    )


def _stop_started_processes(
    processes: list[subprocess.Popen[bytes]],
) -> None:
    for process in reversed(processes):
        if process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass

    for process in reversed(processes):
        try:
            process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start_services() -> None:
    """Start all APIs in the background and wait for their health checks."""
    ps_executable = _require_posix_process_tools()
    existing_records = _read_state()
    if existing_records:
        active_records = [
            record
            for record in existing_records
            if _process_matches(record, ps_executable)
        ]
        if active_records:
            if {record.model for record in active_records} != set(DEFAULT_PORTS):
                raise RuntimeError(
                    "Some managed services are already running. "
                    "Run 'python -m penguins_ml.services stop' before starting again."
                )
            for record in active_records:
                _wait_until_ready(record, ps_executable)
            print("All model services are already running.")
            return
        _remove_state()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    records: list[ServiceProcess] = []
    processes: list[subprocess.Popen[bytes]] = []
    startup_complete = False
    try:
        for model, port in DEFAULT_PORTS.items():
            log_path = LOG_DIR / f"{model}.log"
            with log_path.open("w", encoding="utf-8") as log_file:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "penguins_ml.serve",
                        "--model",
                        model,
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            record = ServiceProcess(
                model=model,
                port=port,
                pid=process.pid,
                log_path=str(log_path),
            )
            records.append(record)
            processes.append(process)
            _write_state(records)
            _wait_until_ready(record, ps_executable, process)

        startup_complete = True
    finally:
        if not startup_complete:
            _stop_started_processes(processes)
            _remove_state()

    for record in records:
        print(
            f"Started {record.model} at http://127.0.0.1:{record.port} "
            f"(log: {record.log_path})"
        )


def stop_services() -> None:
    """Stop only the model service processes recorded by this project."""
    records = _read_state()
    if not records:
        print("No managed model services are running.")
        return

    ps_executable = _require_posix_process_tools()
    active_records = [
        record for record in records if _process_matches(record, ps_executable)
    ]
    inactive_records = [
        record for record in records if record not in active_records
    ]
    for record in inactive_records:
        print(
            f"Not signalling PID {record.pid} for {record.model}: "
            "it is not the recorded service process."
        )

    for record in active_records:
        try:
            os.kill(record.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + STOP_TIMEOUT_SECONDS
    remaining = active_records
    while remaining and time.monotonic() < deadline:
        remaining = [
            record
            for record in remaining
            if _process_matches(record, ps_executable)
        ]
        if remaining:
            time.sleep(POLL_INTERVAL_SECONDS)

    for record in remaining:
        if _process_matches(record, ps_executable):
            try:
                os.kill(record.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    force_stop_deadline = time.monotonic() + STOP_TIMEOUT_SECONDS
    while remaining and time.monotonic() < force_stop_deadline:
        remaining = [
            record
            for record in remaining
            if _process_matches(record, ps_executable)
        ]
        if remaining:
            time.sleep(POLL_INTERVAL_SECONDS)

    if remaining:
        raise RuntimeError(
            "Could not stop all services; service state was kept at "
            f"{STATE_PATH}."
        )

    _remove_state()
    for record in active_records:
        print(f"Stopped {record.model} (PID {record.pid}).")
    if not active_records:
        print("Removed stale service state; no managed services were running.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("start", help="Start all four model APIs")
    subparsers.add_parser("stop", help="Stop the model APIs started by this tool")
    arguments = parser.parse_args()

    if arguments.command == "start":
        start_services()
    else:
        stop_services()


if __name__ == "__main__":
    main()
