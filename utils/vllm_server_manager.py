"""
Context manager for vLLM OpenAI-compatible server lifecycle (Phase 2).

Starts the server as a subprocess, waits for the /health endpoint,
and ensures clean shutdown on exit — even if the calling code raises.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
import urllib.error
import urllib.request
from typing import List, Optional


class VLLMServerManager:
    """
    Manages a vLLM server subprocess for Phase 2 (agentic RAG).

    Usage::

        with VLLMServerManager(
            model_id="zai-org/GLM-5.3-Flash",
            tensor_parallel_size=1,
            data_parallel_size=8,
            data_parallel_size_local=4,
            enable_expert_parallel=True,
            all2all_backend="deepep_low_latency",
            data_parallel_backend="ray",
            ...
        ) as srv:
            # srv.url  →  "http://localhost:8000/v1"
            ...
        # server is automatically stopped
    """

    def __init__(
        self,
        model_id: str,
        port: int = 8000,
        api_key: str = "ai4all",
        tensor_parallel_size: int = 1,
        data_parallel_size: Optional[int] = None,
        data_parallel_size_local: Optional[int] = None,
        enable_expert_parallel: bool = False,
        all2all_backend: Optional[str] = None,
        data_parallel_backend: Optional[str] = None,
        gpu_memory_utilization: float = 0.92,
        max_model_len: int = 131072,
        dtype: str = "auto",
        host: str = "0.0.0.0",
        trust_remote_code: bool = True,
        enable_prefix_caching: bool = True,
        enforce_eager: bool = False,
        moe_backend: Optional[str] = None,
        attention_backend: Optional[str] = None,
        api_server_count: Optional[int] = 1,
        extra_args: Optional[List[str]] = None,
        health_timeout: int = 600,
        health_poll_interval: int = 10,
        served_model_name: Optional[str] = None,
        log_dir: Optional[str] = None,
        profile_imports: bool = False,
    ):
        self.model_id = model_id
        self.served_model_name = served_model_name or model_id
        self.port = port
        self.api_key = api_key
        self.tensor_parallel_size = tensor_parallel_size
        self.data_parallel_size = data_parallel_size
        self.data_parallel_size_local = data_parallel_size_local
        self.enable_expert_parallel = enable_expert_parallel
        self.all2all_backend = all2all_backend
        self.data_parallel_backend = data_parallel_backend
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.dtype = dtype
        self.host = host
        self.trust_remote_code = trust_remote_code
        self.enable_prefix_caching = enable_prefix_caching
        self.enforce_eager = enforce_eager
        self.moe_backend = moe_backend
        self.attention_backend = attention_backend
        self.api_server_count = api_server_count
        self.extra_args = extra_args or []
        self.health_timeout = health_timeout
        self.health_poll_interval = health_poll_interval
        self.profile_imports = profile_imports
        self.log_dir = Path(log_dir or f"logs/vllm-{os.environ.get('SLURM_JOB_ID', os.getpid())}-{port}")
        self.stdout_path = self.log_dir / "server.out"
        self.stderr_path = self.log_dir / "server.err"

        self._process: Optional[subprocess.Popen] = None
        self.url = f"http://localhost:{port}/v1"

    # ------------------------------------------------------------------
    # Command building
    # ------------------------------------------------------------------

    def _build_command(self) -> list:
        """Build the ``vllm serve`` command."""
        cmd = [
            sys.executable,
            *(["-X", "importtime"] if self.profile_imports else []),
            "-m", "vllm.entrypoints.cli.main", "serve",
            self.model_id,
            "--served-model-name", self.served_model_name,
            "--port", str(self.port),
            "--api-key", self.api_key,
            "--host", self.host,
            "--tensor-parallel-size", str(self.tensor_parallel_size),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--max-model-len", str(self.max_model_len),
            "--dtype", self.dtype,
        ]
        if self.data_parallel_size is not None:
            cmd.extend(["--data-parallel-size", str(self.data_parallel_size)])
        if self.data_parallel_size_local is not None:
            cmd.extend(["--data-parallel-size-local", str(self.data_parallel_size_local)])
        if self.enable_expert_parallel:
            cmd.append("--enable-expert-parallel")
        if self.all2all_backend:
            cmd.extend(["--all2all-backend", str(self.all2all_backend)])
        if self.data_parallel_backend:
            cmd.extend(["--data-parallel-backend", str(self.data_parallel_backend)])
        if self.trust_remote_code:
            cmd.append("--trust-remote-code")
        if self.enable_prefix_caching:
            cmd.append("--enable-prefix-caching")
        if self.enforce_eager:
            cmd.append("--enforce-eager")
        if self.moe_backend:
            cmd.extend(["--moe-backend", str(self.moe_backend)])
        if self.attention_backend and "--attention-backend" not in self.extra_args:
            cmd.extend(["--attention-backend", str(self.attention_backend)])
        if self.api_server_count is not None and "--api-server-count" not in self.extra_args and "-asc" not in self.extra_args:
            cmd.extend(["--api-server-count", str(self.api_server_count)])
            
        cmd.append("--disable-custom-all-reduce")
        cmd.extend(self.extra_args)
        return cmd

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the vLLM server subprocess."""
        if self.all2all_backend and "deepep" in self.all2all_backend:
            # DeepEP kernels require EP ranks to be placed with strict packing across nodes in Ray
            os.environ.setdefault("VLLM_RAY_DP_PACK_STRATEGY", "strict")

        cmd = self._build_command()
        print(f"Starting vLLM server: {self.model_id} on port {self.port}")
        print(f"  Command: {' '.join(cmd[:12])} ...")

        # Unread PIPEs eventually fill and block the API server in a log write.
        # Files remain available after shutdown and do not require a drain thread.
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self.stdout_path.open("ab") as stdout, self.stderr_path.open("ab") as stderr:
            self._process = subprocess.Popen(
                cmd, stdout=stdout, stderr=stderr, start_new_session=True,
            )
        print(f"  PID: {self._process.pid}")
        print(f"  Server logs: {self.log_dir}")

    def wait_for_health(self) -> None:
        """Block until the ``/health`` endpoint returns HTTP 200."""
        health_url = f"http://localhost:{self.port}/health"
        print(
            f"Waiting for vLLM server health "
            f"(timeout={self.health_timeout}s) ..."
        )

        start = time.time()
        while time.time() - start < self.health_timeout:
            # Check if the process died
            if self._process.poll() is not None:
                stderr = ""
                if self.stderr_path.exists():
                    with self.stderr_path.open("rb") as log:
                        log.seek(max(0, log.seek(0, 2) - 2000))
                        stderr = log.read().decode(errors="replace")
                raise RuntimeError(
                    f"vLLM server exited unexpectedly "
                    f"(code {self._process.returncode}).\n"
                    f"stderr (last 2000 chars):\n{stderr[-2000:]}"
                )

            # Check stderr and stdout logs for fatal worker/actor crash markers
            fatal_markers = (
                b"RuntimeError: Worker failed with error",
                b"Exception raised in creation task: The actor died",
                b"RayWorkerMonitor: unexpected error",
                b"RayTaskError",
                b"ActorDiedError",
                b"torch.cuda.OutOfMemoryError",
            )
            for log_path in (self.stderr_path, self.stdout_path):
                if log_path.exists():
                    try:
                        with log_path.open("rb") as f_log:
                            f_log.seek(max(0, f_log.seek(0, 2) - 16384))
                            chunk = f_log.read()
                            for marker in fatal_markers:
                                if marker in chunk:
                                    time.sleep(2)
                                    tail_err = ""
                                    try:
                                        f_log.seek(max(0, f_log.seek(0, 2) - 4000))
                                        tail_err = f_log.read().decode(errors="replace")
                                    except Exception:
                                        pass
                                    self.stop()
                                    raise RuntimeError(
                                        f"vLLM server worker/actor crashed during startup "
                                        f"(detected '{marker.decode()}' in {log_path.name}).\n"
                                        f"Log tail:\n{tail_err[-3000:]}"
                                    )
                    except (OSError, RuntimeError) as e:
                        if isinstance(e, RuntimeError):
                            raise

            try:
                req = urllib.request.Request(health_url)
                with urllib.request.urlopen(req, timeout=5) as resp:
                    if resp.status == 200:
                        elapsed = time.time() - start
                        print(
                            f">>> vLLM server healthy! "
                            f"(took {elapsed:.0f}s) <<<"
                        )
                        return
            except (urllib.error.URLError, ConnectionError, OSError):
                pass

            elapsed = int(time.time() - start)
            print(
                f"  [{elapsed}s/{self.health_timeout}s] Not ready yet..."
            )
            time.sleep(self.health_poll_interval)

        # Timed out
        self.stop()
        raise TimeoutError(
            f"vLLM server not healthy after {self.health_timeout}s. "
            f"Inspect {self.stdout_path} and {self.stderr_path} for startup progress."
        )

    def stop(self) -> None:
        """Stop the vLLM server subprocess (kills entire process group).

        Uses psutil to recursively track and kill all children (Ray/multiprocessing
        workers). It waits for ALL processes to die, ensuring that stubborn child
        workers don't outlive the parent and hold onto GPU memory.
        """
        if self._process is None:
            return

        if self._process.poll() is None:
            print(f"Stopping vLLM server (PID {self._process.pid}) ...")
            
            procs = []
            try:
                import psutil
                parent = psutil.Process(self._process.pid)
                procs = parent.children(recursive=True)
                procs.append(parent)
            except (ImportError, psutil.NoSuchProcess):
                pass

            if procs:
                import psutil
                # 1. Graceful SIGTERM
                for p in procs:
                    try:
                        p.send_signal(signal.SIGTERM)
                    except psutil.NoSuchProcess:
                        pass
                
                # Wait for ALL processes (parent + children) to die
                gone, alive = psutil.wait_procs(procs, timeout=10)
                
                # 2. Forceful SIGKILL to any survivors
                if alive:
                    print(f"vLLM server didn't stop cleanly ({len(alive)} processes hanging). Sending SIGKILL...")
                    for p in alive:
                        try:
                            p.send_signal(signal.SIGKILL)
                        except psutil.NoSuchProcess:
                            pass
                    psutil.wait_procs(alive, timeout=5)
            else:
                # Fallback if psutil fails/missing
                try:
                    pgid = os.getpgid(self._process.pid)
                    os.killpg(pgid, signal.SIGTERM)
                    self._process.wait(timeout=30)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                        self._process.wait(timeout=10)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        pass

            print("vLLM server stopped.")

        self._process = None

        # Give the CUDA driver time to reclaim GPU memory from the killed
        # worker processes.  Without this, the next phase may see stale
        # GPU allocations and fail with OOM.
        print("Waiting 15s for GPU memory reclaim after server shutdown ...")
        time.sleep(15)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        self.start()
        try:
            self.wait_for_health()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False
