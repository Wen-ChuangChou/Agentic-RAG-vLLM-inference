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

# Valid values for ``--all2all-backend`` (vllm.config.parallel.All2AllBackend).
# Kept as a local copy so a typo in a recipe fails fast with an actionable
# message instead of deep inside vLLM's argument validation.
ALL2ALL_BACKENDS = frozenset({
    "naive",
    "pplx",
    "deepep_high_throughput",
    "deepep_low_latency",
    "deepep_v2",
    "mori_high_throughput",
    "mori_low_latency",
    "nixl_ep",
    "allgather_reducescatter",
    "flashinfer_all2allv",
    "flashinfer_nvlink_two_sided",
    "flashinfer_nvlink_one_sided",
})

# All2All backends that require expert parallelism to be enabled.
_DEEPEP_BACKENDS = frozenset(
    {"deepep_high_throughput", "deepep_low_latency", "deepep_v2"})


class VLLMServerManager:
    """
    Manages a vLLM server subprocess for Phase 2 (agentic RAG).

    Usage::

        with VLLMServerManager(model_id="zai-org/GLM-4.7-Flash", ...) as srv:
            # srv.url  →  "http://localhost:8000/v1"
            ...
        # server is automatically stopped
    """

    def __init__(
        self,
        model_id: str,
        port: int = 8000,
        api_key: str = "ai4all",
        tensor_parallel_size: int = 2,
        gpu_memory_utilization: float = 0.92,
        max_model_len: int = 131072,
        dtype: str = "auto",
        host: str = "0.0.0.0",
        trust_remote_code: bool = True,
        enable_prefix_caching: bool = True,
        disable_custom_all_reduce: bool = True,
        data_parallel_size: int = 1,
        data_parallel_size_local: Optional[int] = None,
        data_parallel_start_rank: Optional[int] = None,
        data_parallel_rank: Optional[int] = None,
        data_parallel_address: Optional[str] = None,
        data_parallel_rpc_port: Optional[int] = None,
        data_parallel_backend: str = "mp",
        data_parallel_hybrid_lb: bool = False,
        data_parallel_external_lb: bool = False,
        enable_expert_parallel: bool = False,
        all2all_backend: Optional[str] = None,
        headless: bool = False,
        nnodes: int = 1,
        node_rank: int = 0,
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
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.dtype = dtype
        self.host = host
        self.trust_remote_code = trust_remote_code
        self.enable_prefix_caching = enable_prefix_caching
        self.disable_custom_all_reduce = disable_custom_all_reduce
        self.data_parallel_size = data_parallel_size
        self.data_parallel_size_local = data_parallel_size_local
        self.data_parallel_start_rank = data_parallel_start_rank
        self.data_parallel_rank = data_parallel_rank
        self.data_parallel_address = data_parallel_address
        self.data_parallel_rpc_port = data_parallel_rpc_port
        self.data_parallel_backend = data_parallel_backend
        self.data_parallel_hybrid_lb = data_parallel_hybrid_lb
        self.data_parallel_external_lb = data_parallel_external_lb
        self.enable_expert_parallel = enable_expert_parallel
        self.all2all_backend = all2all_backend
        self.headless = headless
        self.nnodes = nnodes
        self.node_rank = node_rank
        self.extra_args = extra_args or []
        self.health_timeout = health_timeout
        self.health_poll_interval = health_poll_interval
        self.profile_imports = profile_imports
        self.log_dir = Path(log_dir or f"logs/vllm-{os.environ.get('SLURM_JOB_ID', os.getpid())}-{port}")
        self.stdout_path = self.log_dir / "server.out"
        self.stderr_path = self.log_dir / "server.err"

        self._process: Optional[subprocess.Popen] = None
        self.url = f"http://localhost:{port}/v1"

        self._apply_environment_overrides()
        self._validate()

    def _apply_environment_overrides(self) -> None:
        """Let a multi-node launcher supply placement via environment.

        In a SLURM multi-node job every node runs its own vLLM process, but the
        recipe is shared. These env vars let the launcher differentiate nodes
        without duplicating the recipe per node:

        * ``VLLM_NODE_RANK``    — zero-based index of this node (defaults to
          ``SLURM_NODEID`` when present).
        * ``VLLM_NNODES``       — total node count.
        * ``VLLM_HEADLESS``     — force headless mode (set ``1``/``true``).
        * ``VLLM_DP_ADDRESS``   — DP master address (head node IP).
        * ``VLLM_DP_RPC_PORT``  — DP RPC port, identical on every node.
        * ``VLLM_DP_START_RANK``— starting DP rank for this node.
        """
        env_node_rank = os.environ.get("VLLM_NODE_RANK")
        if env_node_rank is None and "SLURM_NODEID" in os.environ:
            env_node_rank = os.environ["SLURM_NODEID"]
        if env_node_rank is not None:
            self.node_rank = int(env_node_rank)

        env_nnodes = os.environ.get("VLLM_NNODES", os.environ.get("SLURM_NNODES"))
        if env_nnodes is not None:
            self.nnodes = int(env_nnodes)

        if os.environ.get("VLLM_HEADLESS", "").lower() in ("1", "true", "yes"):
            self.headless = True

        if os.environ.get("VLLM_DP_ADDRESS"):
            self.data_parallel_address = os.environ["VLLM_DP_ADDRESS"]
        if os.environ.get("VLLM_DP_RPC_PORT"):
            self.data_parallel_rpc_port = int(os.environ["VLLM_DP_RPC_PORT"])
        if os.environ.get("VLLM_DP_START_RANK"):
            self.data_parallel_start_rank = int(os.environ["VLLM_DP_START_RANK"])

        # In multi-node internal-LB mode every non-head node must run headless,
        # and only the head node serves HTTP. Deriving this here keeps the
        # topology consistent even if the recipe forgets to set it.
        if (self.nnodes > 1 and self.data_parallel_size > 1
                and not self.data_parallel_external_lb
                and not self.data_parallel_hybrid_lb
                and self.node_rank > 0):
            self.headless = True

        if (self.headless and self.data_parallel_start_rank is None
                and self.nnodes > 1 and self.data_parallel_size_local):
            self.data_parallel_start_rank = (self.node_rank *
                                             self.data_parallel_size_local)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @property
    def world_size(self) -> int:
        """Total number of GPU workers across all nodes."""
        return self.tensor_parallel_size * self.data_parallel_size

    @property
    def local_world_size(self) -> int:
        """Number of GPU workers this node is expected to host."""
        if self.data_parallel_size_local is not None:
            return self.tensor_parallel_size * self.data_parallel_size_local
        return self.world_size

    def is_running(self) -> bool:
        """True while the server subprocess is alive."""
        return self._process is not None and self._process.poll() is None

    @property
    def exit_code(self) -> Optional[int]:
        """Return code of the server subprocess, or ``None`` if still running.

        Note: the code is ``0`` both for a clean, never-polled process and for
        a successful exit, so pair this with :meth:`is_running`.
        """
        if self._process is None:
            return None
        code = self._process.poll()
        return None if code is None else code

    def _validate(self) -> None:
        """Fail fast on configurations vLLM would reject (or silently misuse).

        These mirror the checks in ``EngineArgs._validate_parsed_serve_args``
        / ``create_engine_config``, so a bad recipe is caught before a costly
        model load rather than after minutes of startup.
        """
        if self.all2all_backend is not None:
            if self.all2all_backend not in ALL2ALL_BACKENDS:
                raise ValueError(
                    f"Unknown all2all_backend {self.all2all_backend!r}. "
                    f"Valid values: {sorted(ALL2ALL_BACKENDS)}")
            if (self.all2all_backend in _DEEPEP_BACKENDS
                    and not self.enable_expert_parallel):
                raise ValueError(
                    f"all2all_backend={self.all2all_backend!r} requires "
                    "enable_expert_parallel=True.")

        if self.data_parallel_backend not in ("mp", "ray"):
            raise ValueError(
                "data_parallel_backend must be 'mp' or 'ray', got "
                f"{self.data_parallel_backend!r}.")

        if self.nnodes > 1 and self.data_parallel_backend != "mp":
            raise ValueError(
                f"nnodes={self.nnodes} requires data_parallel_backend='mp' "
                f"(got {self.data_parallel_backend!r}).")
        if not 0 <= self.node_rank < max(self.nnodes, 1):
            raise ValueError(
                f"node_rank must be in [0, {self.nnodes - 1}], got "
                f"{self.node_rank}.")

        if self.data_parallel_hybrid_lb and self.data_parallel_external_lb:
            raise ValueError(
                "--data-parallel-hybrid-lb and --data-parallel-external-lb "
                "cannot be enabled together.")
        if self.headless and self.data_parallel_hybrid_lb:
            raise ValueError(
                "--data-parallel-hybrid-lb is not applicable in headless mode.")
        if self.headless and not self.data_parallel_size_local:
            raise ValueError(
                "headless mode requires data_parallel_size_local > 0.")

        if self.data_parallel_size > 1 and self.nnodes > 1:
            if self.world_size % self.nnodes != 0:
                raise ValueError(
                    f"nnodes={self.nnodes} must evenly divide the world size "
                    f"(tensor_parallel_size={self.tensor_parallel_size} x "
                    f"data_parallel_size={self.data_parallel_size} = "
                    f"{self.world_size}).")
            if (self.data_parallel_backend == "mp"
                    and not self.data_parallel_address):
                raise ValueError(
                    "Multi-node data-parallel serving with the 'mp' backend "
                    "requires an explicit data_parallel_address (the head "
                    "node IP); vLLM otherwise defaults to 127.0.0.1 and the "
                    "nodes cannot form a DP group. Set "
                    "VLLM_DP_ADDRESS / server.data_parallel_address.")

    # ------------------------------------------------------------------
    # Command building
    # ------------------------------------------------------------------

    def _build_command(self) -> list:
        """Build the ``python -m vllm.entrypoints.openai.api_server`` cmd."""
        cmd = [
            sys.executable,
            *(["-X", "importtime"] if self.profile_imports else []),
            "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.model_id,
            "--served-model-name", self.served_model_name,
            "--port", str(self.port),
            "--api-key", self.api_key,
            "--host", self.host,
            "--tensor-parallel-size", str(self.tensor_parallel_size),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--max-model-len", str(self.max_model_len),
            "--dtype", self.dtype,
        ]
        if self.trust_remote_code:
            cmd.append("--trust-remote-code")
        if self.enable_prefix_caching:
            cmd.append("--enable-prefix-caching")
        if self.disable_custom_all_reduce:
            cmd.append("--disable-custom-all-reduce")

        # --- Data parallelism -------------------------------------------------
        # Only emit DP flags when DP is actually in use; passing
        # --data-parallel-size 1 would still spin up a DP coordinator.
        if self.data_parallel_size > 1:
            cmd.extend(["--data-parallel-size", str(self.data_parallel_size)])
            if self.data_parallel_backend != "mp":
                cmd.extend(
                    ["--data-parallel-backend", self.data_parallel_backend])
            if self.nnodes > 1:
                cmd.extend(["--nnodes", str(self.nnodes)])
                cmd.extend(["--node-rank", str(self.node_rank)])
            if self.data_parallel_size_local is not None:
                cmd.extend([
                    "--data-parallel-size-local",
                    str(self.data_parallel_size_local)
                ])
            if self.data_parallel_start_rank is not None:
                cmd.extend([
                    "--data-parallel-start-rank",
                    str(self.data_parallel_start_rank)
                ])
            if self.data_parallel_rank is not None:
                cmd.extend(
                    ["--data-parallel-rank", str(self.data_parallel_rank)])
            if self.data_parallel_address is not None:
                cmd.extend(
                    ["--data-parallel-address", self.data_parallel_address])
            if self.data_parallel_rpc_port is not None:
                cmd.extend([
                    "--data-parallel-rpc-port",
                    str(self.data_parallel_rpc_port)
                ])
            if self.data_parallel_hybrid_lb:
                cmd.append("--data-parallel-hybrid-lb")
            if self.data_parallel_external_lb:
                cmd.append("--data-parallel-external-lb")

        # --- Expert parallelism ----------------------------------------------
        if self.enable_expert_parallel:
            cmd.append("--enable-expert-parallel")
        if self.all2all_backend is not None:
            cmd.extend(["--all2all-backend", self.all2all_backend])

        # --- Multi-node / headless -------------------------------------------
        if self.headless:
            cmd.append("--headless")

        cmd.extend(self.extra_args)
        return cmd

    def build_command(self) -> list:
        """Public accessor for the launch command.

        Allows an external launcher (e.g. an ``srun`` loop over nodes in a
        SLURM script) to reuse the exact same argument construction instead of
        duplicating the flag list.
        """
        return self._build_command()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the vLLM server subprocess."""
        cmd = self._build_command()
        print(f"Starting vLLM server: {self.model_id} on port {self.port}")
        print(f"  Command: {' '.join(cmd[:8])} ...")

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
        """Block until the ``/health`` endpoint returns HTTP 200.

        Headless DP workers (``nnodes > 1``, ``node_rank > 0``) do not expose
        an HTTP API — only the head node does — so there is nothing to poll.
        For those we instead assert the process survives the model load, which
        means it successfully joined the DP group and is ready to serve.
        """
        if self.headless:
            self._wait_headless_readiness()
            return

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

    def _wait_headless_readiness(self) -> None:
        """Wait out model loading on a headless DP worker.

        A headless node never binds the HTTP port, so health polling is not
        possible. We instead bound the wait by ``health_timeout`` and fail fast
        if the worker exits (which indicates a DP rendezvous/all2all failure).
        """
        print(f"Headless DP worker (node_rank={self.node_rank}): waiting up to "
              f"{self.health_timeout}s for the process to stay alive ...")
        start = time.time()
        while time.time() - start < self.health_timeout:
            if self._process.poll() is not None:
                stderr = ""
                if self.stderr_path.exists():
                    with self.stderr_path.open("rb") as log:
                        log.seek(max(0, log.seek(0, 2) - 2000))
                        stderr = log.read().decode(errors="replace")
                raise RuntimeError(
                    f"Headless vLLM worker exited unexpectedly "
                    f"(code {self._process.returncode}).\n"
                    f"stderr (last 2000 chars):\n{stderr[-2000:]}"
                )
            elapsed = int(time.time() - start)
            print(f"  [{elapsed}s/{self.health_timeout}s] headless worker alive ...")
            time.sleep(self.health_poll_interval)
        print(">>> Headless worker window elapsed; proceeding (head node owns health) <<<")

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
