"""
Offline batch inference using vllm.LLM for maximum GPU throughput.

Used for Phase 1 (Standard RAG + Vanilla) and Phase 3 (Judge evaluation).
vllm.LLM.generate() / .chat() processes all prompts in a single highly
optimised call, eliminating HTTP overhead and maximising GPU utilisation.
"""

import gc
import json
import os
import re
import time
import torch
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm
from vllm import LLM, SamplingParams


# ---------------------------------------------------------------------------
# LLM lifecycle
# ---------------------------------------------------------------------------

def create_offline_llm(
    model_id: str,
    tensor_parallel_size: int = 2,
    gpu_memory_utilization: float = 0.92,
    max_model_len: int = 131072,
    trust_remote_code: bool = True,
    dtype: str = "auto",
    disable_custom_all_reduce: bool = True,
    enforce_eager: bool = False,
    quantization: Optional[str] = None,
    kv_cache_dtype: Optional[str] = None,
    max_num_seqs: Optional[int] = None,
    data_parallel_size: int = 1,
    enable_expert_parallel: bool = False,
    all2all_backend: Optional[str] = None,
    data_parallel_rank: Optional[int] = None,
    distributed_executor_backend: Optional[str] = None,
    data_parallel_rank_local: Optional[int] = None,
    data_parallel_master_ip: Optional[str] = None,
    data_parallel_master_port: Optional[int] = None,
) -> LLM:
    """Create a vLLM offline LLM instance for batch processing.

    Args:
        max_num_seqs: Maximum number of sequences processed concurrently.
            When ``None`` vLLM picks its own default, which is **1024** for
            offline ``LLM()`` on GPUs with >= 70 GiB (see
            ``vllm/engine/arg_utils.py::get_batch_defaults``). Hybrid
            Mamba/SSM models cannot honour that: each decode sequence needs
            its own Mamba cache block, and the run fails during CUDA graph
            capture with ``max_num_seqs (...) exceeds available Mamba cache
            blocks``. Pass an explicit value for such models.
        data_parallel_size: Number of data-parallel replicas. When ``> 1``
            this process must be ONE of the replicas, so DP is expressed
            through the ``VLLM_DP_*`` environment variables rather than as an
            ``LLM()`` kwarg (see :func:`configure_offline_dp`). vLLM raises on
            ``LLM(data_parallel_size>1)`` for single-process usage because it
            would hang, and it only skips that check for
            ``distributed_executor_backend="external_launcher"``.
            Use the same DP/EP settings as the Phase 2 server so the phases
            are comparable.
        all2all_backend: All2All communication backend for MoE expert
            parallelism (e.g. ``"deepep_low_latency"``). Requires
            ``enable_expert_parallel=True``.
        data_parallel_rank: DP rank of this process. With
            ``distributed_executor_backend="external_launcher"`` it is passed
            explicitly; otherwise it is exported as ``VLLM_DP_RANK``.
        data_parallel_rank_local: DP rank within this node
            (``VLLM_DP_RANK_LOCAL``). Required for correct
            ``CUDA_VISIBLE_DEVICES`` assignment when a node hosts several ranks.
        data_parallel_master_ip / data_parallel_master_port: Rendezvous for the
            DP group (``VLLM_DP_MASTER_IP`` / ``VLLM_DP_MASTER_PORT``). Must be
            identical on every rank of the group; only needed for multi-node.

    Raises:
        ValueError: If DP/EP settings are inconsistent.
    """
    if all2all_backend is not None and not enable_expert_parallel:
        raise ValueError(f"all2all_backend={all2all_backend!r} requires "
                         "enable_expert_parallel=True.")
    if distributed_executor_backend == "external_launcher" and data_parallel_rank is None:
        raise ValueError(
            'distributed_executor_backend="external_launcher" requires an '
            "explicit data_parallel_rank.")

    # Offline DP (SPMD) is configured via environment variables, NOT via the
    # data_parallel_size kwarg. vLLM's ParallelConfig.__post_init__ only reads
    # VLLM_DP_* when data_parallel_size was not supplied as an engine arg
    # ("otherwise fall back to env vars (e.g. for offline SPMD case)").
    if data_parallel_size > 1 and distributed_executor_backend != "external_launcher":
        configure_offline_dp(
            dp_size=data_parallel_size,
            dp_rank=data_parallel_rank,
            dp_rank_local=data_parallel_rank_local,
            master_ip=data_parallel_master_ip,
            master_port=data_parallel_master_port,
        )

    kwargs: dict = dict(
        model=model_id,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        disable_custom_all_reduce=disable_custom_all_reduce,
        enforce_eager=enforce_eager,
    )
    if quantization is not None:
        kwargs["quantization"] = quantization
    if kv_cache_dtype is not None:
        kwargs["kv_cache_dtype"] = kv_cache_dtype
    if max_num_seqs is not None:
        kwargs["max_num_seqs"] = max_num_seqs
    if data_parallel_size > 1 and distributed_executor_backend == "external_launcher":
        # Explicit path: this is the spelling vLLM allows as a kwarg.
        kwargs["data_parallel_size"] = data_parallel_size
        kwargs["data_parallel_rank"] = data_parallel_rank
        kwargs["distributed_executor_backend"] = distributed_executor_backend
    if enable_expert_parallel:
        kwargs["enable_expert_parallel"] = True
    if all2all_backend is not None:
        kwargs["all2all_backend"] = all2all_backend
    return LLM(**kwargs)


def configure_offline_dp(
    dp_size: int,
    dp_rank: Optional[int] = None,
    dp_rank_local: Optional[int] = None,
    master_ip: Optional[str] = None,
    master_port: Optional[int] = None,
) -> None:
    """Export the ``VLLM_DP_*`` environment for one offline DP replica.

    vLLM's offline (SPMD) data-parallel mode is driven entirely by these
    variables; they must be set *before* ``LLM()`` is constructed. Each rank
    exports the same ``VLLM_DP_SIZE``/master address and a distinct rank, and
    vLLM assigns ``CUDA_VISIBLE_DEVICES`` for each DP rank internally.

    Mirrors ``examples/features/data_parallel/data_parallel_offline.py``.
    """
    os.environ["VLLM_DP_SIZE"] = str(dp_size)
    if dp_rank is not None:
        os.environ["VLLM_DP_RANK"] = str(dp_rank)
        # Defaults to VLLM_DP_RANK inside vLLM when unset.
        os.environ["VLLM_DP_RANK_LOCAL"] = str(
            dp_rank if dp_rank_local is None else dp_rank_local)
    if master_ip is not None:
        os.environ["VLLM_DP_MASTER_IP"] = master_ip
    if master_port is not None:
        os.environ["VLLM_DP_MASTER_PORT"] = str(master_port)


def release_offline_llm(llm: LLM) -> None:
    """
    Release GPU memory held by an offline LLM instance.
    Call between phases so the next phase can allocate freely.
    """
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    # Brief pause to let GPU memory fully release
    time.sleep(5)
    print("GPU memory released.")


def strip_thinking(text: str) -> str:
    """
    Remove reasoning / chain-of-thought blocks from model output.

    Handles three formats:
    1. ``<think>...</think>`` tags (e.g. GLM-4.7-Flash, Qwen3).
    2. Inline reasoning prefixed before ``Feedback:`` (e.g. GPT-OSS-120b
       which emits ``analysis...assistantfinalFeedback: ...``).
    3. Unstructured ``Thinking Process:`` blocks (e.g. Qwen3.5-122B).
    """
    # 1) Handle <think>...</think> tags
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    # Also strip any remaining opening tags (edge case: no closing tag)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)

    # 2) Handle unstructured "Thinking Process:" blocks
    if "Thinking Process:" in text:
        markers = [
            r'\*\s+\*(?:Final Answer|Revised Answer|Drafting the Answer|Drafting the Response|Final Plan|Final decision|Answer|Conclusion):\*',
            r'\n(?:\d+\.)?\s*\*\*Drafting the (?:Answer|Response):?\*\*',
            r'\n(?:\d+\.)?\s*\*(?:Final Answer|Revised Answer|Answer):?\*',
            r'\n(?:\d+\.)?\s*\*(?:Final Plan|Plan):\*',
            r'\*\s+(?:Final Answer|Answer):'
        ]
        best_match_idx = -1
        for marker in markers:
            matches = list(re.finditer(marker, text, re.IGNORECASE))
            if matches:
                idx = matches[-1].end()
                best_match_idx = max(best_match_idx, idx)
                
        if best_match_idx != -1:
            ans = text[best_match_idx:].strip()
        else:
            # Fallback: grab the last paragraph
            paragraphs = [p for p in text.split('\n\n') if p.strip()]
            if len(paragraphs) > 1:
                ans = paragraphs[-1].strip()
            else:
                ans = text[-600:].strip()
                
        # Clean up any leftover markdown bullet points from the thought process
        ans = re.sub(r'^\s*\*\s*', '', ans, flags=re.MULTILINE)
        text = re.sub(r'^\*(.*)\*$', r'\1', ans, flags=re.MULTILINE).strip()

    # 3) Handle inline reasoning (e.g. "analysis...assistantfinalFeedback:")
    #    The evaluation prompt asks the judge to start output with "Feedback:".
    #    If "Feedback:" appears, take from the *last* occurrence so we get the
    #    clean final output and discard any leaked chain-of-thought.
    if "Feedback:" in text:
        idx = text.rfind("Feedback:")
        text = text[idx:]

    return text.strip()


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def build_vanilla_prompts(eval_dataset) -> List[List[Dict[str, str]]]:
    """Build chat-format vanilla prompts for all questions."""
    conversations = []
    for example in eval_dataset:
        messages = [{"role": "user", "content": (
            "Answer the following question as clearly and concisely as possible.\n"
            "Use your own knowledge to respond.\n"
            "If the question is ambiguous or cannot be answered definitively, "
            "state so clearly.\n\n"
            f"Question:\n{example['question']}\n"
        )}]
        conversations.append(messages)
    return conversations


def build_rag_prompts(
    eval_dataset,
    retriever_tool,
) -> List[List[Dict[str, str]]]:
    """Pre-retrieve context on CPU and build Standard RAG prompts."""
    conversations = []
    print("Pre-retrieving context for all questions (CPU)...")
    for example in tqdm(eval_dataset, desc="Retrieving"):
        context = retriever_tool(example["question"], k=5)
        messages = [{"role": "user", "content": (
            "Given the question and supporting documents below, give a "
            "comprehensive answer to the question.\n"
            "Respond only to the question asked, response should be concise "
            "and relevant to the question.\n"
            "If the question is ambiguous or cannot be answered definitively, "
            "state so clearly.\n\n"
            f"Question:\n{example['question']}\n\n{context}"
        )}]
        conversations.append(messages)
    return conversations


def build_judge_prompts(
    system_outputs: Dict[str, list],
    evaluation_prompt: str,
) -> Tuple[List[List[Dict[str, str]]], List[Dict]]:
    """
    Build judge evaluation prompts for all system outputs.

    Returns:
        (conversations, metadata) where *metadata* tracks system_type
        and original index so results can be reassembled later.
    """
    conversations: List[List[Dict[str, str]]] = []
    metadata: List[Dict] = []

    for system_type, outputs in system_outputs.items():
        for idx, output in enumerate(outputs):
            prompt = evaluation_prompt.format(
                instruction=output["question"],
                response=output["generated_answer"],
                reference_answer=output["true_answer"],
            )
            messages = [
                {"role": "system",
                 "content": "You are a fair evaluator language model."},
                {"role": "user", "content": prompt},
            ]
            conversations.append(messages)
            metadata.append({"system_type": system_type, "idx": idx})

    return conversations, metadata


# ---------------------------------------------------------------------------
# Batch inference
# ---------------------------------------------------------------------------

def run_offline_batch(
    llm: LLM,
    conversations: List[List[Dict[str, str]]],
    sampling_params: Optional[SamplingParams] = None,
) -> List[str]:
    """
    Run batch chat inference using vLLM offline mode.

    Args:
        llm: vLLM LLM instance.
        conversations: List of chat conversations (list of message dicts).
        sampling_params: vLLM SamplingParams (defaults to temp=0.2, max_tokens=16384).

    Returns:
        List of generated response strings.
    """
    if sampling_params is None:
        sampling_params = SamplingParams(temperature=0.2, max_tokens=16384)

    print(f"Running offline batch inference on {len(conversations)} prompts...")
    outputs = llm.chat(conversations, sampling_params=sampling_params)
    return [strip_thinking(output.outputs[0].text) for output in outputs]


# ---------------------------------------------------------------------------
# Offline data-parallel (SPMD) batch inference
# ---------------------------------------------------------------------------

def _dp_shard(conversations: List, dp_size: int, dp_rank: int) -> List:
    """Return the contiguous slice of *conversations* owned by *dp_rank*.

    Uses the same contiguous, remainder-balanced split as vLLM's
    ``data_parallel_offline.py`` example: the first ``len % dp_size`` ranks get
    one extra item. Every rank must receive a non-empty list, so a placeholder
    is returned when a rank has nothing to do.
    """
    floor, remainder = divmod(len(conversations), dp_size)
    start = dp_rank * floor + min(dp_rank, remainder)
    end = start + floor + (1 if dp_rank < remainder else 0)
    return conversations[start:end]


def _shard_path(shard_dir: Path, batch_name: str, dp_rank: int) -> Path:
    return Path(shard_dir) / batch_name / f"rank{dp_rank}.json"


def _write_shard(shard_dir: Path, batch_name: str, dp_rank: int,
                 payload: dict) -> None:
    """Atomically persist one DP rank's result for one named batch.

    The payload is ``{"answers": [...], "batch_seconds": float,
    "load_seconds": float}``. Writing through a pid-suffixed temporary then
    ``replace`` keeps the file atomic, which matters because other ranks (on
    other nodes) poll these paths over shared storage.
    """
    path = _shard_path(shard_dir, batch_name, dp_rank)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)


def _read_shard(shard_dir: Path, batch_name: str,
                dp_rank: int) -> Optional[dict]:
    """Read a rank's shard payload, or ``None`` when it has not landed yet."""
    path = _shard_path(shard_dir, batch_name, dp_rank)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        # The file may be mid-write on a shared filesystem.
        return None
    # Tolerate the legacy bare-list layout so stale shards still parse.
    if isinstance(payload, list):
        return {"answers": payload, "batch_seconds": 0.0, "load_seconds": 0.0}
    return payload


def _dp_worker(
    dp_size: int,
    dp_rank: int,
    dp_rank_local: int,
    batches: Dict[str, List],
    sampling_params: SamplingParams,
    llm_kwargs: dict,
    master_ip: str,
    master_port: int,
    shard_dir: Path,
) -> None:
    """Body of one offline DP replica; runs in its own process.

    Exports the ``VLLM_DP_*`` environment *before* creating the engine (that is
    the only thing that makes vLLM treat this process as one replica of a data
    parallel group), then runs every named batch through the SAME engine — the
    collective MoE all2all makes a group-wide model load unavoidable, so
    loading once for all batches is the only way to avoid paying it per batch.

    Results are written to *shard_dir* rather than returned through a queue so
    that ranks on other nodes can be collected over shared storage.
    """
    configure_offline_dp(
        dp_size=dp_size,
        dp_rank=dp_rank,
        dp_rank_local=dp_rank_local,
        master_ip=master_ip,
        master_port=master_port,
    )

    t_load = time.time()
    llm = create_offline_llm(
        data_parallel_size=dp_size,
        data_parallel_rank=dp_rank,
        data_parallel_rank_local=dp_rank_local,
        data_parallel_master_ip=master_ip,
        data_parallel_master_port=master_port,
        **llm_kwargs,
    )
    load_seconds = time.time() - t_load
    print(f"[dp-rank {dp_rank}] engine ready in {load_seconds:.1f}s", flush=True)

    try:
        for name, conversations in batches.items():
            shard = _dp_shard(conversations, dp_size, dp_rank)
            # Every rank must contribute a prompt to each collective or the
            # MoE all2all deadlocks; reuse the first prompt as a placeholder.
            if not shard:
                shard = [conversations[0]] if conversations else [
                    [{"role": "user", "content": "Placeholder"}]
                ]
            t_batch = time.time()
            answers = run_offline_batch(llm, shard, sampling_params)
            batch_seconds = time.time() - t_batch
            print(f"[dp-rank {dp_rank}] batch {name!r}: {len(shard)} prompts "
                  f"in {batch_seconds:.1f}s", flush=True)
            _write_shard(shard_dir, name, dp_rank, {
                "answers": answers,
                "batch_seconds": batch_seconds,
                "load_seconds": load_seconds,
            })
    finally:
        release_offline_llm(llm)


def run_offline_dp_batch(
    batches: Dict[str, List[List[Dict[str, str]]]],
    sampling_params: SamplingParams,
    dp_size: int,
    llm_kwargs: dict,
    shard_dir: Path,
    dp_size_local: Optional[int] = None,
    master_ip: str = "127.0.0.1",
    master_port: Optional[int] = None,
    dp_start_rank: int = 0,
    timeout: int = 7200,
    remote_ranks: Optional[List[int]] = None,
    remote_wait: int = 7200,
    poll_interval: int = 15,
    collect: bool = True,
    timing_seconds: Optional[dict] = None,
) -> Dict[str, List[str]]:
    """Run offline batches across ``dp_size`` data-parallel replicas.

    Implements the multi-process pattern from vLLM's
    ``examples/features/data_parallel/data_parallel_offline.py``: one process
    per DP rank, each exporting ``VLLM_DP_*`` and creating its own ``LLM``.
    Prompts are split contiguously across ranks and the answers reassembled in
    the original order.

    Each rank writes its slice to ``shard_dir/<batch>/rank<N>.json``. That
    on-disk handoff is what makes the same code usable for ranks launched on
    other nodes (see ``--offline-dp-participant`` in ``agentic_rag.py``), where
    a multiprocessing queue could not reach them.

    Args:
        batches: Named prompt lists (``{"rag": [...], "vanilla": [...]}``).
            Every rank sees the full list so it can compute its own slice.
        dp_size: Total number of DP ranks in the group.
        llm_kwargs: Keyword arguments for :func:`create_offline_llm`,
            *excluding* the data-parallel arguments.
        shard_dir: Directory (on shared storage for multi-node) for shards.
        dp_size_local: Ranks hosted on this node. Defaults to ``dp_size``.
        master_ip / master_port: DP rendezvous, identical on every node. When
            ``master_port`` is ``None`` a free port is chosen (single node).
        dp_start_rank: First global DP rank owned by this node.
        remote_ranks: Ranks owned by other nodes; this call waits for their
            shard files instead of spawning them.
        collect: When ``False`` this call only runs its own ranks and returns
            ``{}`` (used by non-head participants).
        timeout / remote_wait: Seconds to wait for local processes / remote
            shard files.
        poll_interval: Seconds between shared-storage shard polls.
        timing_seconds: Optional dict updated in place with
            ``model_load_seconds`` and one ``<batch>_seconds`` entry per batch,
            taken as the slowest replica (the DP group is only as fast as its
            slowest rank).

    Returns:
        ``{batch_name: answers}`` in the original prompt order, or ``{}`` when
        ``collect`` is ``False``.

    Raises:
        RuntimeError: If a replica failed, died, or never produced its shard.
    """
    import multiprocessing as mp

    if dp_size <= 1:
        raise ValueError("run_offline_dp_batch requires dp_size > 1.")
    if not batches:
        raise ValueError("run_offline_dp_batch needs at least one named batch.")
    if dp_size_local is None:
        dp_size_local = dp_size
    remote_ranks = list(remote_ranks or [])

    if master_port is None:
        from vllm.utils.network_utils import get_open_port
        master_port = get_open_port()

    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Clear stale shards from a previous attempt so we never reassemble an
    # out-of-date answer for a rank that is about to fail.
    for name in batches:
        for p in (shard_dir / name).glob("rank*.json"):
            p.unlink(missing_ok=True)

    local_ranks = list(range(dp_start_rank, dp_start_rank + dp_size_local))
    print(f"Launching offline DP batch: dp_size={dp_size}, "
          f"local ranks={local_ranks}, remote ranks={remote_ranks}, "
          f"master={master_ip}:{master_port}, "
          f"batches={{{', '.join(f'{k}:{len(v)}' for k, v in batches.items())}}}")

    # 'spawn' keeps CUDA context creation inside each child, which is what vLLM
    # itself does for ROCm and is the safe choice for CUDA + NCCL here.
    ctx = mp.get_context("spawn")
    procs = []
    for global_rank in local_ranks:
        proc = ctx.Process(
            target=_dp_worker,
            args=(dp_size, global_rank, global_rank - dp_start_rank, batches,
                  sampling_params, llm_kwargs, master_ip, master_port,
                  shard_dir),
            name=f"dp-rank-{global_rank}",
        )
        proc.start()
        procs.append((global_rank, proc))

    errors: List[str] = []
    for global_rank, proc in procs:
        proc.join(timeout=timeout)
        if proc.is_alive():
            proc.kill()
            proc.join()
            errors.append(f"DP rank {global_rank} did not finish within "
                          f"{timeout}s and was killed.")
        elif proc.exitcode:
            errors.append(f"DP rank {global_rank} exited with code "
                          f"{proc.exitcode} (see its output above).")

    if not collect:
        # Participant node: its shards are on shared storage for the host to
        # collect. Do not read other nodes' results.
        if errors:
            raise RuntimeError("Offline DP participant failed:\n\n" +
                               "\n\n".join(errors))
        return {}

    all_ranks = local_ranks + remote_ranks
    if remote_ranks:
        print(f"Waiting up to {remote_wait}s for remote DP shards "
              f"{remote_ranks} in {shard_dir} ...")
        start = time.time()
        pending = set(remote_ranks)
        while pending and time.time() - start < remote_wait:
            for rank in list(pending):
                if all(_read_shard(shard_dir, name, rank) is not None
                       for name in batches):
                    pending.discard(rank)
            if pending:
                time.sleep(poll_interval)
        if pending:
            errors.append(f"Timed out waiting for DP shards from ranks "
                          f"{sorted(pending)}.")

    if errors:
        raise RuntimeError("Offline DP batch failed:\n\n" + "\n\n".join(errors))

    # Reassemble in the original prompt order using the same shard boundaries.
    results: Dict[str, List[str]] = {}
    for name, conversations in batches.items():
        answers: List[str] = []
        slowest_batch = 0.0
        max_load = 0.0
        for rank in sorted(all_ranks):
            shard = _dp_shard(conversations, dp_size, rank)
            payload = _read_shard(shard_dir, name, rank)
            if payload is None:
                raise RuntimeError(
                    f"DP rank {rank} produced no shard for batch {name!r}.")
            part = payload.get("answers") or []
            # A rank with no real work still emits one placeholder answer.
            answers.extend(part[:len(shard)])
            # The wall time of a DP batch is the slowest rank, and the model
            # load is the slowest replica too (they all load concurrently).
            slowest_batch = max(slowest_batch,
                                float(payload.get("batch_seconds") or 0.0))
            max_load = max(max_load,
                           float(payload.get("load_seconds") or 0.0))
        if timing_seconds is not None:
            timing_seconds["model_load_seconds"] = round(max_load, 2)
            timing_seconds[f"{name}_batch_seconds"] = round(slowest_batch, 2)
        if len(answers) != len(conversations):
            print(f"WARNING: offline DP produced {len(answers)} answers for "
                  f"{len(conversations)} prompts in {name!r}; "
                  "padding/trimming to match.")
            answers = (answers + [""] * len(conversations))[:len(conversations)]
        results[name] = answers
    return results


# ---------------------------------------------------------------------------
# Phase checkpoint helpers
# ---------------------------------------------------------------------------

def save_phase_results(
    results: list,
    checkpoint_file: Path,
    phase_name: str = "unknown",
    elapsed_time: Optional[float] = None,
    extra_timing: Optional[dict] = None,
) -> None:
    """Save phase results to a checkpoint file (atomic write).

    Args:
        results: List of result dicts to persist.
        checkpoint_file: Destination path for the JSON checkpoint.
        phase_name: Human-readable label stored inside the checkpoint.
        elapsed_time: Wall-clock seconds the phase batch took.
        extra_timing: Additional timing values to store (e.g.
            ``{"model_load_seconds": 45.2}`` or
            ``{"server_startup_seconds": 12.1}``).
            These are merged into the ``timing`` sub-dict alongside
            *elapsed_time* so that future cache hits can recover all
            timing without re-running the phase.
    """
    checkpoint_file = Path(checkpoint_file)
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)

    # Build the timing sub-dict from all provided values
    timing_dict: dict = {}
    if elapsed_time is not None:
        timing_dict["elapsed_time"] = elapsed_time
    if extra_timing:
        timing_dict.update(extra_timing)

    data = {
        "phase": phase_name,
        "results": results,
        "count": len(results),
        "timestamp": datetime.now().isoformat(),
    }
    if timing_dict:
        data["timing"] = timing_dict

    temp_file = checkpoint_file.with_suffix(".tmp")
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    temp_file.replace(checkpoint_file)
    print(f"Saved {len(results)} results for '{phase_name}' → {checkpoint_file}")


def load_phase_results(
    checkpoint_file: Path,
) -> Optional[Tuple[list, dict]]:
    """Load phase results from checkpoint.

    Returns:
        ``(results, timing_dict)`` tuple when the checkpoint exists.
        *timing_dict* contains keys such as ``"elapsed_time"``,
        ``"model_load_seconds"``, ``"server_startup_seconds"``, etc.,
        or ``{}`` for legacy checkpoints that predate timing recording.
        Returns ``None`` when the checkpoint does not exist or cannot
        be parsed.
    """
    checkpoint_file = Path(checkpoint_file)
    if not checkpoint_file.exists():
        return None
    try:
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        results = data.get("results", [])
        if isinstance(results, dict):
            # Agentic incremental checkpoint format: {str(idx): result}
            # This should not normally reach here, but guard defensively.
            print(f"Warning: unexpected dict results in {checkpoint_file}, skipping.")
            return None
        # Use the nested timing dict; empty dict for pre-timing checkpoints.
        timing_dict = data.get("timing", {})
        print(f"Loaded {len(results)} cached results from {checkpoint_file}")
        return results, timing_dict
    except (json.JSONDecodeError, IOError) as e:
        print(f"Warning: Error loading phase results: {e}")
        return None
