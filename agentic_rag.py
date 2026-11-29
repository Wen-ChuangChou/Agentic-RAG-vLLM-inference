"""
Hybrid Agentic RAG Evaluation Pipeline
=======================================

Three-phase evaluation that maximises GPU utilisation on HPC:

  Phase 1 (Offline Batch):   Standard RAG + Vanilla LLM  →  vllm.LLM.generate()
  Phase 2 (Async Server):    Concurrent Agentic RAG      →  vLLM server + asyncio
  Phase 3 (Offline Batch):   Judge LLM evaluation        →  vllm.LLM.generate()

Usage:
    python agentic_rag.py --config recipes/GLM-4.7-Flash.yaml
    python agentic_rag.py --config recipes/GLM-4.7-Flash.yaml --test 5
"""

import argparse
import asyncio
import datasets
import gc
import os
import time
import pandas as pd
import torch
import yaml
from dotenv import load_dotenv
from pathlib import Path

# Ensure FlashInfer persistent JIT cache directory is configured
if 'FLASHINFER_WORKSPACE_DIR' not in os.environ:
    os.environ['FLASHINFER_WORKSPACE_DIR'] = os.path.abspath('.cache/flashinfer')
if 'FLASHINFER_WORKSPACE_BASE' not in os.environ:
    os.environ['FLASHINFER_WORKSPACE_BASE'] = os.path.abspath('.')
os.makedirs(os.environ['FLASHINFER_WORKSPACE_DIR'], exist_ok=True)

from vllm import SamplingParams

from utils.agent_tools import RetrieverTool
from utils.async_agentic_runner import run_agentic_batch
from utils.offline_runner import (
    create_offline_llm,
    release_offline_llm,
    build_vanilla_prompts,
    build_rag_prompts,
    build_judge_prompts,
    run_offline_batch,
    run_offline_dp_batch,
    save_phase_results,
    load_phase_results,
    strip_thinking,
)
from utils.vllm_server_manager import VLLMServerManager
from utils.results_manager import save_evaluation_results
from utils.vectordb_utils import load_or_create_vectordb

# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------


def fill_score(x, default_score):
    """Convert a string score to an integer, falling back on *default_score*."""
    try:
        return int(x)
    except Exception:
        return default_score


def _resolve_model_path(config: dict) -> str:
    """
    Determine the model path to load.
    Priority: VLLM_MODEL_PATH env var  >  config model.model_path  >  config model.model_id
    """
    env_path = os.environ.get("VLLM_MODEL_PATH", "")
    cfg_path = config.get("model", {}).get("model_path", "")
    model_id = config["model"]["model_id"]
    return env_path or cfg_path or model_id


def _gpu_cleanup(label: str = "",
                 min_free_fraction: float = 0.80,
                 timeout: int = 180,
                 poll_interval: int = 10) -> None:
    """Force GPU memory release between phases.

    After clearing the *main* process CUDA cache, poll all visible GPUs
    until at least *min_free_fraction* of each GPU's total memory is
    free.  This is necessary because Phase 2 runs vLLM in a subprocess
    tree — ``torch.cuda.empty_cache()`` in the main process has no
    effect on memory held by those worker processes.  We must wait for
    that memory to be reclaimed by the driver after the processes exit.

    Args:
        label: Human-readable label for log messages.
        min_free_fraction: Minimum fraction of GPU memory that must be
            free on *every* device before we proceed (0.0–1.0).
        timeout: Maximum seconds to wait.  A warning is emitted if the
            timeout is reached.
        poll_interval: Seconds between memory checks.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    if not torch.cuda.is_available():
        print(f"GPU memory cleaned up{' after ' + label if label else ''}.")
        return

    n_gpus = torch.cuda.device_count()
    start = time.time()

    while time.time() - start < timeout:
        all_free = True
        for i in range(n_gpus):
            free, total = torch.cuda.mem_get_info(i)
            frac = free / total if total > 0 else 1.0
            if frac < min_free_fraction:
                all_free = False
                break

        if all_free:
            elapsed = time.time() - start
            print(f"GPU memory cleaned up{' after ' + label if label else ''} "
                  f"({elapsed:.0f}s, all {n_gpus} GPUs "
                  f"\u2265{min_free_fraction:.0%} free).")
            return

        # Log progress so the user knows we're waiting
        elapsed = int(time.time() - start)
        free_gb = [
            f"{torch.cuda.mem_get_info(i)[0] / 2**30:.1f}"
            for i in range(n_gpus)
        ]
        total_gb = torch.cuda.mem_get_info(0)[1] / 2**30
        print(f"  [{elapsed}s/{timeout}s] Waiting for GPU memory release "
              f"(free GiB per GPU: [{', '.join(free_gb)}] / {total_gb:.1f})"
              " ...")
        time.sleep(poll_interval)

    # Timeout — proceed anyway but warn loudly
    free_gb = [
        f"{torch.cuda.mem_get_info(i)[0] / 2**30:.1f}" for i in range(n_gpus)
    ]
    print(f"WARNING: GPU memory cleanup timed out after {timeout}s "
          f"(free GiB: [{', '.join(free_gb)}]).  Proceeding anyway.")


# ===================================================================
#  Phase 1  —  Offline Batch (Standard RAG + Vanilla)
# ===================================================================


async def run_server_chat_batch(conversations, api_url: str, api_key: str, model_name: str,
                                sampling_params: SamplingParams, concurrency: int = 16,
                                request_timeout: float = 600.0):
    """Run batch inference against a running vLLM OpenAI-compatible server.

    Used for multi-node MoE DP/EP models (like DeepSeek-V4.1-Flash) to avoid
    SPMD PyNccl all2all desync deadlocks during offline batching.
    """
    import httpx

    results = [None] * len(conversations)
    sem = asyncio.Semaphore(concurrency)
    total = len(conversations)
    completed = 0

    async with httpx.AsyncClient(timeout=httpx.Timeout(request_timeout, connect=60.0)) as client:
        async def call_one(idx, convo):
            nonlocal completed
            async with sem:
                payload = {
                    "model": model_name,
                    "messages": convo,
                    "temperature": getattr(sampling_params, "temperature", 1.0),
                    "top_p": getattr(sampling_params, "top_p", 1.0),
                    "max_tokens": getattr(sampling_params, "max_tokens", 4096),
                }
                resp = await client.post(
                    f"{api_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {api_key}"}
                )
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]["message"]
                content = choice.get("content") or ""
                reasoning = choice.get("reasoning_content") or ""
                ans = content if content.strip() else reasoning
                results[idx] = strip_thinking(ans)
                completed += 1
                if completed % 5 == 0 or completed == total:
                    print(f"  [Server Batch] Completed {completed}/{total} prompts...")

        await asyncio.gather(*(call_one(i, convo) for i, convo in enumerate(conversations)))

    return results


async def run_server_chat_batch(conversations, api_url: str, api_key: str, model_name: str,
                                sampling_params: SamplingParams, concurrency: int = 16,
                                request_timeout: float = 600.0):
    """Run batch inference against a running vLLM OpenAI-compatible server.

    Used for multi-node MoE DP/EP models (like DeepSeek-V4.1-Flash) to avoid
    SPMD PyNccl all2all desync deadlocks during offline batching.
    """
    import httpx

    results = [None] * len(conversations)
    sem = asyncio.Semaphore(concurrency)
    total = len(conversations)
    completed = 0

    async with httpx.AsyncClient(timeout=httpx.Timeout(request_timeout, connect=60.0)) as client:
        async def call_one(idx, convo):
            nonlocal completed
            async with sem:
                payload = {
                    "model": model_name,
                    "messages": convo,
                    "temperature": getattr(sampling_params, "temperature", 1.0),
                    "top_p": getattr(sampling_params, "top_p", 1.0),
                    "max_tokens": getattr(sampling_params, "max_tokens", 4096),
                }
                resp = await client.post(
                    f"{api_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {api_key}"}
                )
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]["message"]
                content = choice.get("content") or ""
                reasoning = choice.get("reasoning_content") or ""
                ans = content if content.strip() else reasoning
                results[idx] = strip_thinking(ans)
                completed += 1
                if completed % 5 == 0 or completed == total:
                    print(f"  [Server Batch] Completed {completed}/{total} prompts...")

        await asyncio.gather(*(call_one(i, convo) for i, convo in enumerate(conversations)))

    return results


def phase1_offline_batch(config, eval_dataset, retriever_tool,
                         checkpoints_dir, dp_args=None):
    """
    Phase 1: Offline batch processing for Standard RAG + Vanilla LLM.
    Pre-retrieves all contexts on CPU, then runs a single
    ``vllm.LLM.chat()`` call for maximum throughput.

    Returns:
        (rag_results, vanilla_results, timing_dict)
    """
    model_cfg = config["model"]
    model_id = _resolve_model_path(config)
    model_name = model_cfg["model_id"].split("/")[-1]

    rag_ckpt = checkpoints_dir / f"{model_name}_phase1_rag.json"
    vanilla_ckpt = checkpoints_dir / f"{model_name}_phase1_vanilla.json"

    cached_rag_result = load_phase_results(rag_ckpt)
    cached_vanilla_result = load_phase_results(vanilla_ckpt)

    # Unpack (results, timing_dict) tuples from cache
    cached_rag, cached_rag_timing = (
        cached_rag_result if cached_rag_result is not None else (None, {})
    )
    cached_vanilla, cached_vanilla_timing = (
        cached_vanilla_result if cached_vanilla_result is not None else (None, {})
    )

    if cached_rag is not None and cached_vanilla is not None:
        print("Phase 1: Using cached results (both RAG and vanilla).")
        # Reconstruct timing from checkpoint if available, else mark as cached
        rag_elapsed = cached_rag_timing.get("elapsed_time")
        vanilla_elapsed = cached_vanilla_timing.get("elapsed_time")
        model_load = cached_rag_timing.get("model_load_seconds")  # stored in rag ckpt
        if rag_elapsed is not None and vanilla_elapsed is not None:
            timing = {
                "model_load_seconds": round(model_load, 2) if model_load is not None else 0.0,
                "rag_batch_seconds": round(rag_elapsed, 2),
                "vanilla_batch_seconds": round(vanilla_elapsed, 2),
                "cached": True,
            }
        else:
            timing = {"cached": True}
        return cached_rag, cached_vanilla, timing

    print("\n" + "=" * 60)
    print(" Phase 1: Offline Batch (Standard RAG + Vanilla)")
    print("=" * 60)

    # 1a — Pre-retrieve contexts (CPU only, no GPU)
    rag_convos = (build_rag_prompts(eval_dataset, retriever_tool)
                  if cached_rag is None else None)
    vanilla_convos = (build_vanilla_prompts(eval_dataset)
                      if cached_vanilla is None else None)

    dp_size = model_cfg.get("data_parallel_size", 1)
    sampling = SamplingParams(
        temperature=model_cfg.get("temperature", 0.2),
        top_p=model_cfg.get("top_p", 1.0),
        max_tokens=model_cfg.get("max_tokens", 16384),
    )

    t_load = 0.0
    t_rag = 0.0
    t_vanilla = 0.0

    # Determine execution strategy for Phase 1:
    # If using Ray-managed DP with Expert Parallelism (e.g. DeepSeek-V4.1-Flash across multi-node),
    # offline SPMD LLM() processes cause all2all token routing deadlocks due to independent schedulers.
    # We route through the vLLM Ray server which orchestrates continuous batching across all GPUs safely.
    use_ray_server = (
        dp_size > 1
        and model_cfg.get("data_parallel_backend") == "ray"
        and model_cfg.get("enable_expert_parallel", False)
    )

    if use_ray_server:
        # Worker nodes (ranks 1..N-1): wait for head node to complete Phase 1
        if (dp_args or {}).get("dp_node_rank", 0) != 0:
            print(f"\n[DP Node {dp_args['dp_node_rank']}] Waiting for Phase 1 batch completions on head node...")
            abort_marker = checkpoints_dir / f"{model_name}_aborted.txt"
            while not (rag_ckpt.exists() and vanilla_ckpt.exists()):
                if abort_marker.exists():
                    raise RuntimeError(f"Head node aborted Phase 1: {abort_marker.read_text(errors='replace')}")
                time.sleep(3)
            print(f"[DP Node {dp_args['dp_node_rank']}] Phase 1 completion detected.")
            return [], [], {"cached": True}

        server_cfg = config.get("server", {})
        async_cfg = config.get("async", {})
        port = server_cfg.get("port", 8000)
        api_key = server_cfg.get("api_key", "ai4all")

        rag_results = cached_rag
        vanilla_results = cached_vanilla

        if rag_results is None or vanilla_results is None:
            t_server_start = time.time()
            print(f"\nStarting vLLM Ray server for Phase 1 MoE batch inference ({dp_size} DP replicas)...")
            with VLLMServerManager(
                model_id=model_id,
                served_model_name=model_cfg["model_id"],
                port=port,
                api_key=api_key,
                api_server_count=server_cfg.get("api_server_count", 1),
                tensor_parallel_size=model_cfg.get("tensor_parallel_size", 1),
                data_parallel_size=model_cfg.get("data_parallel_size"),
                data_parallel_size_local=model_cfg.get("data_parallel_size_local"),
                enable_expert_parallel=model_cfg.get("enable_expert_parallel", False),
                all2all_backend=model_cfg.get("all2all_backend", "allgather_reducescatter"),
                data_parallel_backend=model_cfg.get("data_parallel_backend", "ray"),
                gpu_memory_utilization=model_cfg.get("gpu_memory_utilization", 0.92),
                max_model_len=model_cfg.get("phase1_max_model_len", model_cfg.get("max_model_len", 8192)),
                dtype=model_cfg.get("dtype", "auto"),
                trust_remote_code=model_cfg.get("trust_remote_code", True),
                enable_prefix_caching=True,
                enforce_eager=model_cfg.get("enforce_eager", False),
                moe_backend=model_cfg.get("moe_backend"),
                attention_backend=model_cfg.get("attention_backend"),
                extra_args=server_cfg.get("extra_args", []),
                host=server_cfg.get("host", "0.0.0.0"),
                log_dir=server_cfg.get("log_dir"),
                health_timeout=server_cfg.get("health_timeout", 2400),
                profile_imports=server_cfg.get("profile_imports", False),
            ) as server:
                t_server_ready = time.time() - t_server_start
                t_load = t_server_ready

                if rag_results is None:
                    print("\n--- Standard RAG batch inference (vLLM Ray Server) ---")
                    t0 = time.time()
                    rag_answers = asyncio.run(
                        run_server_chat_batch(
                            conversations=rag_convos,
                            api_url=server.url,
                            api_key=api_key,
                            model_name=model_cfg["model_id"],
                            sampling_params=sampling,
                            concurrency=async_cfg.get("concurrency", dp_size),
                        )
                    )
                    t_rag = time.time() - t0
                    print(f"Standard RAG batch completed in {t_rag:.1f}s")
                    rag_results = [{
                        "question": eval_dataset[i]["question"],
                        "true_answer": eval_dataset[i]["answer"],
                        "source_doc": eval_dataset[i]["source_doc"],
                        "generated_answer": str(a),
                    } for i, a in enumerate(rag_answers)]
                    save_phase_results(rag_results, rag_ckpt, "standard_rag",
                                       elapsed_time=t_rag, extra_timing={"model_load_seconds": t_load})
                else:
                    t_rag = cached_rag_timing.get("elapsed_time") or 0.0

                if vanilla_results is None:
                    print("\n--- Vanilla LLM batch inference (vLLM Ray Server) ---")
                    t0 = time.time()
                    vanilla_answers = asyncio.run(
                        run_server_chat_batch(
                            conversations=vanilla_convos,
                            api_url=server.url,
                            api_key=api_key,
                            model_name=model_cfg["model_id"],
                            sampling_params=sampling,
                            concurrency=async_cfg.get("concurrency", dp_size),
                        )
                    )
                    t_vanilla = time.time() - t0
                    print(f"Vanilla batch completed in {t_vanilla:.1f}s")
                    vanilla_results = [{
                        "question": eval_dataset[i]["question"],
                        "true_answer": eval_dataset[i]["answer"],
                        "source_doc": eval_dataset[i]["source_doc"],
                        "generated_answer": str(a),
                    } for i, a in enumerate(vanilla_answers)]
                    save_phase_results(vanilla_results, vanilla_ckpt, "standard", elapsed_time=t_vanilla)
                else:
                    t_vanilla = cached_vanilla_timing.get("elapsed_time") or 0.0

            _gpu_cleanup("Phase 1 Server")
            time.sleep(5)
        else:
            t_rag = cached_rag_timing.get("elapsed_time") or 0.0
            t_vanilla = cached_vanilla_timing.get("elapsed_time") or 0.0

    elif dp_size > 1:
        # Multi-process Data Parallel batch inference (from data_parallel_offline.py)
        dp_kwargs = dict(
            model_id=model_id,
            data_parallel_size=dp_size,
            data_parallel_size_local=model_cfg.get("data_parallel_size_local"),
            tensor_parallel_size=model_cfg.get("tensor_parallel_size", 1),
            enable_expert_parallel=model_cfg.get("enable_expert_parallel", True),
            all2all_backend=model_cfg.get("all2all_backend", "allgather_reducescatter"),
            gpu_memory_utilization=model_cfg.get("gpu_memory_utilization", 0.92),
            max_model_len=model_cfg.get("phase1_max_model_len",
                                        model_cfg.get("max_model_len", 131072)),
            trust_remote_code=model_cfg.get("trust_remote_code", True),
            dtype=model_cfg.get("dtype", "auto"),
            enforce_eager=model_cfg.get("enforce_eager", False),
            quantization=model_cfg.get("quantization"),
            kv_cache_dtype=model_cfg.get("kv_cache_dtype"),
            max_num_seqs=model_cfg.get("max_num_seqs"),
            max_num_batched_tokens=model_cfg.get("max_num_batched_tokens"),
            moe_backend=model_cfg.get("moe_backend"),
            attention_backend=model_cfg.get("attention_backend"),
            timeout=model_cfg.get("offline_timeout", 3600),
            chat_template_kwargs=model_cfg.get("chat_template_kwargs"),
            dp_num_nodes=(dp_args or {}).get("dp_num_nodes", 1),
            dp_node_rank=(dp_args or {}).get("dp_node_rank", 0),
            dp_master_addr=(dp_args or {}).get("dp_master_addr", "127.0.0.1"),
            dp_master_port=(dp_args or {}).get("dp_master_port", 13345),
        )

        rag_results = cached_rag
        if rag_results is None:
            print("\n--- Standard RAG batch inference (Data Parallel) ---")
            t0 = time.time()
            rag_dp_kwargs = dict(dp_kwargs)
            rag_answers = run_offline_dp_batch(conversations=rag_convos, sampling_params=sampling, **rag_dp_kwargs)
            t_rag = time.time() - t0
            print(f"Standard RAG batch completed in {t_rag:.1f}s")
            if (dp_args or {}).get("dp_node_rank", 0) == 0:
                rag_results = [{
                    "question": eval_dataset[i]["question"],
                    "true_answer": eval_dataset[i]["answer"],
                    "source_doc": eval_dataset[i]["source_doc"],
                    "generated_answer": str(a),
                } for i, a in enumerate(rag_answers)]
                save_phase_results(rag_results, rag_ckpt, "standard_rag", elapsed_time=t_rag)
            else:
                rag_results = []
            _gpu_cleanup("Standard RAG batch")
            time.sleep(5)
        else:
            t_rag = cached_rag_timing.get("elapsed_time") or 0.0

        vanilla_results = cached_vanilla
        if vanilla_results is None:
            print("\n--- Vanilla LLM batch inference (Data Parallel) ---")
            t0 = time.time()
            vanilla_dp_kwargs = dict(dp_kwargs)
            # Rotate DP master port to prevent TIME_WAIT socket collision across multi-node workers
            vanilla_dp_kwargs["dp_master_port"] = dp_kwargs.get("dp_master_port", 13345) + 2
            vanilla_answers = run_offline_dp_batch(conversations=vanilla_convos, sampling_params=sampling, **vanilla_dp_kwargs)
            t_vanilla = time.time() - t0
            print(f"Vanilla batch completed in {t_vanilla:.1f}s")
            if (dp_args or {}).get("dp_node_rank", 0) == 0:
                vanilla_results = [{
                    "question": eval_dataset[i]["question"],
                    "true_answer": eval_dataset[i]["answer"],
                    "source_doc": eval_dataset[i]["source_doc"],
                    "generated_answer": str(a),
                } for i, a in enumerate(vanilla_answers)]
                save_phase_results(vanilla_results, vanilla_ckpt, "standard", elapsed_time=t_vanilla)
            else:
                vanilla_results = []
            _gpu_cleanup("Vanilla batch")
            time.sleep(5)
        else:
            t_vanilla = cached_vanilla_timing.get("elapsed_time") or 0.0
    else:
        # 1b — Load model offline (Single-process)
        print(f"\nLoading model for offline inference: {model_id}")
        t_load = time.time()
        llm = create_offline_llm(
            model_id=model_id,
            tensor_parallel_size=model_cfg.get("tensor_parallel_size", 2),
            gpu_memory_utilization=model_cfg.get("gpu_memory_utilization", 0.92),
            max_model_len=model_cfg.get("phase1_max_model_len",
                                        model_cfg.get("max_model_len", 131072)),
            trust_remote_code=model_cfg.get("trust_remote_code", True),
            dtype=model_cfg.get("dtype", "auto"),
            enforce_eager=model_cfg.get("enforce_eager", False),
            quantization=model_cfg.get("quantization"),
            kv_cache_dtype=model_cfg.get("kv_cache_dtype"),
            max_num_seqs=model_cfg.get("max_num_seqs"),
            max_num_batched_tokens=model_cfg.get("max_num_batched_tokens"),
            moe_backend=model_cfg.get("moe_backend"),
            attention_backend=model_cfg.get("attention_backend"),
            timeout=model_cfg.get("offline_timeout", 3600),
        )
        t_load = time.time() - t_load
        print(f"Model loaded in {t_load:.1f}s")

        # 1c — Standard RAG batch
        rag_results = cached_rag
        if rag_results is None:
            print("\n--- Standard RAG batch inference ---")
            t0 = time.time()
            rag_answers = run_offline_batch(llm, rag_convos, sampling, chat_template_kwargs=model_cfg.get("chat_template_kwargs"))
            t_rag = time.time() - t0
            print(f"Standard RAG batch completed in {t_rag:.1f}s")
            rag_results = [{
                "question": eval_dataset[i]["question"],
                "true_answer": eval_dataset[i]["answer"],
                "source_doc": eval_dataset[i]["source_doc"],
                "generated_answer": str(a),
            } for i, a in enumerate(rag_answers)]
            save_phase_results(rag_results, rag_ckpt, "standard_rag",
                               elapsed_time=t_rag,
                               extra_timing={"model_load_seconds": t_load})
        else:
            t_rag = cached_rag_timing.get("elapsed_time") or 0.0

        # 1d — Vanilla batch
        vanilla_results = cached_vanilla
        if vanilla_results is None:
            print("\n--- Vanilla LLM batch inference ---")
            t0 = time.time()
            vanilla_answers = run_offline_batch(llm, vanilla_convos, sampling, chat_template_kwargs=model_cfg.get("chat_template_kwargs"))
            t_vanilla = time.time() - t0
            print(f"Vanilla batch completed in {t_vanilla:.1f}s")
            vanilla_results = [{
                "question": eval_dataset[i]["question"],
                "true_answer": eval_dataset[i]["answer"],
                "source_doc": eval_dataset[i]["source_doc"],
                "generated_answer": str(a),
            } for i, a in enumerate(vanilla_answers)]
            save_phase_results(vanilla_results, vanilla_ckpt, "standard",
                               elapsed_time=t_vanilla)
        else:
            t_vanilla = cached_vanilla_timing.get("elapsed_time") or 0.0

        # 1e — Release GPU
        print("\nReleasing GPU memory after Phase 1 ...")
        release_offline_llm(llm)

    timing = {
        "model_load_seconds": round(t_load, 2),
        "rag_batch_seconds": round(t_rag, 2),
        "vanilla_batch_seconds": round(t_vanilla, 2),
    }

    print(f"\nPhase 1 complete: "
          f"{len(rag_results)} RAG + {len(vanilla_results)} vanilla")
    return rag_results, vanilla_results, timing


# ===================================================================
#  Phase 2  —  Async Agentic RAG
# ===================================================================


def phase2_agentic(config, eval_dataset, prompt_config, vectordb,
                   checkpoints_dir):
    """
    Phase 2: Concurrent Agentic RAG via vLLM server + asyncio.
    Starts vLLM server as a subprocess, runs N agents in parallel,
    then stops the server.

    Returns:
        (agentic_results, timing_dict)
    """
    model_cfg = config["model"]
    server_cfg = config.get("server", {})
    async_cfg = config.get("async", {})
    model_id = _resolve_model_path(config)
    model_name = model_cfg["model_id"].split("/")[-1]

    # _phase2_agentic.json  — incremental checkpoint for run_agentic_batch
    # _phase2_summary.json  — save_phase_results summary (timing + final list)
    agentic_ckpt = checkpoints_dir / f"{model_name}_phase2_agentic.json"
    summary_ckpt = checkpoints_dir / f"{model_name}_phase2_summary.json"

    print("\n" + "=" * 60)
    print(" Phase 2: Async Agentic RAG (Concurrent Agents)")
    print("=" * 60)

    # Cache-hit shortcut: if a completed summary checkpoint exists, skip the
    # server startup entirely and recover timing from the stored values.
    cached_summary = load_phase_results(summary_ckpt)
    if cached_summary is not None:
        cached_agentic, cached_p2_timing = cached_summary
        print("Phase 2: Using cached results (summary checkpoint found).")
        agentic_elapsed = cached_p2_timing.get("elapsed_time")
        server_startup = cached_p2_timing.get("server_startup_seconds")
        if agentic_elapsed is not None:
            timing = {
                "server_startup_seconds": round(server_startup, 2) if server_startup is not None else 0.0,
                "agentic_batch_seconds": round(agentic_elapsed, 2),
                "cached": True,
            }
        else:
            timing = {"cached": True}
        print(f"\nPhase 2 complete: {len(cached_agentic)} agentic results (cached)")
        return cached_agentic, timing

    port = server_cfg.get("port", 8000)
    api_key = server_cfg.get("api_key", "ai4all")

    if model_cfg.get("data_parallel_backend") == "ray":
        try:
            import ray
            if not ray.is_initialized():
                ray.init(address="auto", ignore_reinit_error=True)
            resources = ray.cluster_resources()
            avail_gpus = int(resources.get("GPU", 0))
            req_gpus = model_cfg.get("data_parallel_size", 1) * model_cfg.get("tensor_parallel_size", 1)
            print(f"[Ray Cluster Pre-check] Available GPUs in cluster: {avail_gpus}, Required: {req_gpus}")
            if avail_gpus < req_gpus:
                raise RuntimeError(
                    f"Ray cluster has only {avail_gpus} GPUs available across active nodes, but {req_gpus} "
                    f"are required (data_parallel_size={model_cfg.get('data_parallel_size')}, "
                    f"tensor_parallel_size={model_cfg.get('tensor_parallel_size', 1)}). "
                    f"Cluster resources: {resources}"
                )
        except Exception as e:
            if isinstance(e, RuntimeError):
                raise
            print(f"[Ray Cluster Pre-check Warning] Could not query Ray resources: {e}")

    t_server_start = time.time()
    with VLLMServerManager(
            model_id=model_id,
            served_model_name=model_cfg["model_id"],
            port=port,
            api_key=api_key,
            api_server_count=server_cfg.get("api_server_count", 1),
            tensor_parallel_size=model_cfg.get("tensor_parallel_size", 1),
            data_parallel_size=model_cfg.get("data_parallel_size"),
            data_parallel_size_local=model_cfg.get("data_parallel_size_local"),
            enable_expert_parallel=model_cfg.get("enable_expert_parallel", True),
            all2all_backend=model_cfg.get("all2all_backend", "allgather_reducescatter"),
            data_parallel_backend=model_cfg.get("data_parallel_backend", "ray"),
            gpu_memory_utilization=model_cfg.get("gpu_memory_utilization",
                                                 0.92),
            max_model_len=model_cfg.get("phase2_max_model_len",
                                        model_cfg.get("max_model_len",
                                                      131072)),
            dtype=model_cfg.get("dtype", "auto"),
            trust_remote_code=model_cfg.get("trust_remote_code", True),
            enable_prefix_caching=True,
            enforce_eager=model_cfg.get("enforce_eager", False),
            moe_backend=model_cfg.get("moe_backend"),
            attention_backend=model_cfg.get("attention_backend"),
            extra_args=server_cfg.get("extra_args", []),
            host=server_cfg.get("host", "0.0.0.0"),
            log_dir=server_cfg.get("log_dir"),
            health_timeout=server_cfg.get("health_timeout", 600),
            profile_imports=server_cfg.get("profile_imports", False),
    ) as server:
        t_server_ready = time.time() - t_server_start
        print(f"vLLM server ready in {t_server_ready:.1f}s")

        agent_model_config = {
            "model_id": model_cfg["model_id"],  # served-model-name
            "api_base": server.url,
            "api_key": api_key,
            "max_tokens": model_cfg.get("max_tokens", 16384),
            "temperature": model_cfg.get("temperature", 0.2),
            "request_timeout": async_cfg.get("request_timeout", 90.0),
        }
        if "top_p" in model_cfg:
            agent_model_config["top_p"] = model_cfg["top_p"]

        concurrency = async_cfg.get("concurrency", 16)
        ckpt_interval = async_cfg.get("checkpoint_interval", 5)
        planning_interval = async_cfg.get("planning_interval", 3)
        max_steps = async_cfg.get("max_steps", 12)

        t_agentic = time.time()
        agentic_results = asyncio.run(
            run_agentic_batch(
                eval_dataset=eval_dataset,
                model_config=agent_model_config,
                prompt_config=prompt_config,
                vectordb=vectordb,
                concurrency=concurrency,
                checkpoint_file=agentic_ckpt,
                checkpoint_interval=ckpt_interval,
                planning_interval=planning_interval,
                max_steps=max_steps,
                agent_timeout=async_cfg.get("agent_timeout", 360.0),
                max_retries=async_cfg.get("max_retries", 2),
            ))
        t_agentic = time.time() - t_agentic
        print(f"Agentic batch completed in {t_agentic:.1f}s")

    # Server is automatically stopped by the context manager.
    # Write summary to a SEPARATE file so the agentic incremental
    # checkpoint (_phase2_agentic.json) is left intact for mid-run resumption.
    save_phase_results(agentic_results, summary_ckpt, "agentic_rag",
                       elapsed_time=t_agentic,
                       extra_timing={"server_startup_seconds": t_server_ready})

    timing = {
        "server_startup_seconds": round(t_server_ready, 2),
        "agentic_batch_seconds": round(t_agentic, 2),
    }

    print(f"\nPhase 2 complete: {len(agentic_results)} agentic results")
    return agentic_results, timing


# ===================================================================
#  Phase 3  —  Offline Judge Evaluation
# ===================================================================


def phase3_judge(config, all_outputs, evaluation_prompt, checkpoints_dir, dp_args=None):
    """
    Phase 3: Offline batch Judge LLM evaluation.
    Loads the judge model, scores *all* system outputs in a single
    ``vllm.LLM.chat()`` call, and parses the scores.

    Returns:
        (judge_results, elapsed_time)  — elapsed_time is None when cached
        without a recorded timing.
    """
    eval_cfg = config.get("evaluation", {})
    model_cfg = config["model"]
    judge_model_id = eval_cfg.get("model_id", model_cfg["model_id"])
    model_name = model_cfg["model_id"].split("/")[-1]

    judge_ckpt = checkpoints_dir / f"{model_name}_phase3_judge.json"
    cached_result = load_phase_results(judge_ckpt)
    if cached_result is not None:
        cached_judge, cached_p3_timing = cached_result
        elapsed = cached_p3_timing.get("elapsed_time")
        print("Phase 3: Using cached judge results.")
        return cached_judge, elapsed

    print("\n" + "=" * 60)
    print(" Phase 3: Offline Judge Evaluation")
    print("=" * 60)

    # Build prompts
    judge_convos, judge_meta = build_judge_prompts(all_outputs,
                                                   evaluation_prompt)
    print(f"Judge model:   {judge_model_id}")
    print(f"Total prompts: {len(judge_convos)}")

    # Resolve judge model path
    judge_path = (os.environ.get("VLLM_JUDGE_MODEL_PATH", "")
                  or eval_cfg.get("model_path", "") or judge_model_id)

    sampling = SamplingParams(
        temperature=eval_cfg.get("temperature", 0.0),
        max_tokens=eval_cfg.get("max_tokens", 16384),
    )

    judge_dp_size = eval_cfg.get("data_parallel_size", model_cfg.get("data_parallel_size", 1))
    t0_judge = time.time()
    if judge_dp_size > 1:
        judge_dp_kwargs = dict(
            model_id=judge_path,
            data_parallel_size=judge_dp_size,
            data_parallel_size_local=eval_cfg.get("data_parallel_size_local", model_cfg.get("data_parallel_size_local")),
            tensor_parallel_size=eval_cfg.get("tensor_parallel_size", 1),
            enable_expert_parallel=eval_cfg.get("enable_expert_parallel", False),
            all2all_backend=eval_cfg.get("all2all_backend"),
            gpu_memory_utilization=eval_cfg.get("gpu_memory_utilization", 0.92),
            max_model_len=eval_cfg.get("max_model_len", 8192),
            trust_remote_code=eval_cfg.get("trust_remote_code", model_cfg.get("trust_remote_code", True)),
            dtype=eval_cfg.get("dtype", "auto"),
            enforce_eager=eval_cfg.get("enforce_eager", model_cfg.get("enforce_eager", False)),
            quantization=eval_cfg.get("quantization"),
            kv_cache_dtype=eval_cfg.get("kv_cache_dtype"),
            max_num_seqs=eval_cfg.get("max_num_seqs"),
            max_num_batched_tokens=eval_cfg.get("max_num_batched_tokens", model_cfg.get("max_num_batched_tokens")),
            moe_backend=eval_cfg.get("moe_backend"),
            attention_backend=eval_cfg.get("attention_backend"),
            timeout=eval_cfg.get("offline_timeout", 3600),
            dp_num_nodes=(dp_args or {}).get("dp_num_nodes", 1),
            dp_node_rank=(dp_args or {}).get("dp_node_rank", 0),
            dp_master_addr=(dp_args or {}).get("dp_master_addr", "127.0.0.1"),
            dp_master_port=(dp_args or {}).get("dp_master_port", 13345) + 4,
        )
        judge_answers = run_offline_dp_batch(conversations=judge_convos, sampling_params=sampling, **judge_dp_kwargs)
    else:
        llm = create_offline_llm(
            model_id=judge_path,
            tensor_parallel_size=eval_cfg.get("tensor_parallel_size", model_cfg.get("tensor_parallel_size", 1)),
            gpu_memory_utilization=eval_cfg.get("gpu_memory_utilization", model_cfg.get("gpu_memory_utilization", 0.92)),
            max_model_len=eval_cfg.get("max_model_len", 8192),
            trust_remote_code=eval_cfg.get("trust_remote_code", model_cfg.get("trust_remote_code", True)),
            dtype=eval_cfg.get("dtype", model_cfg.get("dtype", "auto")),
            enforce_eager=eval_cfg.get("enforce_eager",
                                       model_cfg.get("enforce_eager", False)),
            quantization=eval_cfg.get("quantization"),
            kv_cache_dtype=eval_cfg.get("kv_cache_dtype"),
            max_num_seqs=eval_cfg.get("max_num_seqs"),
            max_num_batched_tokens=eval_cfg.get("max_num_batched_tokens", model_cfg.get("max_num_batched_tokens")),
            moe_backend=eval_cfg.get("moe_backend"),
            attention_backend=eval_cfg.get("attention_backend"),
            timeout=eval_cfg.get("offline_timeout", 3600),
        )
        judge_answers = run_offline_batch(llm, judge_convos, sampling)
        release_offline_llm(llm)
    t_judge = time.time() - t0_judge

    # Parse "[RESULT]" formatted responses
    judge_results = []
    if (dp_args or {}).get("dp_node_rank", 0) == 0:
        for answer, meta in zip(judge_answers, judge_meta):
            # Use rsplit to split on the LAST "[RESULT]" occurrence, in case
            # leaked chain-of-thought reasoning contains earlier mentions.
            parts = answer.rsplit("[RESULT]", 1)
            if len(parts) == 2:
                feedback, score = parts[0].strip(), parts[1].strip()
            else:
                feedback, score = answer, None
            judge_results.append({
                "system_type": meta["system_type"],
                "idx": meta["idx"],
                "eval_score_LLM_judge": score,
                "eval_feedback_LLM_judge": feedback,
            })

        save_phase_results(judge_results, judge_ckpt, "judge", elapsed_time=t_judge)
        print(f"\nPhase 3 complete: {len(judge_results)} evaluations")
    else:
        print(f"\n[DP Node {(dp_args or {}).get('dp_node_rank')}] Phase 3 complete.")
    return judge_results, t_judge


# ===================================================================
#  Main
# ===================================================================


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Hybrid Agentic RAG evaluation pipeline")
    parser.add_argument(
        "--config",
        default="recipes/GLM-5.3-Flash.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--dp-node-rank",
        type=int,
        default=int(os.environ.get("SLURM_NODEID", os.environ.get("SLURM_PROCID", 0))),
        help="Node rank for multi-node data parallel offline inference",
    )
    parser.add_argument(
        "--dp-num-nodes",
        type=int,
        default=int(os.environ.get("SLURM_NNODES", 1)),
        help="Total number of nodes for data parallel offline inference",
    )
    parser.add_argument(
        "--dp-master-addr",
        default=os.environ.get("HEAD_NODE_IP", os.environ.get("MASTER_ADDR", "127.0.0.1")),
        help="Master node IP address for DP coordination",
    )
    parser.add_argument(
        "--dp-master-port",
        type=int,
        default=int(os.environ.get("DP_MASTER_PORT", 13345)),
        help="Master node port for DP coordination",
    )
    parser.add_argument(
        "--test",
        type=int,
        nargs="?",
        const=5,
        default=None,
        metavar="N",
        help="Test mode: only process first N questions (default: 5)",
    )
    parser.add_argument(
        "--test-ids",
        type=int,
        nargs="+",
        default=None,
        metavar="ID",
        help="Test mode: only process specific question IDs (e.g., --test-ids 4 12 20 49 56)",
    )
    parser.add_argument(
        "--embedding-device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to use for embedding model (default: cpu)",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dataset_name = "m-ric/huggingface_doc"
    RESULTS_DIR = Path("results")
    CHECKPOINTS_DIR = Path("checkpoints")
    if args.test_ids:
        test_tag = "_".join(str(i) for i in args.test_ids[:5])
        CHECKPOINTS_DIR = Path(f"checkpoints/test_{test_tag}")
        RESULTS_DIR = Path(f"results/test_{test_tag}")
    elif args.test:
        CHECKPOINTS_DIR = Path(f"checkpoints/test_{args.test}")
        RESULTS_DIR = Path(f"results/test_{args.test}")
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model_cfg = config["model"]
    model_name = model_cfg["model_id"].split("/")[-1]

    print("=" * 60)
    print(" Hybrid Agentic RAG Evaluation Pipeline")
    print("=" * 60)
    print(f" Model:  {model_cfg['model_id']}")
    print(f" Judge:  {config.get('evaluation', {}).get('model_id', 'N/A')}")
    print(f" Config: {args.config}")
    if args.test_ids:
        print(f" Mode:   TEST (specific IDs: {args.test_ids})")
    elif args.test:
        print(f" Mode:   TEST (first {args.test} questions only)")
    print("=" * 60 + "\n")

    # === Setup: vectordb + dataset ===
    vdb_cfg = config.get("vectordb", {})
    vectordb_config = {
        "batch_size": vdb_cfg.get("batch_size", 50),
        "max_workers": vdb_cfg.get("max_workers", 4),
        "doc_chunk_size": vdb_cfg.get("doc_chunk_size", 100),
        "text_chunk_size": vdb_cfg.get("text_chunk_size", 200),
        "text_chunk_overlap": vdb_cfg.get("text_chunk_overlap", 40),
        "force_rebuild": vdb_cfg.get("force_rebuild", False),
        "use_parallel": vdb_cfg.get("use_parallel", True),
    }
    vectordb = load_or_create_vectordb(dataset_name,
                                       embedding_device=args.embedding_device,
                                       **vectordb_config)
    eval_dataset = datasets.load_dataset("m-ric/huggingface_doc_qa_eval",
                                         split="train")

    # --- Test mode: slice dataset to first N questions or specific IDs ---
    if args.test_ids:
        valid_ids = [i for i in args.test_ids if 0 <= i < len(eval_dataset)]
        eval_dataset = eval_dataset.select(valid_ids)
        print(f"TEST MODE: using {len(valid_ids)} specific questions: {valid_ids}\n")
    elif args.test:
        n = min(args.test, len(eval_dataset))
        eval_dataset = eval_dataset.select(range(n))
        print(f"TEST MODE: using {n} of {len(eval_dataset)} questions\n")

    retriever_tool = RetrieverTool(vectordb)

    # Load prompts
    prompt_path = Path("prompts") / config["prompt"]["agent_prompt_filename"]
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt_config = yaml.safe_load(f)

    eval_prompt_path = Path(
        "prompts") / config["prompt"]["judge_prompt_filename"]
    with open(eval_prompt_path, "r", encoding="utf-8") as f:
        evaluation_prompt = yaml.safe_load(f)

    dp_args = {
        "dp_node_rank": args.dp_node_rank,
        "dp_num_nodes": args.dp_num_nodes,
        "dp_master_addr": args.dp_master_addr,
        "dp_master_port": args.dp_master_port,
    }

    abort_marker = CHECKPOINTS_DIR / f"{model_name}_aborted.txt"
    if dp_args.get("dp_node_rank", 0) == 0 and abort_marker.exists():
        abort_marker.unlink(missing_ok=True)

    try:
        # ==================================================================
        #  Phase 1 — Offline Batch (Standard RAG + Vanilla)
        # ==================================================================
        rag_results, vanilla_results, phase1_timing = phase1_offline_batch(
            config, eval_dataset, retriever_tool, CHECKPOINTS_DIR, dp_args=dp_args)

        # GPU cleanup between Phase 1 and Phase 2
        _gpu_cleanup("Phase 1")

        # ==================================================================
        #  Phase 2 — Async Agentic RAG
        # ==================================================================
        if dp_args.get("dp_node_rank", 0) == 0:
            agentic_results, phase2_timing = phase2_agentic(config, eval_dataset,
                                                            prompt_config, vectordb,
                                                            CHECKPOINTS_DIR)
        else:
            # Worker nodes: wait for Head node to complete Phase 2
            # (vLLM server started by Head node uses Ray workers across all nodes)
            summary_ckpt = CHECKPOINTS_DIR / f"{model_name}_phase2_summary.json"
            abort_marker = CHECKPOINTS_DIR / f"{model_name}_aborted.txt"
            print(f"\n[DP Node {dp_args['dp_node_rank']}] Waiting for Phase 2 to complete on head node...")
            while not summary_ckpt.exists():
                if abort_marker.exists():
                    raise RuntimeError(f"Head node aborted Phase 2: {abort_marker.read_text(errors='replace')}")
                time.sleep(3)
            print(f"[DP Node {dp_args['dp_node_rank']}] Phase 2 completion detected.")
            agentic_results, phase2_timing = [], {}

        # GPU cleanup between Phase 2 and Phase 3
        _gpu_cleanup("Phase 2")

        # ==================================================================
        #  Phase 3 — Offline Judge Evaluation
        # ==================================================================
        if dp_args.get("dp_node_rank", 0) != 0:
            # Load Phase 1 & 2 results from shared checkpoints so prompt building matches head node
            rag_ckpt = CHECKPOINTS_DIR / f"{model_name}_phase1_rag.json"
            vanilla_ckpt = CHECKPOINTS_DIR / f"{model_name}_phase1_vanilla.json"
            summary_ckpt = CHECKPOINTS_DIR / f"{model_name}_phase2_summary.json"
            cached_rag = load_phase_results(rag_ckpt)
            cached_vanilla = load_phase_results(vanilla_ckpt)
            cached_agentic = load_phase_results(summary_ckpt)
            rag_results = cached_rag[0] if cached_rag else []
            vanilla_results = cached_vanilla[0] if cached_vanilla else []
            agentic_results = cached_agentic[0] if cached_agentic else []

        all_outputs = {
            "agentic_rag": agentic_results,
            "standard_rag": rag_results,
            "standard": vanilla_results,
        }

        judge_results, t_phase3_elapsed = phase3_judge(
            config, all_outputs, evaluation_prompt["prompt"], CHECKPOINTS_DIR, dp_args=dp_args)

        if dp_args.get("dp_node_rank", 0) != 0:
            print(f"\n[DP Node {dp_args['dp_node_rank']}] Pipeline finished successfully.")
            return
    except BaseException as e:
        if dp_args.get("dp_node_rank", 0) == 0:
            try:
                abort_marker.write_text(f"{type(e).__name__}: {e}\n")
            except Exception:
                pass
        raise

    if dp_args.get("dp_node_rank", 0) == 0 and abort_marker.exists():
        abort_marker.unlink(missing_ok=True)

    # ==================================================================
    #  Scoring & Results
    # ==================================================================
    print("\n" + "=" * 60)
    print(" Results")
    print("=" * 60)

    # Attach judge scores to system outputs
    evaluated = {}
    for sys_type, outputs in all_outputs.items():
        evaluated[sys_type] = [o.copy() for o in outputs]

    for jr in judge_results:
        sys_type = jr["system_type"]
        idx = jr["idx"]
        if idx < len(evaluated[sys_type]):
            evaluated[sys_type][idx]["eval_score_LLM_judge"] = (
                jr["eval_score_LLM_judge"])
            evaluated[sys_type][idx]["eval_feedback_LLM_judge"] = (
                jr["eval_feedback_LLM_judge"])

    # Calculate scores
    results = {}
    scores = {}
    DEFAULT_SCORE = 2
    for sys_type in ["agentic_rag", "standard_rag", "standard"]:
        df = pd.DataFrame.from_dict(evaluated[sys_type])

        df["eval_score_LLM_judge_int"] = (
            df["eval_score_LLM_judge"].fillna(DEFAULT_SCORE).apply(
                lambda x: fill_score(x, DEFAULT_SCORE)).astype(float))
        df["eval_score_LLM_judge_int"] = (df["eval_score_LLM_judge_int"] -
                                          1) / 2

        # Failures (e.g. timeout) are kept in the results and counted as 0
        error_mask = df["generated_answer"].str.contains("Error", na=False)
        df.loc[error_mask, "eval_score_LLM_judge_int"] = 0.0

        avg = df["eval_score_LLM_judge_int"].mean() * 100
        scores[sys_type] = avg
        print(f"  {sys_type:20s} → {avg:.1f}%")
        results[sys_type] = df

    print("=" * 60 + "\n")

    # Persist
    eval_cfg = config.get("evaluation", {})
    server_cfg = config.get("server", {})
    async_cfg = config.get("async", {})
    eval_model_name = eval_cfg.get("model_id", "unknown").split("/")[-1]
    TEMPERATURE = model_cfg.get("temperature", 0.2)

    # Timing results  (t_phase3_elapsed is None only for legacy cache hits)
    t_phase3 = round(t_phase3_elapsed, 2) if t_phase3_elapsed is not None else 0.0
    timing = {
        "phase1": phase1_timing,
        "phase2": phase2_timing,
        "phase3_judge_seconds": t_phase3,
    }

    # Compute total (handle cached Phase 1 gracefully)
    p1_total = (phase1_timing.get("model_load_seconds", 0) +
                phase1_timing.get("rag_batch_seconds", 0) +
                phase1_timing.get("vanilla_batch_seconds", 0))
    p2_total = (phase2_timing.get("server_startup_seconds", 0) +
                phase2_timing.get("agentic_batch_seconds", 0))
    timing["total_seconds"] = round(p1_total + p2_total + t_phase3, 2)

    # vLLM configuration snapshot — record actual config values, no defaults
    vllm_config = {
        "offline": {
            "model_id":
            model_cfg["model_id"],
            "tensor_parallel_size":
            model_cfg.get("tensor_parallel_size"),
            "gpu_memory_utilization":
            model_cfg.get("gpu_memory_utilization"),
            "max_model_len":
            model_cfg.get("phase1_max_model_len",
                          model_cfg.get("max_model_len")),
            "dtype":
            model_cfg.get("dtype"),
            "quantization":
            model_cfg.get("quantization"),
            "kv_cache_dtype":
            model_cfg.get("kv_cache_dtype"),
            "enforce_eager":
            model_cfg.get("enforce_eager"),
            "temperature":
            model_cfg.get("temperature"),
            "max_tokens":
            model_cfg.get("max_tokens"),
        },
        "server": {
            "port":
            server_cfg.get("port"),
            "extra_args":
            server_cfg.get("extra_args"),
            "max_model_len":
            model_cfg.get("phase2_max_model_len",
                          model_cfg.get("max_model_len")),
            "tensor_parallel_size":
            model_cfg.get("tensor_parallel_size"),
            "data_parallel_size":
            model_cfg.get("data_parallel_size"),
            "data_parallel_size_local":
            model_cfg.get("data_parallel_size_local"),
            "enable_expert_parallel":
            model_cfg.get("enable_expert_parallel"),
            "all2all_backend":
            model_cfg.get("all2all_backend"),
            "data_parallel_backend":
            model_cfg.get("data_parallel_backend", "ray"),
        },
        "async": {
            "concurrency": async_cfg.get("concurrency"),
            "checkpoint_interval": async_cfg.get("checkpoint_interval"),
            "planning_interval": async_cfg.get("planning_interval"),
            "max_steps": async_cfg.get("max_steps"),
        },
        "judge": {
            "model_id": eval_cfg.get("model_id"),
            "max_model_len": eval_cfg.get("max_model_len"),
            "temperature": eval_cfg.get("temperature"),
            "max_tokens": eval_cfg.get("max_tokens"),
            # These will be null/absent when the judge has no quantization set
            "quantization": eval_cfg.get("quantization"),
            "kv_cache_dtype": eval_cfg.get("kv_cache_dtype"),
        },
    }

    meta_data = {
        "model_name": model_name,
        "model_id": model_cfg["model_id"],
        "prompt_filename": config["prompt"]["agent_prompt_filename"],
        "eval_model_name": eval_model_name,
        "eval_model_id": eval_cfg.get("model_id", "unknown"),
        "timing": timing,
        "scores": scores,
        "vllm_config": vllm_config,
        "num_questions": len(eval_dataset),
        "slurm_env_vars": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": os.environ.get("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"),
            "NCCL_ASYNC_ERROR_HANDLING": os.environ.get("NCCL_ASYNC_ERROR_HANDLING"),
            "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM"),
            "TORCH_FLOAT32_MATMUL_PRECISION": os.environ.get("TORCH_FLOAT32_MATMUL_PRECISION"),
            "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
            "VLLM_WORKER_MULTIPROC_METHOD": os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"),
        },
    }

    # Print timing summary
    print("\n" + "-" * 50)
    print(" Timing Summary")
    print("-" * 50)
    if phase1_timing.get("cached") and "rag_batch_seconds" not in phase1_timing:
        # Legacy checkpoint: no timing recorded
        print(f"  Phase 1 — (cached, no timing recorded)")
    else:
        cached_tag = " (from cache)" if phase1_timing.get("cached") else ""
        print(
            f"  Phase 1 — Model load:      {phase1_timing.get('model_load_seconds', 0.0):.1f}s{cached_tag}"
        )
        print(
            f"  Phase 1 — RAG batch:       {phase1_timing.get('rag_batch_seconds', 0.0):.1f}s{cached_tag}"
        )
        print(
            f"  Phase 1 — Vanilla batch:   {phase1_timing.get('vanilla_batch_seconds', 0.0):.1f}s{cached_tag}"
        )
    cached_p2_tag = " (from cache)" if phase2_timing.get("cached") else ""
    print(
        f"  Phase 2 — Server startup:  {phase2_timing.get('server_startup_seconds', 0.0):.1f}s{cached_p2_tag}"
    )
    print(
        f"  Phase 2 — Agentic batch:   {phase2_timing.get('agentic_batch_seconds', 0.0):.1f}s{cached_p2_tag}"
    )
    print(f"  Phase 3 — Judge:           {t_phase3:.1f}s")
    print(f"  Total:                     {timing['total_seconds']:.1f}s")
    print("-" * 50 + "\n")

    filename = (f"{model_name}_vect{vectordb_config['text_chunk_size']}"
                f"_t{TEMPERATURE}.json")
    save_evaluation_results(meta_data, results, RESULTS_DIR, filename)


if __name__ == "__main__":
    main()
