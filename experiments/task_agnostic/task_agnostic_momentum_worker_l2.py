import torch
import torch.nn.functional as F
import numpy as np
import argparse
import os
import json
import gc
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from lavis.models import load_model
from lavis.models.blip2_models.blip2 import Blip2Base
import cv2
from tqdm import tqdm
import multiprocessing as mp
import math
import re

# ===================== Constant Definitions =====================
SUPPORTED_VIDEO_FORMATS = ('.mp4', '.avi', '.mov', '.mkv', '.flv')
DEFAULT_CHECKPOINT_FILE = 'attack_checkpoint.json'

# Local pretrained weight paths. Override them with environment variables.
EVA_VIT_G_PATH = os.getenv(
    "MA_LMM_EVA_VIT_CKPT",
    "checkpoints/MA-LMM/pretrained/eva_vit_g.pth",
)
INSTRUCTBLIP_PATH = os.getenv(
    "MA_LMM_INSTRUCTBLIP_CKPT",
    "checkpoints/MA-LMM/pretrained/instruct_blip_vicuna7b_trimmed.pth",
)
original_load_from_pretrained = Blip2Base.load_from_pretrained

# Normalization parameters
OPENAI_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)

# Model cache (avoid repeated weight loading)
model_cache = {}

# ===================== Helper Functions =====================
def nsort_key(s):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', os.path.basename(s))]

def patched_load_from_pretrained(self, url_or_filename, **kwargs):
    """Override model loading logic: prioritize local weights + cache"""
    filename = url_or_filename.split('/')[-1]
    cache_key = filename

    # Return directly if cache hit
    if cache_key in model_cache:
        print(f"[Cache] Using cached {filename}")
        return model_cache[cache_key]

    # Prioritize local weights
    if filename == "eva_vit_g.pth" and os.path.exists(EVA_VIT_G_PATH):
        print(f"[Local] Using EVA ViT-G: {EVA_VIT_G_PATH}")
        ret = original_load_from_pretrained(self, EVA_VIT_G_PATH, **kwargs)
    elif filename == "instruct_blip_vicuna7b_trimmed.pth" and os.path.exists(INSTRUCTBLIP_PATH):
        print(f"[Local] Using InstructBLIP: {INSTRUCTBLIP_PATH}")
        ret = original_load_from_pretrained(self, INSTRUCTBLIP_PATH, **kwargs)
    else:
        ret = original_load_from_pretrained(self, url_or_filename, **kwargs)

    # Cache weights
    model_cache[cache_key] = ret
    return ret

def normalize_batch(batch):
    mean = torch.tensor(OPENAI_DATASET_MEAN, device=batch.device).view(1, 3, 1, 1)
    std = torch.tensor(OPENAI_DATASET_STD, device=batch.device).view(1, 3, 1, 1)
    return (batch - mean) / std

# ===================== Worker Process (Persistent Model) =====================
def worker_process(gpu_id, task_queue, result_queue, pgd_eps, pgd_alpha, pgd_steps):
    """
    Persistent process: load model once, process tasks in loop
    :param gpu_id: Bound GPU ID
    :param task_queue: Task queue (receive frame chunks)
    :param result_queue: Result queue (return adversarial frames)
    :param pgd_eps: PGD attack epsilon
    :param pgd_alpha: PGD attack step size
    :param pgd_steps: Number of PGD attack iterations
    """
    # Bind GPU at process start (critical for multi-GPU isolation)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.cuda.device_count()
    device = torch.device(f'cuda:{gpu_id}')
    torch.cuda.set_device(device)

    try:
        # Load model only once (core optimization)
        Blip2Base.load_from_pretrained = patched_load_from_pretrained
        print(f"GPU {gpu_id}: Loading model...")
        model = load_model(
            "blip2_vicuna_instruct_malmm",
            "vicuna7b",
            is_eval=True,
            device=device
        ).float()  # Restore original float precision (FP32)

        # Remove LLM module to save memory
        del model.llm_model
        torch.cuda.empty_cache()
        gc.collect()

        # Enable gradients only once (attack target layers)
        for param in model.visual_encoder.parameters():
            param.requires_grad = True
        for param in model.Qformer.parameters():
            param.requires_grad = True
        for param in model.llm_proj.parameters():
            param.requires_grad = True
        model.ln_vision.requires_grad_(True)
        model.query_tokens.requires_grad_(True)

        print(f"GPU {gpu_id}: Model loaded successfully, waiting for tasks...")

        # Process tasks in loop (exit when receiving None)
        while True:
            task = task_queue.get()
            if task is None:
                print(f"GPU {gpu_id}: Received exit signal, cleaning up...")
                break

            task_id, chunk_frames, temp_dir, chunk_idx = task
            try:
                # Execute attack (no dtype conversion needed - FP32 throughout)
                chunk_frames_gpu = chunk_frames.to(device, non_blocking=True)

                # Random probe for initial noise
                init_noise = random_probe(model, chunk_frames_gpu, eps=pgd_eps)

                # PGD attack
                adv_noise = pgd_attack(
                    model=model,
                    frames=chunk_frames_gpu,
                    init_delta=init_noise,
                    eps=pgd_eps,
                    alpha=pgd_alpha,
                    steps=pgd_steps
                )

                # Generate adversarial frames (FP32, direct to CPU)
                adv_frames = (chunk_frames_gpu + adv_noise).clamp(0, 1).cpu()

                # Save temporary file
                temp_file = os.path.join(temp_dir, f"chunk_{chunk_idx}_gpu_{gpu_id}.pt")
                torch.save({
                    'adv_frames': adv_frames,
                    'chunk_idx': chunk_idx,
                    'gpu_id': gpu_id
                }, temp_file)

                # Return result
                result_queue.put((task_id, chunk_idx, temp_file, None))

            except Exception as e:
                # Capture exception and return
                result_queue.put((task_id, chunk_idx, None, str(e)))
            finally:
                # Explicitly delete large tensors to free memory
                if 'chunk_frames_gpu' in locals():
                    del chunk_frames_gpu
                if 'init_noise' in locals():
                    del init_noise
                if 'adv_noise' in locals():
                    del adv_noise
                torch.cuda.empty_cache()

    except Exception as e:
        print(f"GPU {gpu_id}: Worker crashed with error: {str(e)}")
        result_queue.put((-1, -1, None, f"Worker {gpu_id} crashed: {str(e)}"))
    finally:
        # Final cleanup
        if 'model' in locals():
            del model
        torch.cuda.empty_cache()
        gc.collect()

def init_worker_pool(gpu_list, pgd_eps, pgd_alpha, pgd_steps):
    """Initialize persistent worker pool"""
    task_queue = mp.Queue(maxsize=len(gpu_list)*2)  # Limit queue size
    result_queue = mp.Queue()
    workers = []

    for gpu_id in gpu_list:
        p = mp.Process(
            target=worker_process,
            args=(gpu_id, task_queue, result_queue, pgd_eps, pgd_alpha, pgd_steps),
            daemon=True  # Auto terminate when main process exits
        )
        p.start()
        workers.append((gpu_id, p))
        print(f"Initialized GPU {gpu_id} worker (PID: {p.pid})")

    return workers, task_queue, result_queue

def close_worker_pool(workers, task_queue):
    """Gracefully close worker pool"""
    print("Closing worker pool...")
    # Send termination signal
    for _ in workers:
        task_queue.put(None)

    # Wait for process exit
    for gpu_id, p in workers:
        p.join(timeout=30)  # Timeout protection
        if p.is_alive():
            print(f"GPU {gpu_id} worker did not exit gracefully, terminating...")
            p.terminate()
        print(f"GPU {gpu_id} worker closed")

# ===================== Core Functions =====================
def load_frames_local(video_path, frame_dir, max_frames):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    video_frame_dir = os.path.join(frame_dir, video_name)

    if not os.path.exists(video_frame_dir):
        raise FileNotFoundError(f"Frame directory not found: {video_frame_dir}")

    frame_extensions = ('.jpg', '.jpeg', '.png')
    frame_files = sorted([
        os.path.join(video_frame_dir, f)
        for f in os.listdir(video_frame_dir)
        if f.lower().endswith(frame_extensions)
    ], key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x)))))

    total_extracted_frames = len(frame_files)
    if total_extracted_frames == 0:
        raise ValueError(f"No valid frames found in: {video_frame_dir}")
    print(f"Found {total_extracted_frames} frames (frame dir: {video_frame_dir})")

    if total_extracted_frames > max_frames:
        sampled_indices = np.linspace(0, total_extracted_frames - 1, num=max_frames, dtype=int).tolist()
        sampled_indices = list(dict.fromkeys(sampled_indices))
    else:
        sampled_indices = list(range(total_extracted_frames))
    print(f"Sampled {len(sampled_indices)} frames for attack from {total_extracted_frames} frames")

    frames = []
    for idx in tqdm(sampled_indices, desc="Preprocessing frames"):
        frame_path = frame_files[idx]
        frame = cv2.imread(frame_path)
        if frame is None:
            raise ValueError(f"Failed to read frame: {frame_path}")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = torch.from_numpy(frame).permute(2, 0, 1).float()
        frame = F.interpolate(frame.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False).squeeze(0)
        frame = frame / 255.0

        frames.append(frame)

    frames = torch.stack(frames)
    print(f"Preprocessed {len(frames)} frames (shape: {frames.shape})")

    return frames, sampled_indices, frame_files

def extract_feat(model, frames, grad=False):
    device = next(model.parameters()).device
    frames = frames.to(device)
    if grad:
        frames.requires_grad_(True)

    img_emb = model.ln_vision(model.visual_encoder(frames))

    atts = torch.ones(img_emb.shape[:2], dtype=torch.long, device=device)
    q_tok = model.query_tokens.expand(img_emb.shape[0], -1, -1)  # [N, 32, dim]

    q_out = model.Qformer.bert(
        query_embeds=q_tok,
        encoder_hidden_states=img_emb,
        encoder_attention_mask=atts,
        return_dict=True
    )

    proj = model.llm_proj(q_out.last_hidden_state[:, :32, :])  # [N, 32, dim]

    frame_feats = proj.mean(dim=1)  # [N, dim]

    video_feat = frame_feats.mean(dim=0, keepdim=True)  # [1, dim]

    # L2
    # video_feat = F.normalize(video_feat, p=2, dim=-1)

    return video_feat

def random_probe(model, frames, probes=20, eps=4/255.0):
    orig = extract_feat(model, normalize_batch(frames), grad=False)
    device = frames.device

    best_delta, best_dist = None, 1.0

    for p in range(probes):
        torch.manual_seed(p)
        delta = torch.empty_like(frames, device=device).uniform_(-eps, eps)

        pert = (frames + delta).clamp(0, 1)
        cur = extract_feat(model, normalize_batch(pert), grad=False)

        dist = F.cosine_similarity(orig.view(-1), cur.view(-1), dim=0).item()

        if dist < best_dist:
            best_dist, best_delta = dist, delta.detach()

    print(f"Random probe completed (best cosine similarity: {best_dist:.4f})")

    return best_delta if best_delta is not None else torch.zeros_like(frames)

def pgd_attack(model, frames, init_delta, eps=4/255.0, alpha=1/255.0, steps=100, momentum=0.9):
    device = frames.device
    clean = frames.detach()
    delta = init_delta.clone().detach().requires_grad_(True)

    f_clean = extract_feat(model, normalize_batch(clean), grad=False).detach()

    prev_grad = torch.zeros_like(delta.data)

    for it in range(steps):
        if delta.grad is not None:
            delta.grad.zero_()

        pert = (clean + delta).clamp(0, 1)

        f_pert = extract_feat(model, normalize_batch(pert), grad=True)

        loss = (f_pert - f_clean).pow(2).mean()

        loss.backward()

        grad = delta.grad.sign()
        grad_with_momentum = momentum * prev_grad + grad / torch.norm(grad, p=1, dim=[1,2,3], keepdim=True)
        prev_grad = grad_with_momentum

        delta.data = delta.data + alpha * grad_with_momentum.sign()
        # Clip noise range
        delta.data = torch.clamp(delta.data, -eps, eps)
        # Ensure pixel values in [0,1]
        delta.data = torch.clamp(clean + delta.data, 0, 1) - clean

        if it % 10 == 0 or it == steps - 1:
            sim = F.cosine_similarity(f_clean.view(-1), f_pert.view(-1), dim=0).item()
            print(f"PGD Step {it:3d} | Cosine Similarity: {sim:.4f} | Loss: {loss.item():.4f}")

        torch.cuda.empty_cache()

    final_sim = F.cosine_similarity(
        f_clean.view(-1),
        extract_feat(model, normalize_batch((clean + delta).clamp(0,1)), grad=False).view(-1),
        dim=0
    ).item()
    print(f"PGD completed (final cosine similarity: {final_sim:.4f})")

    return delta.detach()

def save_adv_frames(original_frame_files, adv_frames_all, sampled_indices, output_frame_dir, clean_frames_all):
    os.makedirs(output_frame_dir, exist_ok=True)

    delta_all = adv_frames_all - clean_frames_all

    adv_frames_np = (adv_frames_all.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    adv_frames_np = np.transpose(adv_frames_np, (0, 2, 3, 1))
    adv_frames_bgr = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in adv_frames_np]

    noise_dir = os.path.join(output_frame_dir, "noise_visual")
    os.makedirs(noise_dir, exist_ok=True)

    delta_np = delta_all.cpu().numpy()
    delta_np = np.transpose(delta_np, (0, 2, 3, 1))

    print("Saving frames and noise visualizations...")
    for i, idx in enumerate(sampled_indices):
        orig_name = os.path.basename(original_frame_files[idx])
        stem = os.path.splitext(orig_name)[0]

        # Amplified noise visualization
        noise_amp = delta_np[i] * 10 + 0.5
        noise_amp = np.clip(noise_amp, 0, 1)
        noise_amp = (noise_amp * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(noise_dir, f"{stem}_noise_amplified.jpg"), cv2.cvtColor(noise_amp, cv2.COLOR_RGB2BGR))

        # Absolute noise grayscale map
        noise_abs = np.abs(delta_np[i])
        if noise_abs.max() > 0:
            noise_abs_vis = (noise_abs.max(axis=-1) / noise_abs.max() * 255).astype(np.uint8)
        else:
            noise_abs_vis = np.zeros((224, 224), dtype=np.uint8)
        noise_abs_vis_3ch = cv2.cvtColor(noise_abs_vis, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(noise_dir, f"{stem}_noise_abs.jpg"), noise_abs_vis_3ch)

        # Save adversarial frame
        cv2.imwrite(os.path.join(output_frame_dir, orig_name), adv_frames_bgr[i])

    print("All frames and noise saved.")

def load_checkpoint(checkpoint_file):
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'r') as f:
                return json.load(f).get('completed_videos', [])
        except Exception as e:
            print(f"Warning: Failed to load checkpoint {checkpoint_file}: {e}")
            return []
    return []

def save_checkpoint(checkpoint_file, completed_videos):
    data = {'completed_videos': completed_videos}
    tmp = checkpoint_file + '.tmp'
    try:
        with open(tmp, 'w') as f:
            json.dump(data, f)
        os.replace(tmp, checkpoint_file)
    except Exception as e:
        print(f"Warning: Failed to save checkpoint {checkpoint_file}: {e}")

def get_gpu_list():
    return list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []

# ===================== Video Processing =====================
def process_single_video_pool(video_path, output_dir, frame_dir, max_frames, gpu_list, task_queue, result_queue, task_id, pgd_eps, pgd_alpha, pgd_steps):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_frame_dir = os.path.join(output_dir, video_name)
    temp_dir = os.path.join(output_dir, f"temp_{video_name}")
    os.makedirs(temp_dir, exist_ok=True)

    print(f"\n=== Processing Video: {video_name} (Task ID: {task_id}) ===")

    try:
        # Load and preprocess frames
        frames, sampled_indices, original_frame_files = load_frames_local(video_path, frame_dir, max_frames)
        total_expected_frames = len(frames)

        # Split into chunks and assign to different GPUs
        num_gpus = len(gpu_list)
        chunk_size = math.ceil(total_expected_frames / num_gpus)
        frame_chunks = [frames[i:i+chunk_size] for i in range(0, total_expected_frames, chunk_size)]

        # Send tasks to worker pool
        task_count = 0
        for chunk_idx, (gpu_id, chunk_frames) in enumerate(zip(gpu_list, frame_chunks)):
            if len(chunk_frames) == 0:
                continue
            task_queue.put((task_id, chunk_frames, temp_dir, chunk_idx))
            task_count += 1

        # Collect results
        chunk_results = []
        errors = []
        for _ in range(task_count):
            res_task_id, res_chunk_idx, temp_file, error = result_queue.get()

            # Filter results from other video tasks
            if res_task_id != task_id:
                continue

            if error:
                errors.append(f"Chunk {res_chunk_idx} error: {error}")
                continue

            if temp_file and os.path.exists(temp_file):
                data = torch.load(temp_file)
                chunk_results.append((data['chunk_idx'], data['adv_frames']))

        # Check for errors
        if errors:
            raise RuntimeError(f"Chunk processing errors: {'; '.join(errors)}")

        # Check frame count consistency
        if not chunk_results:
            raise RuntimeError(f"No valid chunk results received for video: {video_name}")

        valid_frames = sum([len(r[1]) for r in chunk_results])
        if valid_frames != total_expected_frames:
            raise RuntimeError(
                f"Frame count mismatch: got {valid_frames} adversarial frames, expected {total_expected_frames}. "
                "Some GPU workers may have crashed (OOM)."
            )

        # Concatenate adversarial frames
        chunk_results.sort(key=lambda x: x[0])
        adv_frames_all = torch.cat([r[1] for r in chunk_results], dim=0)

        # Save results
        save_adv_frames(original_frame_files, adv_frames_all, sampled_indices, output_frame_dir, clean_frames_all=frames)

    finally:
        # Clean temporary directory
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

    print(f"=== Completed Video: {video_name} ===")

# ===================== Main Function =====================
def main_parallel(args):
    # Initialize multiprocessing environment
    mp.set_start_method('spawn', force=True)

    # Path processing
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    frame_dir = Path(args.frame_dir).resolve()

    # Find all videos to process
    all_videos = [str(f) for f in input_dir.glob('*') if f.suffix.lower() in SUPPORTED_VIDEO_FORMATS]
    all_videos.sort(key=nsort_key)

    if not all_videos:
        print("No supported videos found in input directory.")
        return

    # Get available GPUs
    gpu_list = get_gpu_list()
    if not gpu_list:
        print("No CUDA GPUs available, exiting.")
        return
    print(f"Using GPUs: {gpu_list}")

    # Initialize worker pool (model loaded only once)
    workers, task_queue, result_queue = init_worker_pool(
        gpu_list=gpu_list,
        pgd_eps=args.pgd_eps,
        pgd_alpha=args.pgd_alpha,
        pgd_steps=args.pgd_steps
    )

    # Load checkpoint for resuming
    completed_videos = load_checkpoint(args.checkpoint_file)
    pending_videos = [v for v in all_videos if v not in completed_videos]

    if not pending_videos:
        print("All videos have been processed, exiting.")
        close_worker_pool(workers, task_queue)
        return

    print(f"Found {len(all_videos)} total videos, {len(pending_videos)} pending for processing.")

    try:
        # Process all pending videos
        for task_id, video_path in enumerate(pending_videos):
            process_single_video_pool(
                video_path=video_path,
                output_dir=args.output_dir,
                frame_dir=args.frame_dir,
                max_frames=args.max_frames,
                gpu_list=gpu_list,
                task_queue=task_queue,
                result_queue=result_queue,
                task_id=task_id,
                pgd_eps=args.pgd_eps,
                pgd_alpha=args.pgd_alpha,
                pgd_steps=args.pgd_steps
            )

            # Update checkpoint
            completed_videos.append(video_path)
            save_checkpoint(args.checkpoint_file, completed_videos)

    except KeyboardInterrupt:
        print("\nReceived keyboard interrupt, stopping processing...")
    except Exception as e:
        print(f"Fatal error: {str(e)}")
    finally:
        # Ensure worker pool is closed
        close_worker_pool(workers, task_queue)

    print("All processing completed.")

# ===================== Entry Point =====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video Adversarial Attack with Model Reuse (Multi-GPU Pool)")
    parser.add_argument('--input_dir', type=str, default="data/msrvtt/videos",
                        help="Directory containing input videos (only for video name matching)")
    parser.add_argument('--output_dir', type=str, default="outputs/task_agnostic_momentum/msrvtt_frames",
                        help="Directory to save adversarial frames and noise visualizations")
    parser.add_argument('--frame_dir', type=str, default="data/msrvtt/frames",
                        help="Directory containing pre-extracted frames (per video subdirectory)")
    parser.add_argument('--max_frames', type=int, default=20,  # Restore original max frames
                        help="Maximum number of frames to sample per video")
    parser.add_argument('--checkpoint_file', type=str, default="outputs/task_agnostic_momentum/worker_l2_checkpoint.json",
                        help="Checkpoint file to resume processing")
    parser.add_argument('--pgd_eps', type=float, default=8/255.0,
                        help="PGD attack epsilon (pixel perturbation limit)")
    parser.add_argument('--pgd_alpha', type=float, default=2/255.0,
                        help="PGD attack step size")
    parser.add_argument('--pgd_steps', type=int, default=100,
                        help="Number of PGD attack iterations")

    args = parser.parse_args()
    main_parallel(args)
