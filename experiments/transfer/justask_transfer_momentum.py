#!/usr/bin/env python3
# adv_transfer_attack_ultra_small_eps.py
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import argparse
import os
import random
import sys
import numpy as np
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[2]
JUSTASK_ROOT = REPO_ROOT / "just-ask"
TRANSFER_ROOT = Path(__file__).resolve().parent
if str(TRANSFER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRANSFER_ROOT))

from data.videoqa_loader import VideoQADataset, videoqa_collate_fn
from model import JustAskModel
from transformers import DistilBertTokenizer

parser = argparse.ArgumentParser()
parser.add_argument('--eps', type=float, default=8/255)
parser.add_argument('--steps', type=int, default=200)
parser.add_argument('--ensemble', nargs='+', required=True)
parser.add_argument(
    '--features', type=str,
    default=str(REPO_ROOT / 'data/msrvtt/MSRVTT-QA/s3d.pth')
)
parser.add_argument(
    '--csv', type=str,
    default=str(JUSTASK_ROOT / 'MSRVTT-QA/test.csv')
)
parser.add_argument(
    '--tokenizer', type=str, default='distilbert-base-uncased'
)
parser.add_argument(
    '--output', type=str,
    default=str(REPO_ROOT / 'outputs/bfz_transfer_momentum/msrvtt_s3d_adv.pth')
)
args = parser.parse_args()

kernel = torch.tensor([[1, 2, 1],
                       [2, 4, 2],
                       [1, 2, 1]], dtype=torch.float32) / 16.0
kernel = kernel.view(1, 1, 3, 3).repeat(1024, 1, 1, 1).cuda()  # for feature dim 1024

def ti_grad(grad):
    B, T, C = grad.shape
    grad = grad.view(B, C, T, 1)  # (B, C, T, 1)
    grad = F.pad(grad, (1, 1, 0, 0), mode='replicate')
    grad = F.conv2d(grad, kernel, groups=C)
    return grad.view(B, T, C)

models = []
for ckpt_path in args.ensemble:
    model = JustAskModel().cuda().eval()
    ckpt = torch.load(ckpt_path, map_location='cuda')
    state_dict = ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    for p in model.parameters():
        p.requires_grad = False
    models.append(model)

def patched_forward(self, video, question, text_mask=None, video_mask=None, answer=None, mode="qa"):
    if text_mask is None:
        text_mask = (question != 0).long()
    if video_mask is None:
        video_mask = (video.abs().sum(dim=-1) != 0).long()

    q_bert = self.bert(question)
    q_embd = q_bert[:, :20, :]
    q_proj = self.linear_question(q_embd)
    question_proj = self.norm_question(q_proj)

    v_proj = self.linear_video(video)
    video_proj = self.norm_video(v_proj)

    vq_cat = torch.cat([question_proj, video_proj], dim=1)
    mask = torch.cat([text_mask[:, :20], video_mask], dim=1)

    max_len = vq_cat.size(1)
    pos_embd = self.position.position_embeddings.weight[:max_len, :].unsqueeze(0)
    mod_embd = 0
    if hasattr(self.position, 'modality_embedding'):
        mod = self.position.modality_embedding.weight[1:2, :].unsqueeze(0).expand(1, max_len, -1)
        mod_embd = mod

    vq = vq_cat + pos_embd + mod_embd
    attended = self.mmt(vq, attn_mask=mask)[0]
    logits = self.vqproj(attended[:, 0, :])
    return logits

for model in models:
    model.forward = patched_forward.__get__(model)

features = torch.load(args.features, map_location='cpu')
fake_tokenizer = DistilBertTokenizer.from_pretrained(args.tokenizer)

dataset = VideoQADataset(
    csv_path=args.csv,
    features=features,
    qmax_words=20,
    amax_words=5,
    bert_tokenizer=fake_tokenizer,
    a2id={"placeholder": 0},
    max_feats=20
)

loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=8, pin_memory=True, collate_fn=videoqa_collate_fn)

adv_dict = {}
total_processed = 0

for batch_idx, batch in enumerate(loader):
    video = batch["video"].cuda(non_blocking=True)
    question = batch["question"].cuda(non_blocking=True)
    answer_id = batch["answer_id"].cuda(non_blocking=True).long()
    answer_id = torch.where(answer_id < 0, torch.zeros_like(answer_id), answer_id)
    answer_id = torch.clamp(answer_id, 0, 1508)

    vid_ids = batch["video_id"]

    delta = torch.zeros_like(video, requires_grad=True)

    for step in range(args.steps):
        scale = random.uniform(0.9, 1.1)
        new_t = int(20 * scale)
        start = random.randint(0, max(0, 20 - new_t))
        video_aug = video[:, start:start + new_t, :]
        if new_t < 20:
            pad = torch.zeros(video.size(0), 20 - new_t, video.size(2), device=video.device)
            video_aug = torch.cat([video_aug, pad], dim=1)

        loss = 0.0
        for model in models:
            logits = model(video_aug + delta, question)
            loss += F.cross_entropy(logits, answer_id)
        loss /= len(models)

        grad = torch.autograd.grad(loss, delta)[0]
        if grad is None:
            grad = torch.zeros_like(delta)

        grad = ti_grad(grad)

        if step == 0:
            momentum = grad
        else:
            momentum = 0.9 * momentum + grad

        delta.data += (args.eps / args.steps) * torch.sign(momentum)
        delta.data.clamp_(-args.eps, args.eps)

        if delta.grad is not None:
            delta.grad.zero_()

    adv_video = video + delta.detach()

    for i in range(video.size(0)):
        vid_raw = vid_ids[i]
        vid_num = int(vid_raw.item() if torch.is_tensor(vid_raw) else vid_raw)
        adv_dict[f"video{vid_num}"] = adv_video[i].cpu()

    total_processed += video.size(0)
    print(f"Progress: {total_processed}/{len(dataset)} | Unique: {len(adv_dict)}")

output_path = args.output
os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
torch.save(adv_dict, output_path)
print(f"{output_path}")
