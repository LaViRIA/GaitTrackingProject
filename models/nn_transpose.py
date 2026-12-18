# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
TransPose-style network (Yi et al., ACM TOG 2021) adapted to the four leg IMUs of this dataset.

Literature comparison of the manuscript (Section "Comparison with a TransPose-style network").
Trained by revision/run_transpose.sh and scored by revision/eval_transpose.py; run as
    python -m models.nn_transpose <the TCN Lite command-line arguments>

What is kept from TransPose (Sections 3.2, 3.3 and Appendix B, Table 7 of the TransPose paper, Yi et al. 2021):
  * Each stage is a separate network: 20 % input dropout -> Linear -> ReLU -> two LSTM layers
    of the same width -> Linear.
  * Pose-S1 (biLSTM 256): IMU -> positions of the leaf joints (here the two ankles), root-relative.
  * Pose-S2 (biLSTM 64): [leaf, IMU] -> root-relative positions of all joints (here the 6 leg joints).
  * Trans-B1 (biLSTM 64, sigmoid): [leaf, IMU] -> foot-ground contact probability of each foot;
    the root velocity v_f assumes that the foot with the higher probability does not move.
  * Trans-B2 (unidirectional LSTM 256): [all joints, IMU] -> root velocity v_e.
  * Fusion of v_f and v_e with the contact probability s = max(s_r, s_l): v_e below 0.5,
    v_f above 0.9, linear in between.
  * Losses: L2 on the leaf and all-joint positions, binary cross-entropy on the contact labels
    (a foot is in contact when it moves less than u = 0.008 m per 60-fps frame, i.e. 0.48 m/s),
    and the multi-range velocity loss L_vel(1) + L_vel(3) + L_vel(9) + L_vel(27).
  * Each stage is trained on its own loss: the intermediate outputs passed downstream are
    detached, with the Gaussian noise of TransPose added in training (0.025 m for the input of
    Pose-S2 and Trans-B2, 0.04 m for Trans-B1).

What is adapted to this dataset (stated as such in any report):
  * Inputs: the same 24 filtered accelerometer/gyroscope channels in the sensor frames plus the
    4 anthropometric inputs as TCN Lite. The magnetometer-free nodes give no global orientations,
    so TransPose's global-frame orientation + acceleration input cannot be formed.
  * Outputs in the walking frame: the root velocity is regressed directly in the world frame of
    the trial (TCN Lite does the same); there is no root rotation to rotate it with.
  * Pose-S3 (joint rotations) is dropped: the targets are joint positions.
  * Window, optimiser, batch, epochs, patience, augmentation and leg-length scaling are those of
    TCN Lite, so that the comparison isolates the architecture and the translation method.
  * The window has 25 frames, so L_vel(27) becomes the whole-window term L_vel(25).
  * The gravity velocity added to v_f in TransPose is not needed: the evaluation replaces the
    vertical pelvis coordinate by the kinematic stance-foot height for every network.
  * TransPose trains Trans-B2 only on clips with both feet off the ground; walking has almost
    none, so Trans-B2 is trained on all windows.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import models.nn_tcn_lite as T
from models.targets3d import add_leg_scale, apply_leg_scale

U_CONTACT = 0.008 * 60.0 / 100.0  # m per 100-Hz frame (TransPose: 0.008 m per 60-fps frame)
S_LO, S_HI = 0.5, 0.9
VEL_RANGES = (1, 3, 9, 27)
ANK = slice(4, 6)  # ankle_r, ankle_l in the joint order hip_r, hip_l, knee_r, knee_l, ankle_r, ankle_l

_MODEL: "TransPoseLeg | None" = None


class Stage(nn.Module):
    """TransPose stage: input dropout -> Linear -> ReLU -> 2 LSTM layers -> Linear."""

    def __init__(self, n_in, n_out, hidden, bidirectional, p_drop=0.2):
        super().__init__()
        self.drop = nn.Dropout(p_drop)
        self.lin = nn.Linear(n_in, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, bidirectional=bidirectional)
        self.out = nn.Linear(hidden * (2 if bidirectional else 1), n_out)

    def forward(self, x):
        h, _ = self.lstm(F.relu(self.lin(self.drop(x))))
        return self.out(h)


class TransPoseLeg(nn.Module):
    def __init__(self, input_dim=T.INPUT_DIM, output_dim=T.OUTPUT_DIM,
                 h_s1=256, h_s2=64, h_b1=64, h_b2=256,
                 noise_s2=0.025, noise_b1=0.04, noise_b2=0.025, **_ignored):
        super().__init__()
        self.s1 = Stage(input_dim, 6, h_s1, True)
        self.s2 = Stage(input_dim + 6, output_dim, h_s2, True)
        self.b1 = Stage(input_dim + 6, 2, h_b1, True)
        self.b2 = Stage(input_dim + output_dim, 3, h_b2, False)
        self.noise = (noise_s2, noise_b1, noise_b2)
        self.aux = {}
        add_leg_scale(self)
        global _MODEL
        _MODEL = self

    def _noisy(self, a, sd):
        a = a.detach()
        return a + sd * torch.randn_like(a) if self.training and sd > 0 else a

    def forward(self, x):
        b, t, _ = x.shape
        leaf = apply_leg_scale(self, x, self.s1(x))  # [b, t, 6] ankles, metres
        pose = apply_leg_scale(self, x, self.s2(torch.cat([self._noisy(leaf, self.noise[0]), x], -1)))
        logits = self.b1(torch.cat([self._noisy(leaf, self.noise[1]), x], -1))  # [b, t, 2]
        v_e = self.b2(torch.cat([self._noisy(pose, self.noise[2]), x], -1))  # [b, t, 3] m/frame

        # Trans-B1: the supporting foot does not move -> pelvis displacement = -(ankle motion)
        ank = pose.detach().view(b, t, 6, 3)[:, :, ANK].float()
        v_foot = torch.zeros_like(ank)
        if t > 1:
            v_foot[:, 1:] = -(ank[:, 1:] - ank[:, :-1])
            v_foot[:, 0] = v_foot[:, 1]
        prob = torch.sigmoid(logits.float())
        s, idx = prob.max(-1)
        v_f = torch.gather(v_foot, 2, idx[:, :, None, None].expand(b, t, 1, 3)).squeeze(2)
        w = ((s - S_LO) / (S_HI - S_LO)).clamp(0.0, 1.0).unsqueeze(-1)
        disp = w * v_f + (1.0 - w) * v_e.float()
        self.aux = {"leaf": leaf, "logits": logits, "v_e": v_e, "w": w}
        return pose, disp.to(pose.dtype)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def contact_labels(target_pose, target_disp):
    """1 where the ankle moves less than U_CONTACT in the world frame between two frames."""
    b, t, _ = target_pose.shape
    ank = target_pose.view(b, t, 6, 3)[:, :, ANK]
    move = (ank[:, 1:] - ank[:, :-1]) + target_disp[:, 1:, None, :]  # pelvis motion + relative motion
    lab = (torch.linalg.norm(move, dim=-1) < U_CONTACT).float()  # [b, t-1, 2]
    return torch.cat([lab[:, :1], lab], 1)


def vel_loss(v, v_gt, scale):
    """TransPose L_vel(n) summed over n: squared error of the displacement over consecutive
    blocks of n frames (n capped at the window length)."""
    t = v.shape[1]
    total = 0.0
    for n in VEL_RANGES:
        n = min(n, t)
        m = t // n
        a = (v[:, : m * n] * scale).reshape(v.shape[0], m, n, 3).sum(2)
        g = (v_gt[:, : m * n] * scale).reshape(v.shape[0], m, n, 3).sum(2)
        total = total + F.mse_loss(a, g)
    return total


def transpose_loss(pred_pose, pred_disp, target_pose, target_disp, anthropometric, **_):
    aux = _MODEL.aux
    b, t, _ = target_pose.shape
    tj = target_pose.view(b, t, 6, 3)
    l_s1 = F.mse_loss(aux["leaf"], tj[:, :, ANK].reshape(b, t, 6))
    l_s2 = F.mse_loss(pred_pose, target_pose)
    lab = contact_labels(target_pose.float(), target_disp.float())
    l_b1 = F.binary_cross_entropy_with_logits(aux["logits"].float(), lab)
    l_b2 = vel_loss(aux["v_e"].float(), target_disp.float(), T.DISP_SCALE_FACTOR)
    total = l_s1 + l_s2 + l_b1 + l_b2
    z = 0.0
    return total, {"total": total.item(), "mse_pose": l_s2.item(), "mse_disp": l_b2.item(),
                   "mse_speed": z, "mse_traj": l_b2.item(), "mse_bias": z, "mse_height": z,
                   "bone": l_s1.item(), "smooth": l_b1.item()}


STAGE_LOSS = {"s1": "bone", "s2": "pose", "b1": "smooth", "b2": "disp"}  # keys of validate_multitask


def train_per_stage(model, train_loader, val_loader, epochs=T.EPOCHS, lr=T.LEARNING_RATE,
                    patience=T.PATIENCE, checkpoint_tag="", **_):
    """TCN Lite's optimiser, schedule, epochs and patience, but early stopping per stage, as if
    each stage were trained separately (TransPose): every stage keeps the weights of its own
    lowest validation loss, and training stops when no stage has improved for `patience`
    epochs. The sum of the stages' best validation losses is logged as "Best val loss"."""
    import time

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=T.WEIGHT_DECAY)
    scaler = T.GradScaler("cuda", enabled=(T.DEVICE.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=30, T_mult=2, eta_min=lr * 0.01)
    best = {k: (float("inf"), 0, None) for k in STAGE_LOSS}
    history = {"train_loss": [], "val_loss": [], "train_pose": [], "val_pose": [],
               "train_height": [], "val_height": [], "lr": []}
    T.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  Per-stage early stopping; parameters {model.count_parameters():,}")
    last_improve, t0 = 0, time.time()
    for epoch in range(1, epochs + 1):
        tr = T.train_multitask_epoch(model, train_loader, optimizer, scaler, epoch=epoch, total_epochs=epochs)
        va = T.validate_multitask(model, val_loader)
        scheduler.step()
        marks = []
        for st, key in STAGE_LOSS.items():
            if va[key] < best[st][0]:
                sub = getattr(model, st)
                best[st] = (va[key], epoch, {k: v.cpu().clone() for k, v in sub.state_dict().items()})
                marks.append(st)
                last_improve = epoch
        for k, v in (("train_loss", tr["total"]), ("val_loss", va["total"]), ("train_pose", tr["pose"]),
                     ("val_pose", va["pose"]), ("train_height", tr["height"]), ("val_height", va["height"]),
                     ("lr", optimizer.param_groups[0]["lr"])):
            history[k].append(v)
        print(f"\r  Epoch {epoch:3d}/{epochs} │ Train: {tr['total']:.4f} │ Val S1 {va['bone']:.5f} S2 {va['pose']:.5f} "
              f"B1 {va['smooth']:.4f} B2 {va['disp']:.4f} │ improved: {','.join(marks) or '-'}")
        if epoch - last_improve >= patience:
            print(f"\n  Early stopping at epoch {epoch}")
            break
    for st in STAGE_LOSS:
        getattr(model, st).load_state_dict(best[st][2])
    total = sum(b[0] for b in best.values())
    ckpt_stem = Path(T.CHECKPOINT_NAME).stem
    ckpt_suffix = Path(T.CHECKPOINT_NAME).suffix
    save_path = (
        T.CHECKPOINT_DIR / f"{ckpt_stem}_{checkpoint_tag}{ckpt_suffix}"
        if checkpoint_tag
        else T.CHECKPOINT_DIR / T.CHECKPOINT_NAME
    )
    torch.save({"epoch": max(b[1] for b in best.values()), "model_state_dict": model.state_dict(),
                "val_loss": total, "stage_best": {st: (b[0], b[1]) for st, b in best.items()}},
               save_path)
    print(f"\n  Training completed in {(time.time() - t0) / 60:.1f} min")
    print("  Stage best epochs: " + ", ".join(f"{st} {b[1]} ({b[0]:.5f})" for st, b in best.items()))
    print(f"  Best val loss: {total:.6f} (epoch {max(b[1] for b in best.values())})")
    return history


# Plug into the TCN Lite training and evaluation code (data, split, augmentation, optimiser,
# test evaluation are unchanged; early stopping is per stage, see train_per_stage).
T.GaitMultiTaskNetTCN = TransPoseLeg
T.deep_multitask_loss = transpose_loss
T.train_multitask_model = train_per_stage
T.RESULTS_DIR = Path("nn-results/transpose")
T.CHECKPOINT_DIR = T.RESULTS_DIR / "checkpoints"
T.CHECKPOINT_NAME = "best_transpose.pt"
T.CHECKPOINT_PATH = T.CHECKPOINT_DIR / T.CHECKPOINT_NAME

if __name__ == "__main__":
    T.main()
