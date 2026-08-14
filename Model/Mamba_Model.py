# Mamba_Model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.util import AverageMeter, get_logger, eval_metrix
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'


class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class LR_Scheduler(object):
    def __init__(self, optimizer, warmup_epochs, warmup_lr, num_epochs, base_lr, final_lr,
                 iter_per_epoch=1, constant_predictor_lr=False):
        self.base_lr = base_lr
        self.constant_predictor_lr = constant_predictor_lr
        warmup_iter = iter_per_epoch * warmup_epochs
        warmup_lr_schedule = np.linspace(warmup_lr, base_lr, warmup_iter)
        decay_iter = iter_per_epoch * (num_epochs - warmup_epochs)
        cosine_lr_schedule = final_lr + 0.5 * (base_lr - final_lr) * (
            1 + np.cos(np.pi * np.arange(decay_iter) / decay_iter))
        self.lr_schedule = np.concatenate((warmup_lr_schedule, cosine_lr_schedule))
        self.optimizer = optimizer
        self.iter = 0
        self.current_lr = 0

    def step(self):
        for param_group in self.optimizer.param_groups:
            if self.constant_predictor_lr and param_group['name'] == 'predictor':
                param_group['lr'] = self.base_lr
            else:
                lr = param_group['lr'] = self.lr_schedule[self.iter]
        self.iter += 1
        self.current_lr = lr
        return lr

    def get_lr(self):
        return self.current_lr


# ==============================================================================
# Mamba Building Blocks (Pure PyTorch SSM) —— 优化版
# ==============================================================================
class SelectiveScan(nn.Module):
    def __init__(self, d_inner, d_state, dt_rank):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        nn.init.uniform_(self.dt_proj.weight, -0.001, 0.001)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, x, delta_rank, B, C, mask=None):
        A = -torch.exp(self.A_log.float())
        delta = F.softplus(self.dt_proj(delta_rank))
        A_bar = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        B_bar = delta.unsqueeze(-1) * B.unsqueeze(2)

        y = self._sequential_scan(x, A_bar, B_bar, C, mask)
        y = y + self.D.unsqueeze(0).unsqueeze(0) * x
        return y

    def _sequential_scan(self, x, A_bar, B_bar, C, mask=None):
        batch, seq_len, _ = x.shape
        h = torch.zeros(batch, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(seq_len):
            h = A_bar[:, t] * h + B_bar[:, t] * x[:, t].unsqueeze(-1)
            y_t = torch.sum(h * C[:, t].unsqueeze(1), dim=-1)
            outputs.append(y_t)
        y = torch.stack(outputs, dim=1)
        if mask is not None:
            y = y * mask.unsqueeze(-1).float()
        return y


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, expand_factor=2, dt_rank=None, conv_kernel=4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand_factor
        self.dt_rank = dt_rank if dt_rank is not None else max(1, d_model // 16)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner, out_channels=self.d_inner,
            kernel_size=conv_kernel, padding=conv_kernel - 1,
            groups=self.d_inner, bias=True
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.selective_scan = SelectiveScan(self.d_inner, self.d_state, self.dt_rank)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x, mask=None):
        batch, seq_len, _ = x.shape

        projected = self.in_proj(x)
        x_branch, gate = projected.chunk(2, dim=-1)

        conv_out = self.conv1d(x_branch.transpose(1, 2)).transpose(1, 2)[:, :seq_len, :]
        x_branch = F.silu(conv_out)

        x_proj_out = self.x_proj(x_branch)
        delta_rank = x_proj_out[:, :, :self.dt_rank]
        B_param = x_proj_out[:, :, self.dt_rank:self.dt_rank + self.d_state]
        C_param = x_proj_out[:, :, self.dt_rank + self.d_state:]

        y = self.selective_scan(x_branch, delta_rank, B_param, C_param, mask=mask)

        gate = F.silu(gate)
        output = self.out_proj(y * gate)

        if mask is not None:
            output = output * mask.unsqueeze(-1).float()
        return output


class MambaEncoder(nn.Module):
    def __init__(self, d_model, num_layers, d_state=16, expand_factor=2, conv_kernel=4):
        super().__init__()
        self.blocks = nn.ModuleList([
            MambaBlock(d_model, d_state, expand_factor, conv_kernel=conv_kernel)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for block, norm in zip(self.blocks, self.norms):
            x = block(norm(x), mask=mask) + x
        return self.final_norm(x)


# ==============================================================================
# Sub-Network Modules
# ==============================================================================
class FeatureProjection(nn.Module):
    def __init__(self, input_dim=17, output_dim=64, hidden_dim=128, layers_num=3, dropout=0.1):
        super().__init__()
        layers = []
        for i in range(layers_num):
            if i == 0:
                layers.append(nn.Linear(input_dim, hidden_dim))
                layers.append(nn.GELU())
            elif i == layers_num - 1:
                layers.append(nn.Linear(hidden_dim, output_dim))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Dropout(p=dropout))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)

    def forward(self, x):
        return self.net(x)


class SOHPredictor(nn.Module):
    def __init__(self, input_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(p=0.1),
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)


class DynamicsMLP(nn.Module):
    def __init__(self, input_dim=19, layers_num=3, hidden_dim=60, dropout=0.1):
        super().__init__()
        layers = []
        for i in range(layers_num):
            if i == 0:
                layers.append(nn.Linear(input_dim, hidden_dim))
                layers.append(Sin())
            elif i == layers_num - 1:
                layers.append(nn.Linear(hidden_dim, 1))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(Sin())
            layers.append(nn.Dropout(p=dropout))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.net(x)


# ==============================================================================
# PhysMambaSOH —— 物理约束双分支 Mamba SOH 预测模型（优化版）
# ==============================================================================
class MambaPINN(nn.Module):
    """
    PhysMambaSOH: Physics-Informed Mamba for Battery SOH Prediction

    数据分支:  x_seq -> FeatureProj -> MambaEncoder -> h_seq
                        -> SOHPredictor -> u_d (data SOH sequence)

    物理分支:  [x_now, u_d_now, du_d] -> DynamicsMLP -> f_seq
                        -> 积分 u_p[t] = u_p[t-1] + f[t-1] (u_p[0] = u_d[0])

    输出:      u_final = u_d  (Mamba 数据驱动预测)
    物理分支通过辅助损失(PDE/单调性/平滑性/一致性)起正则化作用

    损失:      L = L_data + alpha * L_dynamics + beta * L_physics + lam * L_consist
               L_data        = masked MSE(u_d, y)
               L_dynamics    = masked MSE(du_d, f_seq)          (PDE 残差)
               L_physics     = L_mono + gamma * L_smooth        (单调性 + 平滑性)
               L_consist     = masked MSE(u_d, u_p) / T         (分支一致性, 按序列长度归一化)
    """

    def __init__(self, args):
        super().__init__()
        self.args = args

        if args.save_folder is not None and not os.path.exists(args.save_folder):
            os.makedirs(args.save_folder)
        log_dir = args.log_dir if args.save_folder is None else os.path.join(
            args.save_folder, args.log_dir)
        self.logger = get_logger(log_dir)
        self._save_args()

        d_model = getattr(args, 'mamba_d_model', 64)
        feat_hidden = getattr(args, 'feat_hidden_dim', 128)
        feat_dropout = getattr(args, 'feat_dropout', 0.1)

        # ==================== 数据分支 ====================
        self.feature_proj = FeatureProjection(
            input_dim=17, output_dim=d_model,
            hidden_dim=feat_hidden, layers_num=3, dropout=feat_dropout
        ).to(device)

        self.mamba_encoder = MambaEncoder(
            d_model=d_model,
            num_layers=getattr(args, 'mamba_layers', 3),
            d_state=getattr(args, 'mamba_d_state', 32),
            expand_factor=getattr(args, 'mamba_expand', 2),
            conv_kernel=getattr(args, 'mamba_conv_kernel', 4),
        ).to(device)

        self.soh_predictor = SOHPredictor(input_dim=d_model).to(device)

        # ==================== 物理分支 ====================
        dynamics_input_dim = 17 + 1 + 1
        self.dynamical_F = DynamicsMLP(
            input_dim=dynamics_input_dim,
            layers_num=args.F_layers_num,
            hidden_dim=args.F_hidden_dim,
            dropout=0.1
        ).to(device)

        # ==================== 优化器 ====================
        data_params = (list(self.feature_proj.parameters()) +
                       list(self.mamba_encoder.parameters()) +
                       list(self.soh_predictor.parameters()))
        self.optimizer1 = torch.optim.Adam(data_params, lr=args.warmup_lr, weight_decay=1e-4)
        self.optimizer2 = torch.optim.Adam(self.dynamical_F.parameters(), lr=args.lr_F, weight_decay=1e-4)

        self.scheduler = LR_Scheduler(
            optimizer=self.optimizer1,
            warmup_epochs=args.warmup_epochs, warmup_lr=args.warmup_lr,
            num_epochs=args.epochs, base_lr=args.lr, final_lr=args.final_lr
        )

        self.loss_func = nn.MSELoss()
        self.relu = nn.ReLU()
        self.best_model = None

        # ==================== 损失权重 ====================
        self.alpha = args.alpha
        self.beta = args.beta
        self.gamma = getattr(args, 'gamma', 0.1)
        self.lam = getattr(args, 'lam', 0.1)
        self.physics_warmup_epochs = getattr(args, 'physics_warmup_epochs', 50)

    def _save_args(self):
        if self.args.log_dir is not None:
            self.logger.info("Args:")
            for k, v in self.args.__dict__.items():
                self.logger.critical(f"\t{k}:{v}")

    def clear_logger(self):
        self.logger.removeHandler(self.logger.handlers[0])
        self.logger.handlers.clear()

    def load_model(self, model_path):
        ckpt = torch.load(model_path)
        self.feature_proj.load_state_dict(ckpt['feature_proj'])
        self.mamba_encoder.load_state_dict(ckpt['mamba_encoder'])
        self.soh_predictor.load_state_dict(ckpt['soh_predictor'])
        self.dynamical_F.load_state_dict(ckpt['dynamical_F'])

    # ========================== Forward ==========================
    def forward_sequence(self, x_seq, mask=None):
        batch, seq_len, feat_dim = x_seq.shape

        # ---- 数据分支 ----
        x_flat = x_seq.reshape(batch * seq_len, feat_dim)
        feat_flat = self.feature_proj(x_flat)
        feat_seq = feat_flat.reshape(batch, seq_len, -1)
        if mask is not None:
            feat_seq = feat_seq * mask.unsqueeze(-1).float()

        h_seq = self.mamba_encoder(feat_seq, mask=mask)

        h_flat = h_seq.reshape(batch * seq_len, -1)
        u_d_flat = self.soh_predictor(h_flat)
        u_d_seq = u_d_flat.reshape(batch, seq_len, 1)
        if mask is not None:
            u_d_seq = u_d_seq * mask.unsqueeze(-1).float()

        # ---- 物理分支 ----
        u_d_now = u_d_seq[:, 1:]
        u_d_prev = u_d_seq[:, :-1]
        du_d = u_d_now - u_d_prev

        x_now = x_seq[:, 1:]
        x_now_flat = x_now.reshape(-1, x_now.shape[-1])
        u_d_now_flat = u_d_now.reshape(-1, 1)
        du_d_flat = du_d.reshape(-1, 1)

        F_input = torch.cat([x_now_flat, u_d_now_flat, du_d_flat], dim=1)
        f_flat = self.dynamical_F(F_input)
        f_seq = f_flat.reshape(batch, seq_len - 1, 1)

        # ---- 物理 SOH: 积分 u_p[t] = u_p[t-1] + f[t-1], u_p[0] = u_d[0] ----
        u_p_list = [u_d_seq[:, 0:1]]
        for t in range(f_seq.shape[1]):
            u_p_next = u_p_list[-1] + f_seq[:, t:t + 1]
            u_p_list.append(u_p_next)
        u_p_seq = torch.cat(u_p_list, dim=1)

        # ---- 输出: 直接使用 Mamba 数据驱动预测 ----
        u_final = u_d_seq

        if mask is not None:
            u_p_seq = u_p_seq * mask.unsqueeze(-1).float()

        return {
            'u_d_seq': u_d_seq,
            'h_seq': h_seq,
            'f_seq': f_seq,
            'du_d': du_d,
            'u_p_seq': u_p_seq,
            'u_final': u_final,
        }

    def predict(self, x):
        feat = self.feature_proj(x)
        return self.soh_predictor(feat)

    def predict_sequence(self, x_seq, mask=None):
        out = self.forward_sequence(x_seq, mask)
        return out['u_final']

    # ========================== Eval ==========================
    def Valid(self, validloader):
        self.eval()
        true_label, pred_label = [], []
        with torch.no_grad():
            for (x_seq, y_seq, mask) in validloader:
                x_seq = x_seq.to(device)
                mask = mask.to(device)
                u_final = self.predict_sequence(x_seq, mask)
                for i in range(x_seq.size(0)):
                    T = int(mask[i].sum().item())
                    pred_label.append(u_final[i, :T].cpu().numpy())
                    true_label.append(y_seq[i, :T].unsqueeze(-1).numpy())
        pred = np.concatenate(pred_label)
        true = np.concatenate(true_label)
        return self.loss_func(torch.tensor(pred), torch.tensor(true)).item()

    def Test(self, testloader):
        self.eval()
        true_label, pred_label = [], []
        with torch.no_grad():
            for (x_seq, y_seq, mask) in testloader:
                x_seq = x_seq.to(device)
                mask = mask.to(device)
                u_final = self.predict_sequence(x_seq, mask)
                for i in range(x_seq.size(0)):
                    T = int(mask[i].sum().item())
                    pred_label.append(u_final[i, :T].cpu().numpy())
                    true_label.append(y_seq[i, :T].unsqueeze(-1).numpy())
        return np.concatenate(true_label), np.concatenate(pred_label)

    # ========================== Train ==========================
    def train_one_epoch(self, epoch, dataloader):
        self.train()
        meters = {k: AverageMeter() for k in ['data', 'pde', 'physics', 'consist']}

        for iter, (x_seq, y_seq, mask) in enumerate(dataloader):
            x_seq = x_seq.to(device)
            y_seq = y_seq.to(device).unsqueeze(-1)
            mask = mask.to(device)

            out = self.forward_sequence(x_seq, mask)
            u_d = out['u_d_seq']
            u_p = out['u_p_seq']
            u_final = out['u_final']
            f_seq = out['f_seq']
            du_d = out['du_d']

            eff_mask = mask[:, 1:]
            valid_count = eff_mask.sum().clamp(min=1)

            # ---- L_data: Mamba 预测 vs 真值 ----
            data_diff = (u_final - y_seq).squeeze(-1)
            L_data = (data_diff.pow(2) * mask.float()).sum() / mask.float().sum().clamp(min=1)

            # ---- L_dynamics: PDE 残差 (du_d ≈ f_seq) ----
            pde_res = (du_d - f_seq).pow(2).squeeze(-1)
            L_dynamics = (pde_res * eff_mask.float()).sum() / valid_count

            # ---- L_physics: 单调性 + 平滑性 ----
            y_now = y_seq[:, 1:]
            y_prev = y_seq[:, :-1]
            mono_viol = self.relu(torch.mul(du_d, y_prev - y_now))
            L_mono = (mono_viol.squeeze(-1) * eff_mask.float()).sum() / valid_count

            if du_d.shape[1] >= 2:
                ddu = du_d[:, 1:] - du_d[:, :-1]
                sm_mask = eff_mask[:, 1:]
                sm_cnt = sm_mask.float().sum().clamp(min=1)
                L_smooth = (ddu.pow(2).squeeze(-1) * sm_mask.float()).sum() / sm_cnt
            else:
                L_smooth = torch.tensor(0.0, device=device)

            L_physics = L_mono + self.gamma * L_smooth

            # ---- L_consistency: 数据 SOH vs 物理 SOH (归一化) ----
            seq_len = x_seq.shape[1]
            consist_diff = (u_d - u_p).squeeze(-1)
            L_consist_raw = (consist_diff.pow(2) * mask.float()).sum() / mask.float().sum().clamp(min=1)
            L_consist = L_consist_raw / max(seq_len, 1)

            # ---- 物理损失 warmup: 前 N 个 epoch 只训练数据分支 ----
            if epoch <= self.physics_warmup_epochs:
                warmup_factor = 0.0
            elif epoch <= self.physics_warmup_epochs + 20:
                warmup_factor = (epoch - self.physics_warmup_epochs) / 20.0
            else:
                warmup_factor = 1.0

            # ---- Total ----
            loss = (L_data
                    + warmup_factor * self.alpha * L_dynamics
                    + warmup_factor * self.beta * L_physics
                    + warmup_factor * self.lam * L_consist)

            self.optimizer1.zero_grad()
            self.optimizer2.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(
                list(self.feature_proj.parameters()) +
                list(self.mamba_encoder.parameters()) +
                list(self.soh_predictor.parameters()),
                max_norm=1.0
            )
            nn.utils.clip_grad_norm_(self.dynamical_F.parameters(), max_norm=1.0)

            self.optimizer1.step()
            self.optimizer2.step()

            meters['data'].update(L_data.item())
            meters['pde'].update(L_dynamics.item())
            meters['physics'].update(L_physics.item())
            meters['consist'].update(L_consist.item())

            if (iter + 1) % 50 == 0:
                print("[epoch:{} iter:{}] data:{:.6f} pde:{:.6f} phys:{:.6f} consist:{:.6f}".format(
                    epoch, iter + 1,
                    L_data.item(), L_dynamics.item(), L_physics.item(), L_consist.item()))

        return meters['data'].avg, meters['pde'].avg, meters['physics'].avg, meters['consist'].avg

    def Train(self, trainloader, testloader=None, validloader=None):
        min_valid_mse = 10
        valid_mse = 10
        early_stop = 0

        for e in range(1, self.args.epochs + 1):
            early_stop += 1
            l_data, l_pde, l_phys, l_consist = self.train_one_epoch(e, trainloader)
            current_lr = self.scheduler.step()

            if e <= self.physics_warmup_epochs:
                wf = 0.0
            elif e <= self.physics_warmup_epochs + 20:
                wf = (e - self.physics_warmup_epochs) / 20.0
            else:
                wf = 1.0
            total = l_data + wf * self.alpha * l_pde + wf * self.beta * l_phys + wf * self.lam * l_consist

            self.logger.info(
                '[Train] epoch:{}, lr:{:.6f}, loss:{:.6f} '
                '(data:{:.4f} pde:{:.4f} phys:{:.4f} consist:{:.4f})'.format(
                    e, current_lr, total, l_data, l_pde, l_phys, l_consist))

            if e % 1 == 0 and validloader is not None:
                valid_mse = self.Valid(validloader)
                self.logger.info('[Valid] epoch:{}, MSE: {:.8f}'.format(e, valid_mse))

            if valid_mse < min_valid_mse and testloader is not None:
                min_valid_mse = valid_mse
                true_label, pred_label = self.Test(testloader)
                [MAE, MAPE, MSE, RMSE] = eval_metrix(true_label, pred_label)
                self.logger.info(
                    '[Test] MSE:{:.8f} MAE:{:.6f} MAPE:{:.6f} RMSE:{:.6f}'.format(
                        MSE, MAE, MAPE, RMSE))
                early_stop = 0

                self.best_model = {
                    'feature_proj': self.feature_proj.state_dict(),
                    'mamba_encoder': self.mamba_encoder.state_dict(),
                    'soh_predictor': self.soh_predictor.state_dict(),
                    'dynamical_F': self.dynamical_F.state_dict()
                }

                if self.args.save_folder is not None:
                    np.save(os.path.join(self.args.save_folder, 'true_label.npy'), true_label)
                    np.save(os.path.join(self.args.save_folder, 'pred_label.npy'), pred_label)

            if self.args.early_stop is not None and early_stop > self.args.early_stop:
                self.logger.info('early stop at epoch {}'.format(e))
                break

        self.clear_logger()
        if self.args.save_folder is not None:
            torch.save(self.best_model, os.path.join(self.args.save_folder, 'model.pth'))


def count_parameters(model):
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('The model has {} trainable parameters'.format(count))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--save_folder', type=str, default=None)
    parser.add_argument('--log_dir', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--warmup_epochs', type=int, default=30)
    parser.add_argument('--warmup_lr', type=float, default=1e-3)
    parser.add_argument('--lr', type=float, default=5e-3)
    parser.add_argument('--final_lr', type=float, default=1e-4)
    parser.add_argument('--lr_F', type=float, default=5e-4)
    parser.add_argument('--F_layers_num', type=int, default=3)
    parser.add_argument('--F_hidden_dim', type=int, default=60)
    parser.add_argument('--alpha', type=float, default=0.3)
    parser.add_argument('--beta', type=float, default=0.05)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--lam', type=float, default=0.1)
    parser.add_argument('--mamba_d_model', type=int, default=64)
    parser.add_argument('--feat_hidden_dim', type=int, default=128)
    parser.add_argument('--feat_dropout', type=float, default=0.1)
    parser.add_argument('--mamba_layers', type=int, default=3)
    parser.add_argument('--mamba_d_state', type=int, default=32)
    parser.add_argument('--mamba_expand', type=int, default=2)
    parser.add_argument('--mamba_conv_kernel', type=int, default=4)
    parser.add_argument('--physics_warmup_epochs', type=int, default=50)
    parser.add_argument('--early_stop', type=int, default=50)
    args = parser.parse_args()

    model = MambaPINN(args)
    print("=== Feature Projection ==="); count_parameters(model.feature_proj)
    print("=== Mamba Encoder ===");      count_parameters(model.mamba_encoder)
    print("=== SOH Predictor ===");      count_parameters(model.soh_predictor)
    print("=== Dynamics MLP ===");       count_parameters(model.dynamical_F)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"=== Total: {total} parameters ===")