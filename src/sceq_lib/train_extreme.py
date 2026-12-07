import argparse
from pathlib import Path
import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.autograd as autograd
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from torch_geometric.nn import GATConv

# ==========================================
# 1. 核心配置 (Extreme 模式)
# ==========================================
class Config:
    # 数据集基础路径
    
    # 【修改】：更新为 0502 的输出路径
    
    # 离散极端标签定义
    CLASSES = {
        'Heatwave_75yr_Augmented': 1, 
        'Coldwave_75yr_Augmented': 2, 
        'Precipitation_75yr_Augmented': 3
    }
    NUM_CLASSES = 4 # 包含 0, 1, 2, 3
    
    SEQ_LEN = 24
    N_NODES = 222
    N_FEATURES = 4
    K_NEIGHBORS = 6
    
    LATENT_DIM = 64
    EMBED_DIM = 32
    HIDDEN_DIM = 64
    CLASS_EMBED_DIM = 16
    
    BATCH_SIZE = 32
    LR = 0.0001
    N_EPOCHS = 1500
    N_CRITIC = 5
    GP_LAMBDA = 10.0
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cfg = Config()

# ==========================================
# 2. 数据与构图
# ==========================================
def build_spatial_graph(csv_path, k=cfg.K_NEIGHBORS):
    df = pd.read_csv(csv_path)
    coords = df[['lat', 'lon']].values
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='ball_tree').fit(coords)
    _, indices = nbrs.kneighbors(coords)
    src, dst = [], []
    for i in range(cfg.N_NODES):
        for j in range(1, k+1):
            src.append(i)
            dst.append(indices[i, j])
    return torch.tensor([src, dst], dtype=torch.long)

def load_and_preprocess_data():
    X_all, Y_all = [], []
    for cls_name, cls_label in cfg.CLASSES.items():
        # 在 DATA_DIR 下寻找对应的文件夹
        search_dir = os.path.join(cfg.DATA_DIR, cls_name)
        if not os.path.exists(search_dir):
            search_dir = os.path.join(cfg.DATA_DIR, cls_name.replace("_75yr_Augmented", ""))
        files = glob.glob(os.path.join(search_dir, "*.npy"))
        for f in files:
            X_all.append(np.load(f))
            Y_all.append(cls_label)
            
    if not X_all:
        print("⚠️ 未找到极端数据集，请检查路径。")
        return None, None
        
    X_all = np.array(X_all)
    Y_all = np.array(Y_all)
    X_train, _, Y_train, _ = train_test_split(X_all, Y_all, test_size=0.2, random_state=42, stratify=Y_all)
    
    X_train_reshaped = X_train.reshape(-1, cfg.N_FEATURES)
    
    # 【重要保留】：对降水数据(索引3)进行 log(x+1) 变换，解决厚尾分布学习塌陷问题
    X_train_reshaped[:, 3] = np.log1p(X_train_reshaped[:, 3])
    
    scaler = MinMaxScaler((-1, 1))
    scaler.fit(X_train_reshaped)
    
    X_train_scaled = scaler.transform(X_train_reshaped).reshape(X_train.shape)
    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train_scaled), torch.LongTensor(Y_train)), batch_size=cfg.BATCH_SIZE, shuffle=True, drop_last=True)
    return train_loader, scaler

# ==========================================
# 3. 网络结构
# ==========================================
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.class_embedding = nn.Embedding(cfg.NUM_CLASSES, cfg.CLASS_EMBED_DIM)
        self.init_proj = nn.Linear(cfg.LATENT_DIM + cfg.CLASS_EMBED_DIM, cfg.N_NODES * cfg.HIDDEN_DIM)
        self.input_embedding = nn.Linear(cfg.N_FEATURES, cfg.EMBED_DIM)
        self.gat = GATConv(cfg.EMBED_DIM, cfg.HIDDEN_DIM, heads=2, concat=False)
        self.gru_cell = nn.GRUCell(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM)
        self.output_proj = nn.Linear(cfg.HIDDEN_DIM, cfg.N_FEATURES)
        self.act = nn.Tanh()

    def forward(self, z, edge_index, c):
        bs = z.shape[0]
        c_emb = self.class_embedding(c)
        cond = torch.cat([z, c_emb], dim=1)
        h = self.init_proj(cond).view(bs * cfg.N_NODES, cfg.HIDDEN_DIM)
        curr_x = torch.zeros(bs * cfg.N_NODES, cfg.N_FEATURES).to(z.device) # 独立极端事件，冷启动
        outs = []
        edge_idx_b = edge_index.repeat(1, bs) + torch.arange(bs, device=z.device).repeat_interleave(edge_index.size(1)) * cfg.N_NODES
        for t in range(cfg.SEQ_LEN):
            x_emb = torch.relu(self.input_embedding(curr_x))
            h_spat = torch.relu(self.gat(x_emb, edge_idx_b))
            h = self.gru_cell(h_spat, h)
            out = self.output_proj(h)
            outs.append(out)
            curr_x = out
        return self.act(torch.stack(outs, 0).view(cfg.SEQ_LEN, bs, cfg.N_NODES, cfg.N_FEATURES).permute(1, 0, 2, 3))

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.class_embedding = nn.Embedding(cfg.NUM_CLASSES, cfg.CLASS_EMBED_DIM)
        self.gat = GATConv(cfg.N_FEATURES + cfg.CLASS_EMBED_DIM, cfg.HIDDEN_DIM, heads=2, concat=False)
        self.gru = nn.GRU(cfg.N_NODES * cfg.HIDDEN_DIM, cfg.HIDDEN_DIM, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(cfg.HIDDEN_DIM * 2, 1)

    def forward(self, x, edge_index, c):
        bs, seq = x.size(0), x.size(1)
        c_emb = self.class_embedding(c).view(bs, 1, 1, -1).expand(bs, seq, cfg.N_NODES, -1)
        x_in = torch.cat([x, c_emb], dim=-1)
        g_outs = []
        edge_idx_b = edge_index.repeat(1, bs) + torch.arange(bs, device=x.device).repeat_interleave(edge_index.size(1)) * cfg.N_NODES
        for t in range(seq):
            x_t = x_in[:, t, :, :].reshape(-1, x_in.size(-1))
            spat_feat = torch.relu(self.gat(x_t, edge_idx_b)).view(bs, -1)
            g_outs.append(spat_feat)
        gru_o, _ = self.gru(torch.stack(g_outs, 1))
        return self.fc(gru_o[:, -1, :])

def compute_gradient_penalty(D, real, fake, edge, c):
    alpha = torch.rand(real.size(0), 1, 1, 1).to(cfg.DEVICE)
    interpolates = (alpha * real + ((1 - alpha) * fake)).requires_grad_(True)
    
    # 临时禁用 CuDNN 以支持 GRU 二阶求导
    with torch.backends.cudnn.flags(enabled=False):
        d_out = D(interpolates, edge, c)
        
    grads = autograd.grad(d_out, interpolates, torch.ones(d_out.shape).to(cfg.DEVICE), 
                          create_graph=True, retain_graph=True, only_inputs=True)[0]
    return ((grads.reshape(grads.size(0), -1).norm(2, dim=1) - 1) ** 2).mean()

# ==========================================
# 4. 训练循环与双轨断点保护
# ==========================================
def train_extreme(dataloader, edge_index):
    G = Generator().to(cfg.DEVICE)
    D = Discriminator().to(cfg.DEVICE)
    opt_G = torch.optim.Adam(G.parameters(), lr=cfg.LR, betas=(0.5, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=cfg.LR, betas=(0.5, 0.9))
    
    start_epoch = 0
    ckpt_latest_path = os.path.join(cfg.MODEL_PATH, "gnn_cgan_extreme_latest.pth")
    
    # 恢复最新断点逻辑
    if os.path.exists(ckpt_latest_path):
        print(f"⏳ 发现 Extreme 最新历史断点: {ckpt_latest_path}")
        checkpoint = torch.load(ckpt_latest_path, map_location=cfg.DEVICE)
        G.load_state_dict(checkpoint['G_state_dict'])
        D.load_state_dict(checkpoint['D_state_dict'])
        opt_G.load_state_dict(checkpoint['opt_G_state_dict'])
        opt_D.load_state_dict(checkpoint['opt_D_state_dict'])
        start_epoch = checkpoint['epoch']
        print(f"🔄 成功恢复训练！将从 Epoch {start_epoch + 1} 继续...")
    else:
        print("🚀 未检测到断点，开始全新 Extreme 训练...")

    G.train(); D.train()
    
    for epoch in range(start_epoch, cfg.N_EPOCHS):
        d_loss_val = g_loss_val = 0.0
        
        for i, (real, c) in enumerate(dataloader):
            real, c = real.to(cfg.DEVICE), c.to(cfg.DEVICE)
            bs = real.size(0)
            
            # Train D
            opt_D.zero_grad()
            z = torch.randn(bs, cfg.LATENT_DIM).to(cfg.DEVICE)
            fake = G(z, edge_index, c)
            d_loss = -torch.mean(D(real, edge_index, c)) + torch.mean(D(fake.detach(), edge_index, c)) + cfg.GP_LAMBDA * compute_gradient_penalty(D, real, fake, edge_index, c)
            d_loss.backward()
            opt_D.step()
            d_loss_val = d_loss.item()
            
            # Train G
            if i % cfg.N_CRITIC == 0:
                opt_G.zero_grad()
                gen_imgs = G(torch.randn(bs, cfg.LATENT_DIM).to(cfg.DEVICE), edge_index, c)
                g_loss = -torch.mean(D(gen_imgs, edge_index, c))
                g_loss.backward()
                opt_G.step()
                g_loss_val = g_loss.item()
                
            # 实时终端动态刷新
            print(f"\r[Extreme] Epoch [{epoch+1}/{cfg.N_EPOCHS}] | Batch [{i+1}/{len(dataloader)}] | D_Loss: {d_loss_val:.4f} | G_Loss: {g_loss_val:.4f}", end="", flush=True)
            
        print() # Epoch 结束换行
        
        # 准备断点数据包
        checkpoint_dict = {
            'epoch': epoch + 1,
            'G_state_dict': G.state_dict(),
            'D_state_dict': D.state_dict(),
            'opt_G_state_dict': opt_G.state_dict(),
            'opt_D_state_dict': opt_D.state_dict()
        }

        # 【常规保护】：每 5 轮或结束时，覆盖保存 latest 断点
        if (epoch + 1) % 5 == 0 or (epoch + 1) == cfg.N_EPOCHS:
            torch.save(checkpoint_dict, ckpt_latest_path)
            
        # 【新增：里程碑保护】：每 50 轮额外独立保存一次，不被覆盖
        if (epoch + 1) % 50 == 0:
            milestone_path = os.path.join(cfg.MODEL_PATH, f"gnn_cgan_extreme_epoch_{epoch+1}.pth")
            torch.save(checkpoint_dict, milestone_path)
            print(f"💾 [里程碑存档] 已额外保存模型权重至: gnn_cgan_extreme_epoch_{epoch+1}.pth")

def main():
    parser = argparse.ArgumentParser(description="Train the extreme GNN-cGAN.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--sites", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg.DATA_DIR = args.data_dir
    cfg.STATIC_CSV = args.sites
    cfg.SAVE_DIR = args.output
    cfg.MODEL_PATH = args.output / "checkpoints"
    cfg.MODEL_PATH.mkdir(parents=True, exist_ok=True)
    edge_index = build_spatial_graph(cfg.STATIC_CSV).to(cfg.DEVICE)
    train_loader, scaler = load_and_preprocess_data()
    if train_loader: train_extreme(train_loader, edge_index)

if __name__ == "__main__":
    main()
