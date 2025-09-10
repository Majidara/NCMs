# -*- coding: utf-8 -*-
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# =================== Setup ===================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on: {device}")

# Directories
input_dir  = '/home/majidara/Boris_Project/data'
output_dir = '/home/majidara/Boris_Project/results2'
os.makedirs(output_dir, exist_ok=True)

# Hyperparameters
U_size,  U23_size, U34_size, Utr_size = 64, 16, 16, 16
GEN_HID, GEN_LAY                    = 128, 3
DIS_HID, DIS_LAY                    = 128, 3
STAGE_EPOCHS, NUM_EPOCHS, SAMPLE_SIZE = 100, 5000, 100000
BATCH_SIZE                          = 1024

# =================== Load & preprocess ===================
cols = ['timing7c','death','era','hospsxteach','HQOCLASS','ageg85','PX_TYPE']
df   = pd.read_csv(os.path.join(input_dir,'eocdat4sx.csv'), usecols=cols).dropna()

# **(CHANGE #1)** keep timing7c unchanged — do NOT binarize
# df['timing7c'] = (df['timing7c'] < 2).astype(int)

tX  = torch.tensor(df['timing7c'].values,      dtype=torch.long, device=device)
tY  = torch.tensor(df['death'].values,         dtype=torch.long, device=device)
tZ1 = torch.tensor(df['era'].values,           dtype=torch.long, device=device)
tZ2 = torch.tensor(df['hospsxteach'].values,   dtype=torch.long, device=device)
tZ3 = torch.tensor(df['HQOCLASS'].values,      dtype=torch.long, device=device)
tZ4 = torch.tensor(df['ageg85'].values,        dtype=torch.long, device=device)
tZ5 = torch.tensor(df['PX_TYPE'].values,       dtype=torch.long, device=device)
num_samples = tX.size(0)
print(f"Num samples: {num_samples}")

# Map to indices & dims
dims = {}
for name, tensor in [('Z1',tZ1),('Z2',tZ2),('Z3',tZ3),('Z4',tZ4),('Z5',tZ5),('X',tX),('Y',tY)]:
    vals, idx       = torch.unique(tensor, sorted=True, return_inverse=True)
    dims[name]      = vals.numel()
    globals()[f"{name}_idx"] = idx

# One-hot for evaluation
Z1_oh_full = F.one_hot(Z1_idx, dims['Z1']).float().to(device)
Z2_oh_full = F.one_hot(Z2_idx, dims['Z2']).float().to(device)
Z3_oh_full = F.one_hot(Z3_idx, dims['Z3']).float().to(device)
Z4_oh_full = F.one_hot(Z4_idx, dims['Z4']).float().to(device)
Z5_oh_full = F.one_hot(Z5_idx, dims['Z5']).float().to(device)
X_oh_full  = F.one_hot(X_idx,  dims['X']).float().to(device)
Y_idx_full = Y_idx

# =================== Noise sampling ===================
gumbel = torch.distributions.Gumbel(0.,1.)
Uz1 = gumbel.sample((num_samples, U_size)).to(device)
Uz2 = gumbel.sample((num_samples, U_size)).to(device)
Uz3 = gumbel.sample((num_samples, U_size)).to(device)
Uz4 = gumbel.sample((num_samples, U_size)).to(device)
Uz5 = gumbel.sample((num_samples, U_size)).to(device)
Uy  = gumbel.sample((num_samples, U_size)).to(device)
U23 = gumbel.sample((num_samples, U23_size)).to(device)
U34 = gumbel.sample((num_samples, U34_size)).to(device)
Utr = gumbel.sample((num_samples, Utr_size)).to(device)

# =================== Model constructors ===================
def make_mlp(in_dim, out_dim):
    layers = [nn.Linear(in_dim, GEN_HID), nn.ReLU()]
    for _ in range(GEN_LAY-2):
        layers += [nn.Linear(GEN_HID, GEN_HID), nn.ReLU()]
    layers.append(nn.Linear(GEN_HID, out_dim))
    return nn.Sequential(*layers)

generators = {
    'Z1': make_mlp(U_size,                    dims['Z1']).to(device),
    'Z2': make_mlp(U_size+U23_size,           dims['Z2']).to(device),
    'Z4': make_mlp(U_size+U34_size,           dims['Z4']).to(device),
    'Z3': make_mlp(dims['Z4']+U_size+U23_size+U34_size, dims['Z3']).to(device),
    'Z5': make_mlp(dims['Z4']+U_size,          dims['Z5']).to(device),
    'X' : make_mlp(dims['Z1']+dims['Z2']+dims['Z3']+dims['Z5']+Utr_size, dims['X']).to(device),
    'Y' : make_mlp(dims['X'] + sum(dims[k] for k in ['Z1','Z2','Z3','Z4','Z5']) + U_size,
                   dims['Y']).to(device)
}

disc_dim = sum(dims[k] for k in ['Z1','Z2','Z3','Z4','Z5']) + dims['Y']
D = nn.Sequential(
    nn.Linear(disc_dim, DIS_HID), nn.LeakyReLU(0.2),
    *sum([[nn.Linear(DIS_HID, DIS_HID), nn.LeakyReLU(0.2)] for _ in range(DIS_LAY-2)], []),
    nn.Linear(DIS_HID, 1)
).to(device)

# =================== Helpers ===================
def eval_metrics(model, feat, targ, label):
    model.eval()
    with torch.no_grad():
        preds = model(feat).argmax(1)
    TP = ((preds==targ)&(targ>0)).sum().item()
    TN = ((preds==targ)&(targ==0)).sum().item()
    FP = ((preds>0)&(targ==0)).sum().item()
    FN = ((preds==0)&(targ>0)).sum().item()
    acc  = (TP+TN)/len(targ)
    prec = TP/(TP+FP) if TP+FP else 0
    rec  = TP/(TP+FN) if TP+FN else 0
    f1   = 2*prec*rec/(prec+rec) if prec+rec else 0
    print(f"Stage {label}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}")

def train_stage(model, opt, feat, targ, epochs):
    loader = DataLoader(TensorDataset(feat, targ), batch_size=BATCH_SIZE, shuffle=True)
    for _ in range(epochs):
        model.train()
        for x_b, y_b in loader:
            opt.zero_grad()
            loss = nn.CrossEntropyLoss()(model(x_b), y_b)
            loss.backward()
            opt.step()

def forward_batch(Uz1_b, Uz2_b, Uz3_b, Uz4_b, Uz5_b,
                  U23_b, U34_b, Utr_b, Uy_b, Xb=None):
    tau = 0.5
    pZ1 = F.gumbel_softmax(generators['Z1'](Uz1_b), tau, True)
    pZ2 = F.gumbel_softmax(generators['Z2'](torch.cat([Uz2_b,U23_b],1)), tau, True)
    pZ4 = F.gumbel_softmax(generators['Z4'](torch.cat([Uz4_b,U34_b],1)), tau, True)
    pZ3 = F.gumbel_softmax(
        generators['Z3'](torch.cat([pZ4,Uz3_b,U23_b,U34_b],1)), tau, True)
    pZ5 = F.gumbel_softmax(generators['Z5'](torch.cat([pZ4,Uz5_b],1)), tau, True)
    pX  = F.gumbel_softmax(
        generators['X'](torch.cat([pZ1,pZ2,pZ3,pZ5,Utr_b],1)), tau, True)
    inpY= torch.cat([pX,pZ1,pZ2,pZ3,pZ4,pZ5,Uy_b],1)
    pY  = F.gumbel_softmax(generators['Y'](inpY), tau, True)
    return pZ1, pZ2, pZ3, pZ4, pZ5, pX, pY

# =================== Pre-training stages ===================
stages = ['Z1','Z2','Z4','Z3','Z5','X','Y']
for stage in stages:
    path = os.path.join(output_dir, f"{stage}.pth")
    if stage == 'Z1':
        feat, targ = Uz1, Z1_idx
    elif stage == 'Z2':
        feat, targ = torch.cat([Uz2,U23],1), Z2_idx
    elif stage == 'Z4':
        feat, targ = torch.cat([Uz4,U34],1), Z4_idx
    elif stage == 'Z3':
        with torch.no_grad():
            pZ4_full = F.gumbel_softmax(generators['Z4'](torch.cat([Uz4,U34],1)),0.5,True)
        feat, targ = torch.cat([pZ4_full.detach(),Uz3,U23,U34],1), Z3_idx
    elif stage == 'Z5':
        feat, targ = torch.cat([pZ4_full,Uz5],1), Z5_idx
    elif stage == 'X':
        with torch.no_grad():
            pZ1_,pZ2_,pZ3_,pZ4_,pZ5_,pX_,pY_ = forward_batch(
                Uz1,Uz2,Uz3,Uz4,Uz5,U23,U34,Utr,Uy, X_oh_full
            )
        feat, targ = torch.cat([pZ1_,pZ2_,pZ3_,pZ5_,Utr],1), X_idx
    else:  # 'Y'
        feat, targ = torch.cat([
            X_oh_full, Z1_oh_full, Z2_oh_full,
            Z3_oh_full, Z4_oh_full, Z5_oh_full, Uy
        ],1), Y_idx_full

    if os.path.exists(path):
        generators[stage].load_state_dict(torch.load(path, map_location=device))
        print(f"Loaded {stage} weights.")
    else:
        opt = torch.optim.Adam(generators[stage].parameters())
        train_stage(generators[stage], opt, feat, targ, STAGE_EPOCHS)
        torch.save(generators[stage].state_dict(), path)
        print(f"Saved {stage} weights.")

    eval_metrics(generators[stage], feat, targ, stage)

# =================== Stage 7: joint GAN w/ Y-regularizer ===================
for g in generators.values():
    for p in g.parameters(): p.requires_grad = True
opt_D = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5,0.999))
opt_G = torch.optim.Adam(
    sum([list(g.parameters()) for g in generators.values()], []),
    lr=1e-4, betas=(0.5,0.999)
)

for epoch in range(NUM_EPOCHS):
    idx = torch.randperm(num_samples)[:SAMPLE_SIZE]
    Uz1_b,Uz2_b,Uz3_b,Uz4_b,Uz5_b,U23_b,U34_b,Utr_b,Uy_b = [v[idx] for v in (Uz1,Uz2,Uz3,Uz4,Uz5,U23,U34,Utr,Uy)]
    Xb = X_oh_full[idx]
    real_Z = torch.cat([Z1_oh_full[idx],Z2_oh_full[idx],Z3_oh_full[idx],Z4_oh_full[idx],Z5_oh_full[idx]],1)
    real_Y = F.one_hot(Y_idx_full[idx], dims['Y']).float()

    # Discriminator step
    pZ1,pZ2,pZ3,pZ4,pZ5,pX,pY = forward_batch(
        Uz1_b,Uz2_b,Uz3_b,Uz4_b,Uz5_b,U23_b,U34_b,Utr_b,Uy_b,Xb
    )
    real_vec = torch.cat([real_Z, real_Y],1)
    fake_vec = torch.cat([pZ1,pZ2,pZ3,pZ4,pZ5,pY],1)
    loss_D = 0.5*(
        F.binary_cross_entropy_with_logits(D(real_vec), torch.ones_like(real_vec[:,0:1])) +
        F.binary_cross_entropy_with_logits(D(fake_vec.detach()), torch.zeros_like(fake_vec[:,0:1]))
    )
    opt_D.zero_grad(); loss_D.backward(); opt_D.step()

    # Generator step w/ Y regularizer
    for p in D.parameters(): p.requires_grad = False
    pZ1,pZ2,pZ3,pZ4,pZ5,pX,pY = forward_batch(
        Uz1_b,Uz2_b,Uz3_b,Uz4_b,Uz5_b,U23_b,U34_b,Utr_b,Uy_b,Xb
    )
    fake2   = torch.cat([pZ1,pZ2,pZ3,pZ4,pZ5,pY],1)
    pred2   = D(fake2)
    bce_gan = F.binary_cross_entropy_with_logits(pred2, torch.ones_like(pred2))
    inpY    = torch.cat([pX,pZ1,pZ2,pZ3,pZ4,pZ5,Uy_b],1)
    logitsY = generators['Y'](inpY)
    ce_Y    = nn.CrossEntropyLoss()(logitsY, Y_idx_full[idx]) * 3.0
    loss_G  = bce_gan + ce_Y
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()
    for p in D.parameters(): p.requires_grad = True

    if (epoch+1)%50==0 or epoch==NUM_EPOCHS-1:
        print(f"Adv Epoch {epoch+1}/{NUM_EPOCHS} loss_D={loss_D:.4f} loss_G={loss_G:.4f}")

# =================== Final joint evaluation ===================
with torch.no_grad():
    pZ1,pZ2,pZ3,pZ4,pZ5,pX,pY = forward_batch(
        Uz1,Uz2,Uz3,Uz4,Uz5,U23,U34,Utr,Uy, X_oh_full
    )
    for var, probs, idx_true in zip(
        ['Z1','Z2','Z3','Z4','Z5','Y'],
        [pZ1,pZ2,pZ3,pZ4,pZ5,pY],
        [Z1_idx,Z2_idx,Z3_idx,Z4_idx,Z5_idx,Y_idx]
    ):
        preds = probs.argmax(1)
        TP    = ((preds==idx_true)&(idx_true>0)).sum().item()
        TN    = ((preds==idx_true)&(idx_true==0)).sum().item()
        FP    = ((preds>0)&(idx_true==0)).sum().item()
        FN    = ((preds==0)&(idx_true>0)).sum().item()
        acc   = (TP+TN)/num_samples
        prec  = TP/(TP+FP) if TP+FP else 0
        rec   = TP/(TP+FN) if TP+FN else 0
        f1    = 2*prec*rec/(prec+rec) if prec+rec else 0
        print(f"Joint {var}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}")

# =================== Do-calculation for all levels of X (0–3) ===================
with torch.no_grad():
    # use generated Zs from the full forward
    allZ = torch.cat([pZ1, pZ2, pZ3, pZ4, pZ5], 1)
    for x_val in range(dims['X']):
        do_X = torch.zeros((num_samples, dims['X']), device=device)
        do_X[:, x_val] = 1
        inpY_do = torch.cat([do_X, allZ, Uy], 1)
        probsY  = F.softmax(generators['Y'](inpY_do), dim=1)[:,1]
        print(f"E[Y=1|do(X={x_val})] = {probsY.mean().item():.4f}")
