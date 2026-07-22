import sympy as sp
import numpy as np
import torch
import torch.nn as nn
import copy
from model._abstract_model import SequentialRecModel
from model._modules import FeedForward, LayerNorm
from aug_back import slide_window
from VICReg import VICLoss
import torch.nn.functional as F
import math

class FFN(nn.Module):
    def __init__(self):
        super(FFN, self).__init__()
        hidden_size = 64
        inner_size = int(128)
        self.dense_1 = nn.Linear(hidden_size, inner_size)
        self.intermediate_act_fn = self.get_hidden_act("gelu")
        self.dense_2 = nn.Linear(inner_size, hidden_size)
        self.LayerNorm = LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(0.4)

    def get_hidden_act(self, act):
        ACT2FN = {
            "gelu": self.gelu,
            "relu": F.relu,
            "swish": self.swish,
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
        }
        return ACT2FN[act]

    def gelu(self, x):
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

    def swish(self, x):
        return x * torch.sigmoid(x)

    def forward(self, input_tensor):
        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)
        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states

class UniCon_TV(SequentialRecModel):
    def __init__(self, args):
        super(UniCon_TV, self).__init__(args)
        self.name = 'unicon_tv'
        self.args = args
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.reg_weight = args.reg_weight
        self.item_encoder = NVRecEncoder(args)
        self.gamma = 1e-10
        self.mask_default = self.mask_correlated_samples(batch_size=self.batch_size)
        self.tau = args.tau
        self.ssl = args.ssl
        self.sim = args.sim
        self.lmd_sem = args.lmd_sem
        self.lmd = args.lmd
        self.aug_nce_fct = nn.CrossEntropyLoss()
        
        self.base_ncl_weight = getattr(args, 'geo_alpha', 0.15)
        self.base_cl_weight = getattr(args, 'geo_beta', 0.000001)
        
        self.register_buffer('prev_ratio', torch.tensor(0.0))
        self.register_buffer('ncl_scaler', torch.tensor(1.0))
        self.register_buffer('cl_scaler', torch.tensor(1.0))
        
        self.pid_eta = getattr(args, 'pid_eta', 0.01) 
        self.range = getattr(args, 'range', 0.1) 
        self.scale_min = 1-self.range
        self.scale_max = 1+self.range

        self.apply(self.init_weights)
        if self.data_name =='LastFM' or 'Yelp':
            self.pos = False
        else:
            self.pos = True
    def info_nce(self, z_i, z_j, temp, batch_size, sim='dot'):
        N = 2 * batch_size
        z = torch.cat((z_i, z_j), dim=0)
        
        if sim == 'cos':
            sim = nn.functional.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2) / temp
        elif sim == 'dot':
            sim = torch.mm(z, z.T) / temp
    
        sim_i_j = torch.diag(sim, batch_size)
        sim_j_i = torch.diag(sim, -batch_size)
    
        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        if batch_size != self.batch_size:
            mask = self.mask_correlated_samples(batch_size)
        else:
            mask = self.mask_default
        negative_samples = sim[mask].reshape(N, -1)
    
        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        return logits, labels

    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N), dtype=bool)
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        return mask

    def get_sequence_emb(self, sequence, pos_emb=True):
        item_embeddings = self.item_embeddings(sequence)
        if pos_emb:
            seq_length = sequence.size(1)
            position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
            position_ids = position_ids.unsqueeze(0).expand_as(sequence)
            position_embeddings = self.position_embeddings(position_ids)
            sequence_emb = item_embeddings + position_embeddings
        else:
            sequence_emb = item_embeddings
        
        sequence_emb = self.dropout(self.LayerNorm(sequence_emb))
        return sequence_emb

    def forward(self, input_ids, user_ids=None, all_sequence_output=False, inference=False):
        ori_sequence_emb = self.get_sequence_emb(input_ids, self.pos)
        aug_seq = slide_window(input_ids)
        aug_sequence_emb = self.get_sequence_emb(aug_seq, self.pos)

        sequence_emb = self.get_sequence_emb(input_ids, self.pos)
        pad_mask = (input_ids == 0)
        
        item_encoded_layers = self.item_encoder([sequence_emb, pad_mask], 
                                                output_all_encoded_layers=True,
                                                inference=inference)
        
        if all_sequence_output:
            sequence_output = item_encoded_layers
        else:
            sequence_output = item_encoded_layers[-1]

        return sequence_output, ori_sequence_emb, aug_sequence_emb

    def orthogonal_regularization(self, B, weight=1.0):
        B_real = B[:, :, 0]
        B_imag = B[:, :, 1]

        def ortho_loss(matrix):
            matrix = nn.functional.normalize(matrix, p=2, dim=1)
            gram = matrix @ matrix.T
            I = torch.eye(matrix.size(0), device=matrix.device, dtype=matrix.dtype)
            return ((gram - I) ** 2).sum()

        loss_real = ortho_loss(B_real)
        loss_imag = ortho_loss(B_imag)
        return weight * (loss_real + loss_imag)

    def calc_geometric_states(self, z_unif, z_align_1, z_align_2=None):
        z_unif = F.normalize(z_unif, p=2, dim=-1)
        z_align_1 = F.normalize(z_align_1, p=2, dim=-1)
        if z_align_2 is not None:
            z_align_2 = F.normalize(z_align_2, p=2, dim=-1)

        if z_unif.size(0) > 1:
            dist_sq = torch.pdist(z_unif, p=2).pow(2)
            loss_unif = dist_sq.mul(-2.0).exp().mean().log()
        else:
            loss_unif = torch.tensor(0.0, device=z_unif.device)

        if z_align_2 is not None:
            loss_align = (z_align_1 - z_align_2).norm(p=2, dim=1).pow(2).mean()
        else:
            loss_align = torch.tensor(0.0, device=z_align_1.device)

        return loss_unif.detach(), loss_align.detach()

    def calculate_loss(self, input_ids, answers, neg_answers, same_target, user_ids):    
        seq_output, ori_emb, aug_emb = self.forward(input_ids)
        
        seq_output_final = seq_output[:, -1, :] 
        
        item_emb = self.item_embeddings.weight
        logits = torch.matmul(seq_output_final, item_emb.transpose(0, 1))
        loss_ce = nn.CrossEntropyLoss()(logits, answers)
        
        ortho_reg = 0.0
        for block in self.item_encoder.blocks:
            basis = block.layer.basis 
            ortho_reg += self.orthogonal_regularization(basis, weight=self.reg_weight)
        
        ori_loss = loss_ce + ortho_reg

        loss_cl_raw = torch.tensor(0.0, device=input_ids.device)
        aug_seq_output_final = None 

        if self.ssl in ['us', 'un']:
            aug_seq_output, _, _ = self.forward(input_ids)
            aug_seq_output_final = aug_seq_output[:, -1, :]
            
            nce_logits, nce_labels = self.info_nce(seq_output_final, aug_seq_output_final, temp=self.tau,
                                                 batch_size=input_ids.shape[0], sim=self.sim)
            loss_cl_raw += self.lmd * self.aug_nce_fct(nce_logits, nce_labels)

        if self.ssl in ['us', 'su']:
            sem_aug = same_target
            sem_aug_seq_output, _, _ = self.forward(sem_aug)
            sem_aug_seq_output_final = sem_aug_seq_output[:, -1, :]
            
            if aug_seq_output_final is None:
                aug_seq_output_final = sem_aug_seq_output_final

            sem_nce_logits, sem_nce_labels = self.info_nce(seq_output_final, sem_aug_seq_output_final, temp=self.tau,
                                                         batch_size=input_ids.shape[0], sim=self.sim)
            loss_cl_raw += self.lmd_sem * self.aug_nce_fct(sem_nce_logits, sem_nce_labels)
            
        if self.ssl == 'us_x':
            aug_seq_output, _, _ = self.forward(input_ids)
            aug_seq_output_final = aug_seq_output[:, -1, :]
            
            sem_aug = same_target
            sem_aug_seq_output, _, _ = self.forward(sem_aug)
            sem_aug_seq_output_final = sem_aug_seq_output[:, -1, :]
            
            sem_nce_logits, sem_nce_labels = self.info_nce(aug_seq_output_final, sem_aug_seq_output_final, temp=self.tau,
                                                         batch_size=input_ids.shape[0], sim=self.sim)
            loss_cl_raw += self.lmd_sem * self.aug_nce_fct(sem_nce_logits, sem_nce_labels)
            
        ncl_loss_fct = VICLoss()
        loss_ncl_raw = ncl_loss_fct(ori_emb, aug_emb)

        if self.training: 
            state_unif, state_align = self.calc_geometric_states(
                z_unif=seq_output_final,
                z_align_1=seq_output_final, 
                z_align_2=aug_seq_output_final
            )

            unif_potential = torch.exp(state_unif)
            curr_ratio = unif_potential / (state_align + 1e-7)

            if self.prev_ratio == 0.0:
                delta_ratio = 0.0
            else:
                delta_ratio = curr_ratio - self.prev_ratio

            adjustment = self.pid_eta * delta_ratio
            
            new_ncl_scaler = self.ncl_scaler + adjustment
            new_cl_scaler = self.cl_scaler - adjustment
            
            self.ncl_scaler.data = torch.clamp(new_ncl_scaler, self.scale_min, self.scale_max)
            self.cl_scaler.data = torch.clamp(new_cl_scaler, self.scale_min, self.scale_max)
            
            self.prev_ratio.data = curr_ratio

        final_ncl_weight = self.base_ncl_weight * self.ncl_scaler
        final_cl_weight = self.base_cl_weight * self.cl_scaler

        total_loss = ori_loss + final_cl_weight * loss_cl_raw + final_ncl_weight * loss_ncl_raw
        
        return total_loss

class NVRecEncoder(nn.Module):
    def __init__(self, args):
        super(NVRecEncoder, self).__init__()
        self.args = args
        block = NVRecBlock(args)
        self.blocks = nn.ModuleList([copy.deepcopy(block) for _ in range(args.num_hidden_layers)])
        
    def forward(self, hidden_states, output_all_encoded_layers=False, inference=False):
        hidden_states, pad_mask = hidden_states
        all_encoder_layers = [ hidden_states ]

        for layer_module in self.blocks:
            hidden_states[pad_mask] = 0.0
            hidden_states = layer_module(hidden_states, inference)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)

        return all_encoder_layers

class NVRecBlock(nn.Module):
    def __init__(self, args):
        super(NVRecBlock, self).__init__()
        self.layer = NVRecLayer(args)
        self.feed_forward = FeedForward(args)

    def forward(self, hidden_states, inference=False):
        layer_output = self.layer(hidden_states, inference)
        feedforward_output = self.feed_forward(layer_output)
        return feedforward_output

class NVRecLayer(nn.Module):
    def __init__(self, args):
        super(NVRecLayer, self).__init__()
        self.args = args
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.seq_len = self.args.max_seq_length
        self.K = 50
        self.pad_seq_len = self.seq_len + self.K - 1
        
        if args.M > 0:
            self.basis = nn.Parameter(torch.randn(args.M, self.K+1, 2, dtype=torch.float32) * 1e-3)
            self.c_t = nn.Parameter(torch.randn(self.pad_seq_len, args.M, dtype=torch.float32) * 1e-3)
        else:
            self.basis = torch.stack([torch.eye(self.seq_len+1), torch.zeros(self.seq_len+1,self.seq_len+1)], dim=2).cuda()
            self.c_t = nn.Parameter(torch.randn(self.pad_seq_len, self.seq_len+1, dtype=torch.float32) * 1e-3)

        self.mask = torch.ones(self.pad_seq_len, self.seq_len, 2).cuda()
        self.mask[self.seq_len:] = 0

        self.func_H = None
        self.gft, self.igft, self.L = self.tranform_matrix()
            
    def adjacency_matrix(self):
        A = torch.zeros((self.pad_seq_len, self.pad_seq_len))
        A[0, -1] = 1
        A[1:, :-1].fill_diagonal_(1)
        return A.cuda()
    
    def tranform_matrix(self):
        A = self.adjacency_matrix()
        lmd, igft_matrix = torch.linalg.eig(A)
        L = torch.stack([lmd ** i for i in range(self.K+1)], dim=1)
        return torch.linalg.inv(igft_matrix), igft_matrix, L
    
    def pad_tensor(self, tensor):
        pad_item = torch.zeros_like(tensor[:, :self.K-1, :])
        return torch.cat([tensor, pad_item], axis=1)
    
    def calculate_func_H(self):
        B = torch.view_as_complex(self.basis)
        H = self.c_t.to(torch.complex64) @ (B/torch.norm(B, p=2, dim=1, keepdim=True))
        L = self.L
        F = self.igft * (H @ L.T)
        func_H = F @ self.gft
        self.func_H = torch.real(func_H)
        
    def forward(self, input_tensor, inference=False):
        _, seq_len, _ = input_tensor.shape
        padded_tensor = self.pad_tensor(input_tensor)

        if inference:
            x = self.func_H @ padded_tensor
            
        else:
            x_tilde = self.gft @ padded_tensor.to(torch.complex64)
            B = torch.view_as_complex(self.basis)
            H = self.c_t.to(torch.complex64) @ (B/torch.norm(B, p=2, dim=1, keepdim=True))
            L = self.L
            F = self.igft * (H @ L.T)
            x = F @ x_tilde
            x = torch.real(x)
        
        x = x[:, :seq_len, :]
        hidden_states = self.out_dropout(x) 
        hidden_states = hidden_states + input_tensor
        hidden_states = self.LayerNorm(hidden_states)

        return hidden_states