import torch
import random
def random_masking(X):
    
    mask_prob = random.uniform(0.01, 0.15)
    mask = (torch.rand_like(X.float()) > mask_prob).float()
    mask = torch.where(X != 0, mask, 1.0)  
    masked_X = X * mask
    seq_len = X.size(1)
    col_indices = torch.arange(seq_len, device=X.device).expand_as(X)
    
    sort_key = torch.where(masked_X != 0, col_indices, seq_len)
    
    sorted_indices = torch.argsort(sort_key, dim=1)
    sorted_X = torch.gather(masked_X, 1, sorted_indices)
    
    return sorted_X.long()   


def find_min_max_nonzero_length(input_tensor):
    mask = input_tensor != 0
    batch_size, seq_len = input_tensor.shape
    
    has_nonzero = mask.any(dim=1)   
    
    if not has_nonzero.any():
        return 0, 0
    
    positions = torch.arange(seq_len, device=input_tensor.device).unsqueeze(0)
    positions = positions.expand(batch_size, -1)
    
    start_positions = positions.masked_fill(~mask, seq_len).min(dim=1)[0]
    
    valid_start_positions = start_positions[has_nonzero]
    
    min_start = valid_start_positions.min().item()
    max_start = valid_start_positions.max().item()
    
    return min_start, max_start


import torch.nn.functional as F


def pad_to_50(tensor):
    
    
    current_len = tensor.size(1)
    if current_len < 50:
        padded = F.pad(tensor, (50 - current_len, 0))  
    else:
        padded = tensor
    return padded

def slide_window(input_tensor):
    min_len, max_len = find_min_max_nonzero_length(input_tensor)
    start = random.randint(min_len, max_len)
    
    
        
    
    part = input_tensor[:,start:50]
    part= pad_to_50(part)
    return part 


def random_substitute(input_tensor, num_items=10000):
    mask = (input_tensor != 0) & (torch.rand_like(input_tensor.float()) < 0.06)

    rand_items = torch.randint(1, num_items, input_tensor.shape, device=input_tensor.device)

    return torch.where(mask, rand_items, input_tensor)


def random_augment(input_tensor):
        ops = {
            'delete': random_masking,
            'slide': slide_window,
            'remain': lambda x, **_: x.clone(),
            'substitute': random_substitute
        }
        
        aug1 = torch.randint(0, 2, (1,)).item()
        op = [ 'slide', 'remain']
        #op = ['delete', 'remain']
        #op = [ 'slide', 'remain']
        op_1=op[aug1]
        op.pop(aug1)
        #aug2 = torch.randint(0, 2, (1,)).item()
        #op_2=op[aug2]
        op_2=op[0]
        
        
        return ops[op_1](input_tensor),ops[op_2](input_tensor)

