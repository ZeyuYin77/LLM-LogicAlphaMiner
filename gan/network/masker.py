import torch
from torch import nn
from torch.nn import functional as F

import numpy as np

from gan.utils.builder import Builders


class NetM(nn.Module):
    def __init__(
        self,
        max_len = 20,
        size_action = 48,

    ):
        super().__init__()
        self.max_len = max_len
        self.size_action = size_action

    def forward(self, x: torch.Tensor, prefills=None):
        # x: (bs, seq_len, 48)

        device = x.device
        bs,seq_len,n_actions = x.shape
        blds = Builders(bs,max_len=seq_len,n_actions=n_actions)
        if prefills is None:
            prefills = [[] for _ in range(bs)]
        prefills = [list(p) for p in prefills]
        if len(prefills) != bs:
            raise ValueError(f"prefills batch mismatch: {len(prefills)} vs {bs}")
        prefills = [p[:seq_len] for p in prefills]
        prefill_lens = [len(p) for p in prefills]

        masks = torch.zeros(bs,seq_len,n_actions).to(device)
        masked_x = torch.zeros(bs,seq_len,n_actions).to(device)
        # prev_select = None
        for i in range(seq_len):

            # get masks
            if i<=self.max_len:
                mask = blds.get_valid_op()# (bs, n_actions)
            else:
                mask = np.zeros([bs, n_actions],dtype=bool)
                mask[:,n_actions-1] = True # the last one is sep

            mask_tensor = torch.from_numpy(mask).to(device)
            masks[:,i,:] = mask_tensor

            # get onehot and push to builders
            logit = x[:,i,:]
            masked_step = logit.clone()
            masked_step[~mask_tensor] = -1e8
            select = []
            for b in range(bs):
                if i < prefill_lens[b]:
                    action = int(prefills[b][i])
                else:
                    action = int(masked_step[b].argmax().item())
                if not mask[b, action]:
                    valid_actions = np.flatnonzero(mask[b])
                    action = int(valid_actions[-1])
                select.append(action)
            blds.add_token(np.array(select))

            # get masked_x
            masked_x[:,i,:] = masked_step


        return masked_x,masks,blds
