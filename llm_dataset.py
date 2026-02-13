import json 
from torch.utils.data import Dataset
import torch
import os


os.environ["TOKENIZERS_PARALLELISM"] = "false"
#写类
class PretrainDataset(Dataset):
    def __init__(self, data_path , tokenizer , max_length = 512):
        super().__init__()
        self.data_path = data_path
        self.tokenizer = tokenizer  
        self.max_length = max_length
        self.samples = self.load_data(data_path)


#dataset方法
    def load_data(self , data_path):
        samples = []
        with open(data_path , "r" , encoding = "utf-8") as f:
            for line_num, line in enumerate(f, 1):
                # 提取每一行内容放到sample
                data = json.loads(line.strip())
                samples.append(data)
        return samples
    
#_len_

    def __len__(self):
        return len(self.samples)

#_getitem_

    def __getitem__(self , idx):
        sample = self.samples[idx]
        encoding  = self.tokenizer(
           str(sample["text"]),
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt" 
        )

        input_ids = encoding.input_ids.squeeze()
        loss_mask = input_ids != self.tokenizer.pad_token_id

        X = torch.tensor(input_ids[: -1] , dtype= torch.long)
        Y = torch.tensor(input_ids[1:] , dtype = torch.long)
        loss_mask = torch.tensor(loss_mask[1: ] , dtype = torch.long)

        return X , Y , loss_mask
