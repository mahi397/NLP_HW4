import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle
import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt', quiet=True)
from transformers import T5TokenizerFast

PAD_IDX = 0
TOKENIZER = None # Will be initialized by T5Dataset

def read_db_schema(schema_path):
    '''
    Reads and parses the database schema file into a compact string.
    '''
    with open(schema_path, 'r') as f:
        lines = f.readlines()

    schema_str = ""
    current_table = None
    columns = []

    for line in lines:
        line = line.strip()
        if not line:
            # If we hit a blank line and have a table, format and append it
            if current_table and columns:
                schema_str += f"{current_table} ( {', '.join(columns)} ) "
            current_table = None
            columns = []
        elif not line.startswith(" ") and not current_table:
            # This is a new table name
            current_table = line
        elif line.startswith(" ") and current_table:
            # This is a column for the current table
            columns.append(line)

    # Add the last table if the file doesn't end with a newline
    if current_table and columns:
        schema_str += f"{current_table} ( {', '.join(columns)} )"
    
    # This will be a compact string like: "airline ( col1, col2 ) restriction ( colA, colB ) ..."
    return schema_str.strip()

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.
        '''
        global TOKENIZER
        if TOKENIZER is None:
            TOKENIZER = T5TokenizerFast.from_pretrained('google-t5/t5-small')
            if TOKENIZER.pad_token is None:
                TOKENIZER.add_special_tokens({'pad_token': '[PAD]'})
        
        self.tokenizer = TOKENIZER
        self.split = split
        
        # Load the parsed and minified database schema
        self.schema = read_db_schema(os.path.join(data_folder, 'flight_database.schema'))
        
        self.data = self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        nl_path = os.path.join(data_folder, f"{split}.nl")
        sql_path = os.path.join(data_folder, f"{split}.sql")

        with open(nl_path, 'r') as f:
            nl_lines = [line.strip() for line in f.readlines()]
        
        sql_lines = None
        if os.path.exists(sql_path):
            with open(sql_path, 'r') as f:
                sql_lines = [line.strip() for line in f.readlines()]

        # For Q4 Statistics
        if split in ['train', 'dev']:
            self.calculate_statistics(nl_lines, sql_lines, tokenizer, split)

        processed_data = []

        for i, nl in enumerate(nl_lines):
            
            # This prompt now includes the minified schema
            prompt = f"Translate the following natural language question into a SQL query, using the provided database schema.\n"
            prompt += f"DB Schema:\n{self.schema}\n\n"
            prompt += f"Question:\n{nl}\n\n"
            prompt += f"SQL:" # The model will start generating after this
            
            encoder_input = prompt
            
            # Tokenize input (natural language + schema)
            encoder_tokenized = tokenizer(encoder_input, return_tensors="pt", max_length=512, truncation=True)
            
            item = {
                'encoder_ids': encoder_tokenized.input_ids.squeeze(), # Squeeze to remove batch dim
                'encoder_mask': encoder_tokenized.attention_mask.squeeze()
            }

            if sql_lines:
                sql = sql_lines[i]
                decoder_tokenized = tokenizer(sql, return_tensors="pt", max_length=512, truncation=True)
                
                decoder_input_ids = torch.cat(
                    [torch.tensor([tokenizer.pad_token_id]), decoder_tokenized.input_ids.squeeze()[:-1]]
                )
                decoder_target_ids = decoder_tokenized.input_ids.squeeze()

                item.update({
                    'decoder_ids': decoder_input_ids,
                    'decoder_targets': decoder_target_ids
                })
            
            processed_data.append(item)
            
        return processed_data

    def calculate_statistics(self, nl_lines, sql_lines, tokenizer, split):
        print(f"\n--- Calculating Statistics for '{split}' set ---")
        
        nl_lengths = []
        sql_lengths = []
        nl_vocab = Counter()
        sql_vocab = Counter()

        prefix_prompt = f"Translate...DB Schema:\n{self.schema}\n\nQuestion:\n"
        
        for nl in nl_lines:
            full_prompt = prefix_prompt + nl + "\n\nSQL:"
            tokens = tokenizer.tokenize(full_prompt)
            nl_lengths.append(len(tokens))
            nl_vocab.update(tokens)
            
        for sql in sql_lines:
            tokens = tokenizer.tokenize(sql)
            sql_lengths.append(len(tokens))
            sql_vocab.update(tokens)

        print(f"Number of examples: {len(nl_lines)}")
        print(f"Mean sentence length (with minified schema prompt): {np.mean(nl_lengths):.2f}")
        print(f"Mean SQL query length: {np.mean(sql_lengths):.2f}")
        print(f"Vocabulary size (natural language + minified schema): {len(nl_vocab)}")
        print(f"Vocabulary size (SQL): {len(sql_vocab)}")
        print(f"--- End of Statistics for '{split}' set ---\n")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation.
    '''
    encoder_ids_list = [item['encoder_ids'] for item in batch]
    encoder_mask_list = [item['encoder_mask'] for item in batch]
    decoder_ids_list = [item['decoder_ids'] for item in batch]
    decoder_targets_list = [item['decoder_targets'] for item in batch]
    
    encoder_ids = pad_sequence(encoder_ids_list, batch_first=True, padding_value=TOKENIZER.pad_token_id)
    encoder_mask = pad_sequence(encoder_mask_list, batch_first=True, padding_value=0) # 0 for mask padding
    decoder_inputs = pad_sequence(decoder_ids_list, batch_first=True, padding_value=TOKENIZER.pad_token_id)
    decoder_targets = pad_sequence(decoder_targets_list, batch_first=True, padding_value=TOKENIZER.pad_token_id)

    initial_decoder_inputs = torch.full((len(batch), 1), TOKENIZER.pad_token_id, dtype=torch.long)
    
    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.
    '''
    encoder_ids_list = [item['encoder_ids'] for item in batch]
    encoder_mask_list = [item['encoder_mask'] for item in batch]

    encoder_ids = pad_sequence(encoder_ids_list, batch_first=True, padding_value=TOKENIZER.pad_token_id)
    encoder_mask = pad_sequence(encoder_mask_list, batch_first=True, padding_value=0)

    initial_decoder_inputs = torch.full((len(batch), 1), TOKENIZER.pad_token_id, dtype=torch.long)

    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    # This function is for the prompting part, not Part 2 (T5)
    train_x, train_y, dev_x, dev_y, test_x = [], [], [], [], []
    # TODO
    return train_x, train_y, dev_x, dev_y, test_x