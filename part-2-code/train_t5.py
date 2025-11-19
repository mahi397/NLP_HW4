import os
import argparse
from tqdm import tqdm
import pickle 

import torch
import torch.nn as nn
import numpy as np
import wandb

from t5_utils import initialize_model, initialize_optimizer_and_scheduler, save_model, load_model_from_checkpoint, setup_wandb
from transformers import GenerationConfig, T5TokenizerFast 
from load_data import load_t5_data
from utils import compute_metrics, save_queries_and_records, compute_records 

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0

def get_args():
    '''
    Arguments for training. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")
    
    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"],
                        help="What optimizer to use")
    # A good learning rate for fine-tuning is crucial
    parser.add_argument('--learning_rate', type=float, default=1e-4) 
    parser.add_argument('--weight_decay', type=float, default=0.01)

    parser.add_argument('--scheduler_type', type=str, default="linear", choices=["none", "cosine", "linear"],
                        help="Whether to use a LR scheduler and what type to use if so")
    parser.add_argument('--num_warmup_epochs', type=int, default=1,
                        help="How many epochs to warm up the learning rate for if using a scheduler")
    # 20 epochs with early stopping should be plenty
    parser.add_argument('--max_n_epochs', type=int, default=20, 
                        help="How many epochs to train the model for")
    parser.add_argument('--patience_epochs', type=int, default=3, 
                        help="If validation performance stops improving, how many epochs should we wait before stopping?")

    parser.add_argument('--use_wandb', action='store_true',
                        help="If set, we will use wandb to keep track of experiments")
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")

    # Data hyperparameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=16)

    args = parser.parse_args()
    return args

def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    best_f1 = -1
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    args.checkpoint_dir = checkpoint_dir
    
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    
    model_sql_path = os.path.join(f'results/t5_{model_type}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_dev.pkl')
    
    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}")

        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(args, model, dev_loader,
                                                                         gt_sql_path, model_sql_path,
                                                                         gt_record_path, model_record_path)
        print(f"Epoch {epoch}: Dev loss: {eval_loss:.4f}, Record F1: {record_f1:.4f}, Record EM: {record_em:.4f}, SQL EM: {sql_em:.4f}")
        print(f"Epoch {epoch}: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

        if args.use_wandb:
            result_dict = {
                'train/loss' : tr_loss,
                'dev/loss' : eval_loss,
                'dev/record_f1' : record_f1,
                'dev/record_em' : record_em,
                'dev/sql_em' : sql_em,
                'dev/error_rate' : error_rate,
            }
            wandb.log(result_dict, step=epoch)

        if record_f1 > best_f1:
            best_f1 = record_f1
            epochs_since_improvement = 0
            save_model(checkpoint_dir, model, best=True) # Save best model
        else:
            epochs_since_improvement += 1

        save_model(checkpoint_dir, model, best=False) # Save latest model

        if epochs_since_improvement >= args.patience_epochs:
            print(f"Stopping early after {epoch+1} epochs due to no improvement in {args.patience_epochs} epochs.")
            break

def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX) # Ignore padding in loss

    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader, desc="Training"):
        optimizer.zero_grad()
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        # Reshape for CrossEntropyLoss (it expects B*T, C)
        loss = criterion(logits.view(-1, logits.size(-1)), decoder_targets.view(-1))
        
        non_pad = decoder_targets != PAD_IDX
        num_tokens = torch.sum(non_pad).item()

        if num_tokens > 0:
            loss.backward()
            optimizer.step()
            if scheduler is not None: 
                scheduler.step()

            with torch.no_grad():
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens

    return total_loss / total_tokens if total_tokens > 0 else 0
        
def eval_epoch(args, model, dev_loader, gt_sql_pth, model_sql_path, gt_record_path, model_record_path):
    '''
    Implementation of the evaluation loop.
    '''
    model.eval()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    
    all_generated_queries = []
    # Get the tokenizer from the dev_loader's dataset
    tokenizer = dev_loader.dataset.tokenizer
    
    # Set up generation config (using BEAM SEARCH)
    generation_config = GenerationConfig(
        max_new_tokens=512,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        num_beams=4, # Use Beam Search
        early_stopping=True
    )

    with torch.no_grad():
        for encoder_input, encoder_mask, decoder_input, decoder_targets, initial_decoder_inputs in tqdm(dev_loader, desc="Evaluating"):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            decoder_input = decoder_input.to(DEVICE)
            decoder_targets = decoder_targets.to(DEVICE)
            initial_decoder_inputs = initial_decoder_inputs.to(DEVICE) # For generation

            # 1. Calculate Loss
            logits = model(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=decoder_input,
            )['logits']
            
            loss = criterion(logits.view(-1, logits.size(-1)), decoder_targets.view(-1))
            
            non_pad = decoder_targets != PAD_IDX
            num_tokens = torch.sum(non_pad).item()
            if num_tokens > 0:
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens

            # 2. Perform Generation
            generated_ids = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                generation_config=generation_config
            )
            
            # Decode generated IDs to strings
            generated_queries = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            all_generated_queries.extend(generated_queries)

    # 3. Save generated queries
    with open(model_sql_path, 'w') as f:
        for query in all_generated_queries:
            f.write(f"{query}\n")

    # 4. Compute records for generated queries
    model_records, model_error_msgs = compute_records(all_generated_queries)
    
    # 5. Save computed records
    with open(model_record_path, 'wb') as f:
        pickle.dump((model_records, model_error_msgs), f)

    # 6. Compute metrics
    sql_em, record_em, record_f1, _ = compute_metrics(
        gt_path=gt_sql_pth,
        model_path=model_sql_path,
        gt_query_records=gt_record_path,
        model_query_records=model_record_path
    )
    
    # 7. Calculate error rate
    error_rate = sum(1 for msg in model_error_msgs if msg) / len(model_error_msgs) if model_error_msgs else 0.0
    
    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
    
    return avg_loss, record_f1, record_em, sql_em, error_rate
        
def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    '''
    Implementation of inference for the test set.
    '''
    model.eval()
    all_generated_queries = []
    tokenizer = test_loader.dataset.tokenizer

    generation_config = GenerationConfig(
        max_new_tokens=512,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        num_beams=4, # Use Beam Search
        early_stopping=True
    )
    
    with torch.no_grad():
        for encoder_input, encoder_mask, initial_decoder_inputs in tqdm(test_loader, desc="Test Inference"):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)

            # Perform Generation
            generated_ids = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                generation_config=generation_config
            )
            
            # Decode generated IDs to strings
            generated_queries = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            all_generated_queries.extend(generated_queries)
    
    # Save queries AND compute/save records using the provided utility function
    print(f"Saving test queries to {model_sql_path} and records to {model_record_path}...")
    save_queries_and_records(
        sql_queries=all_generated_queries,
        sql_path=model_sql_path,
        record_path=model_record_path
    )
    print("Test inference complete and files saved.")


def main():
    # Get key arguments
    args = get_args()
    if args.use_wandb:
        setup_wandb(args)

    # Load the data and the model
    train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size)
    model = initialize_model(args)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    # Train 
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Evaluate
    print("\nLoading best model for final evaluation...")
    model = load_model_from_checkpoint(args, best=True)
    model.eval()
    
    # Dev set
    model_type = 'ft' if args.finetune else 'scr'
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    
    model_sql_path = os.path.join(f'results/t5_{model_type}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_dev.pkl')
    
    print("Running final evaluation on Dev set...")
    dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(args, model, dev_loader,
                                                                                    gt_sql_path, model_sql_path,
                                                                                    gt_record_path, model_record_path)
    print("--- Final Dev Set Results ---")
    print(f"Loss: {dev_loss:.4f}, Record F1: {dev_record_f1:.4f}, Record EM: {dev_record_em:.4f}, SQL EM: {dev_sql_em:.4f}")
    print(f"{dev_error_rate*100:.2f}% of the generated outputs led to SQL errors")

    model_type_name = 't5_ft' if args.finetune else 't5_scr'
    
    test_sql_name = f'{model_type_name}_test.sql'
    test_pkl_name = f'{model_type_name}_test.pkl'
    
    if not args.finetune:
        print(f"\nGenerating Extra Credit files as t5_ft_experiment_ec_test.sql and t5_ft_experiment_ec_test.pkl.")
        
    model_sql_path = os.path.join(f'results/{test_sql_name}')
    model_record_path = os.path.join(f'records/{test_pkl_name}')
    
    print("\nRunning inference on Test set...")
    test_inference(args, model, test_loader, model_sql_path, model_record_path)
    print("--- Test Set Submission Files Created ---")
    print(f"SQL file: {model_sql_path}")
    print(f"PKL file: {model_record_path}")


if __name__ == "__main__":
    main()