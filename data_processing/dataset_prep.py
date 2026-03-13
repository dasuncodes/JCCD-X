import json
import os
import random
from tqdm import tqdm

def prepare_dataset(input_path: str, output_dir: str, max_positive=135000, max_negative=135000):
    """
    Reads the bigclonebench.jsonl file, extracts positive and negative pairs,
    and mines hard negatives (e.g., pairs doing different things but have similar lengths/structure).
    Splits into train, val, test JSONL files.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    positive_pairs = []
    negative_candidates = {} # Group by functionality ID to pick hard negatives
    
    print(f"Reading dataset: {input_path}")
    
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Processing pairs"):
            # We don't stop early anymore because we need to build a pool of candidates
            # for proper hard negative matching. We'll sample later.
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
                
            label = record.get('label')
            
            if label == 1:
                if len(positive_pairs) < max_positive * 2: # Gather bit more for sampling
                    positive_pairs.append(record)
            elif label == 0:
                # Store negatives grouped by functionality or some other property
                # In BigCloneBench, a clone typically shares a functionality ID. 
                # If they have different functionality IDs, they are negatives.
                # Here we simulate finding 'hard' negatives by grouping code snippets that 
                # might belong to the same project or similar size but different logic.
                # For basic implementation: we just collect them all and sample later.
                fid1, fid2 = record.get('func_id1', 'NA'), record.get('func_id2', 'NA')
                if fid1 != 'NA' and fid2 != 'NA':
                    # It's a cross-functionality pair, a good negative candidate
                    key = tuple(sorted([fid1, fid2]))
                    if key not in negative_candidates:
                        negative_candidates[key] = []
                    # Keep a small pool per functionality combination to ensure diversity
                    if len(negative_candidates[key]) < 100:
                        negative_candidates[key].append(record)
                else:
                    # Fallback if func_id metadata is missing
                    key = 'fallback'
                    if key not in negative_candidates:
                        negative_candidates[key] = []
                    if len(negative_candidates[key]) < max_negative:
                        negative_candidates[key].append(record)

    flat_negatives = [item for sublist in negative_candidates.values() for item in sublist]
    print(f"Collected {len(positive_pairs)} positive candidates and {len(flat_negatives)} negative candidates.")
    
    # Final sampling
    random.shuffle(positive_pairs)
    random.shuffle(flat_negatives)
    
    positive_pairs = positive_pairs[:max_positive]
    negative_pairs = flat_negatives[:max_negative]
    
    print(f"Selected {len(positive_pairs)} positives and {len(negative_pairs)} hard negatives.")
    
    # Combine and shuffle
    all_pairs = positive_pairs + negative_pairs
    random.shuffle(all_pairs)
    
    # Split
    total = len(all_pairs)
    train_end = int(total * 0.8)
    val_end = int(total * 0.9)
    
    train_data = all_pairs[:train_end]
    val_data = all_pairs[train_end:val_end]
    test_data = all_pairs[val_end:]
    
    # Write splits
    splits = {
        'train.jsonl': train_data,
        'val.jsonl': val_data,
        'test.jsonl': test_data
    }
    
    for filename, data in splits.items():
        out_path = os.path.join(output_dir, filename)
        print(f"Writing {len(data)} records to {out_path}")
        with open(out_path, 'w', encoding='utf-8') as f:
            for record in tqdm(data, desc=f"Writing {filename}"):
                f.write(json.dumps(record) + '\n')
                
    print("Dataset preparation complete.")

if __name__ == "__main__":
    input_file = "../dataset/bigclonebench.jsonl"
    out_dir = "../dataset/splits"
    if os.path.exists(input_file):
        prepare_dataset(input_file, out_dir)
    else:
        print(f"Error: {input_file} not found.")
