"""
Prepare DART-MATH dataset for VAE training.
Downloads from HuggingFace and converts to required JSONL format.
"""
import json
from datasets import load_dataset
import os

def main():
    print("Loading DART-MATH dataset from HuggingFace...")
    
    # Load the DART-MATH-Hard dataset
    dataset = load_dataset("hkust-nlp/dart-math-hard", split="train")
    
    print(f"Dataset loaded: {len(dataset)} samples")
    print(f"Columns: {dataset.column_names}")
    
    # Show a sample to understand the structure
    print("\nSample data:")
    print(json.dumps(dataset[0], indent=2, ensure_ascii=False)[:500])
    
    # Prepare data in required format: {"input": question, "output": reasoning}
    processed_data = []
    
    for sample in dataset:
        # DART-MATH typically has 'query' and 'response' fields
        # Adjust field names based on actual dataset structure
        if 'query' in sample and 'response' in sample:
            processed_data.append({
                "input": sample['query'],
                "output": sample['response']
            })
        elif 'question' in sample and 'answer' in sample:
            processed_data.append({
                "input": sample['question'],
                "output": sample['answer']
            })
        elif 'problem' in sample and 'solution' in sample:
            processed_data.append({
                "input": sample['problem'],
                "output": sample['solution']
            })
        else:
            # Try to find suitable fields
            keys = list(sample.keys())
            print(f"Unknown format. Available keys: {keys}")
            # Use first two text fields as fallback
            text_fields = [k for k in keys if isinstance(sample[k], str) and len(sample[k]) > 10]
            if len(text_fields) >= 2:
                processed_data.append({
                    "input": sample[text_fields[0]],
                    "output": sample[text_fields[1]]
                })
    
    print(f"\nProcessed {len(processed_data)} samples")
    
    # Split into train and validation
    val_size = min(1000, int(len(processed_data) * 0.05))
    train_data = processed_data[:-val_size]
    val_data = processed_data[-val_size:]
    
    print(f"Train samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    
    # Save to JSONL files
    os.makedirs("data", exist_ok=True)
    
    with open("data/vae_train.jsonl", "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    with open("data/vae_val.jsonl", "w", encoding="utf-8") as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print("\nData saved to:")
    print("  - data/vae_train.jsonl")
    print("  - data/vae_val.jsonl")
    
    # Verify the format
    print("\nVerifying format...")
    with open("data/vae_train.jsonl", "r") as f:
        first_line = json.loads(f.readline())
        print(f"Sample train entry keys: {list(first_line.keys())}")
        print(f"Input preview: {first_line['input'][:100]}...")
        print(f"Output preview: {first_line['output'][:100]}...")

if __name__ == "__main__":
    main()
