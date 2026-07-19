import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments
from datasets import load_dataset

def train_model():
    """Train the T5 model on paraphrase data"""
    # Load model and tokenizer
    model = T5ForConditionalGeneration.from_pretrained("t5-base")
    tokenizer = T5Tokenizer.from_pretrained("t5-base")
    
    # Load dataset
    dataset = load_dataset("paranmt", split="train[:1000]")
    
    # Preprocess function
    def preprocess(examples):
        inputs = [f"paraphrase: {text}" for text in examples["input"]]
        targets = examples["output"]
        
        model_inputs = tokenizer(
            inputs,
            max_length=512,
            truncation=True,
            padding=True
        )
        
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                targets,
                max_length=512,
                truncation=True,
                padding=True
            )
        
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    # Tokenize dataset
    tokenized_dataset = dataset.map(preprocess, batched=True)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./models/t5/fine_tuned",
        evaluation_strategy="no",
        learning_rate=3e-5,
        per_device_train_batch_size=4,
        num_train_epochs=1,
        weight_decay=0.01,
        save_total_limit=2,
        push_to_hub=False
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer
    )
    
    # Train
    trainer.train()
    
    # Save model
    trainer.save_model("./models/t5/fine_tuned")
    tokenizer.save_pretrained("./models/t5/fine_tuned")
    
    print("✅ Model training complete!")

if __name__ == "__main__":
    train_model()
