import torch
import torch.nn as nn
import torch.optim as optim
from model import BengaliTransformer
from utils import BengaliTextPreprocessor, load_sample_data

print("🚀 ট্রেইনিং প্রোগ্রাম শুরু...")

class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, tokenized_texts, max_length=20):
        self.tokenized_texts = tokenized_texts
        self.max_length = max_length
        
    def __len__(self):
        return len(self.tokenized_texts)
    
    def __getitem__(self, idx):
        tokens = self.tokenized_texts[idx]
        
        # Padding
        if len(tokens) < self.max_length:
            tokens = tokens + [0] * (self.max_length - len(tokens))
        else:
            tokens = tokens[:self.max_length]
            
        input_tokens = torch.tensor(tokens[:-1], dtype=torch.long)
        target_tokens = torch.tensor(tokens[1:], dtype=torch.long)
        
        return input_tokens, target_tokens

def train_simple_model():
    print("📊 ডেটা প্রস্তুত করা হচ্ছে...")
    
    # ডেটা লোড
    texts = load_sample_data()
    preprocessor = BengaliTextPreprocessor()
    preprocessor.build_vocab(texts)
    
    # টোকেনাইজ
    tokenized_texts = [preprocessor.text_to_tokens(text) for text in texts]
    dataset = SimpleDataset(tokenized_texts)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True)
    
    # মডেল
    model = BengaliTransformer(vocab_size=preprocessor.vocab_size, max_seq_length=20)
    
    # লস এবং অপ্টিমাইজার
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("🎯 ট্রেইনিং শুরু...")
    model.train()
    
    for epoch in range(15):  # কম epoch এ শিখব
        total_loss = 0
        for inputs, targets in dataloader:
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs.view(-1, preprocessor.vocab_size), targets.view(-1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        if (epoch + 1) % 5 == 0:
            avg_loss = total_loss / len(dataloader)
            print(f'📈 Epoch [{epoch+1}/15], Loss: {avg_loss:.4f}')
    
    # মডেল সেভ
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab': preprocessor.vocab,
        'vocab_size': preprocessor.vocab_size
    }, 'simple_bengali_model.pth')
    
    print("✅ মডেল ট্রেইনিং সম্পূর্ণ!")
    return model, preprocessor

def test_generation(model, preprocessor):
    """টেক্সট জেনারেশন টেস্ট"""
    print("\n🎨 টেক্সট জেনারেশন টেস্ট...")
    model.eval()
    
    test_prompts = ["আমি", "বাংলা", "নদী"]
    
    for prompt in test_prompts:
        with torch.no_grad():
            tokens = preprocessor.text_to_tokens(prompt)
            input_tensor = torch.tensor(tokens[:-1], dtype=torch.long).unsqueeze(0)
            
            output = model(input_tensor)
            next_token = torch.argmax(output[0, -1, :]).item()
            
            generated = preprocessor.tokens_to_text(tokens[1:] + [next_token])
            print(f"💡 '{prompt}' → '{generated}'")

if __name__ == "__main__":
    model, preprocessor = train_simple_model()
    test_generation(model, preprocessor)
    print("\n🎉 সবকিছু সফলভাবে completed!")