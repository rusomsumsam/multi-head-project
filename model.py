import torch
import torch.nn as nn
import math

print("🔧 AI মডেল লোড হচ্ছে...")

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        print("🎯 Multi-Head Attention তৈরি হচ্ছে...")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        
        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
            
        attn_probs = torch.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, V)
        
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(output)

class BengaliTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, num_heads=8, num_layers=4, d_ff=512, max_seq_length=50, dropout=0.1):
        super(BengaliTransformer, self).__init__()
        
        print("🤖 বাংলা ট্রান্সফরমার মডেল তৈরি হচ্ছে...")
        self.d_model = d_model
        
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_length, d_model)
        
        self.attention_layers = nn.ModuleList([
            MultiHeadAttention(d_model, num_heads) for _ in range(num_layers)
        ])
        
        self.feed_forward_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.ReLU(),
                nn.Linear(d_ff, d_model)
            ) for _ in range(num_layers)
        ])
        
        self.norm_layers = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers * 2)])
        self.dropout = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(d_model)
        self.output_layer = nn.Linear(d_model, vocab_size)
        
    def forward(self, x, mask=None):
        batch_size, seq_length = x.shape
        
        token_embeds = self.token_embedding(x)
        positions = torch.arange(seq_length, device=x.device).unsqueeze(0)
        pos_embeds = self.position_embedding(positions)
        
        x = self.dropout(token_embeds + pos_embeds)
        
        for i in range(len(self.attention_layers)):
            # Self-attention
            attn_output = self.attention_layers[i](x, x, x, mask)
            x = self.norm_layers[i*2](x + self.dropout(attn_output))
            
            # Feed-forward
            ff_output = self.feed_forward_layers[i](x)
            x = self.norm_layers[i*2 + 1](x + self.dropout(ff_output))
            
        x = self.final_norm(x)
        return self.output_layer(x)

# টেস্ট কোড
if __name__ == "__main__":
    print("🧪 মডেল টেস্ট শুরু...")
    model = BengaliTransformer(vocab_size=100)
    
    test_input = torch.randint(0, 100, (1, 10))
    output = model(test_input)
    
    print(f"✅ মডেল টেস্ট সফল!")
    print(f"📊 Input shape: {test_input.shape}")
    print(f"📊 Output shape: {output.shape}")