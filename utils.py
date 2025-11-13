import re
import torch
from collections import Counter

print("📝 ইউটিলিটি ফাংশন লোড হচ্ছে...")

class BengaliTextPreprocessor:
    def __init__(self):
        self.vocab = {}
        self.reverse_vocab = {}
        self.vocab_size = 0
        
    def clean_bengali_text(self, text):
        """বাংলা টেক্সট ক্লিন করা"""
        text = re.sub(r'[^\u0980-\u09FF\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def build_vocab(self, texts):
        """শব্দভান্ডার তৈরি করা"""
        print("📚 বাংলা শব্দভান্ডার তৈরি হচ্ছে...")
        counter = Counter()
        
        for text in texts:
            cleaned_text = self.clean_bengali_text(text)
            counter.update(cleaned_text)
        
        # বিশেষ টোকেন
        self.vocab = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
        
        # বাংলা অক্ষর যোগ করা
        idx = 4
        for char, count in counter.items():
            self.vocab[char] = idx
            idx += 1
                
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        self.vocab_size = len(self.vocab)
        
        print(f"✅ শব্দভান্ডার তৈরি完成! মোট {self.vocab_size}টি টোকেন")
        
    def text_to_tokens(self, text):
        """টেক্সটকে টোকেনে রূপান্তর"""
        cleaned_text = self.clean_bengali_text(text)
        tokens = [self.vocab.get(char, self.vocab['<UNK>']) for char in cleaned_text]
        return [self.vocab['<SOS>']] + tokens + [self.vocab['<EOS>']]
    
    def tokens_to_text(self, tokens):
        """টোকেনকে টেক্সটে রূপান্তর"""
        text = ''.join([self.reverse_vocab.get(token, '?') for token in tokens if token not in [0, 2, 3]])
        return text

def load_sample_data():
    """নমুনা বাংলা ডেটা"""
    print("📖 নমুনা ডেটা লোড হচ্ছে...")
    
    sample_texts = [
        "আমি বাংলায় গান গাই",
        "আমার সোনার বাংলা আমি তোমায় ভালবাসি",
        "ধান ক্ষেতে রৌদ্র ছায়া লুকোচুরির খেলা",
        "নদীর পাড়ে বসে আছি একা",
        "বৃষ্টি পড়ে টাপুর টুপুর নদেয় এল বান",
        "ফুল ফুটেছে বাগানে সারা বছর",
        "পাখি ডাকে ডালে ডালে সকাল বেলায়"
    ]
    
    print(f"✅ {len(sample_texts)}টি বাক্য লোড হয়েছে")
    return sample_texts

# টেস্ট ফাংশন
def test_utils():
    print("\n🧪 ইউটিলিটি টেস্ট...")
    texts = load_sample_data()
    preprocessor = BengaliTextPreprocessor()
    preprocessor.build_vocab(texts)
    
    test_text = "আমি বাংলা"
    tokens = preprocessor.text_to_tokens(test_text)
    back_to_text = preprocessor.tokens_to_text(tokens)
    
    print(f"📝 টেস্ট: '{test_text}'")
    print(f"🔢 টোকেন: {tokens}")
    print(f"📝 ফিরে পাইলাম: '{back_to_text}'")

if __name__ == "__main__":
    test_utils()