import os
import truststore
truststore.inject_into_ssl()

from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer

model_name = "BAAI/bge-small-en-v1.5"
print(f"Downloading {model_name}...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
st_model = SentenceTransformer(model_name)

print(f"Successfully downloaded and verified {model_name}!")
