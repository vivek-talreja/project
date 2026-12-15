import json
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer

class IntentClassifier:
    def __init__(self, path="artifacts/models/intent"):
        path = Path(path)
        self.labels = json.loads((path / "labels.json").read_text())
        self.encoder = SentenceTransformer(str(path / "encoder"), device="cpu")
        self.head = torch.nn.Linear(self.encoder.get_sentence_embedding_dimension(), len(self.labels))
        self.head.load_state_dict(torch.load(path / "head.pt", map_location="cpu", weights_only=True))
        self.head.eval()
        self.encoder.eval()

    def predict(self, query):
        with torch.inference_mode():
            scores = self.head(self.encoder.encode([query], convert_to_tensor=True)).softmax(-1)[0]
        index = int(scores.argmax())
        return self.labels[index], float(scores[index])
