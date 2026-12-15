"""Fine-tune MiniLM and a classification head; compare TF-IDF baseline."""
import json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sentence_transformers import SentenceTransformer
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.model_selection import train_test_split

TOPICS=['BERT','GPT','RAG','BM25','dense retrieval','attention','hallucination','NLI','Transformers','semantic search','T5','RoBERTa','FAISS','fine-tuning','BLEU','ROUGE','SQuAD','GLUE','MiniLM','factuality','question answering','document ranking','entity recognition','language models']
TEMPLATES={'exact_keyword':['{}','Find mentions of "{}"','Papers containing "{}"'],'semantic':['How does {} work?','Explain the purpose of {}','Why is {} useful?'],'temporal':['Find {} papers after 2020','Studies on {} before 2023','Research on {} in 2021'],'relationship':['What is the relationship between {} and language models?','How is {} related to NLP?','Which method is based on {}?'],'multi_hop':['Compare {} and BERT in terms of performance','Contrast {} and GPT','What is the difference between {} and RAG?']}

def main():
 random.seed(42); torch.manual_seed(42); torch.set_num_threads(4)
 labels=list(TEMPLATES); train_topics,test_topics=train_test_split(TOPICS,test_size=.25,random_state=42)
 def build(topics): return [(t.format(topic),i) for topic in topics for i,label in enumerate(labels) for t in TEMPLATES[label]]
 train=build(train_topics); test=build(test_topics); x,y=zip(*train); xt,yt=zip(*test)
 baseline=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression(max_iter=1000)); baseline.fit(x,y)
 model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu'); model.train(); head=nn.Linear(model.get_sentence_embedding_dimension(),len(labels)); opt=torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=2e-5); loss_fn=nn.CrossEntropyLoss()
 for epoch in range(3):
  order=list(range(len(x))); random.shuffle(order); losses=[]
  for start in range(0,len(order),16):
   ids=order[start:start+16]; features=model.tokenize([x[i] for i in ids]); opt.zero_grad(); logits=head(model(features)['sentence_embedding']); loss=loss_fn(logits,torch.tensor([y[i] for i in ids])); loss.backward(); opt.step(); losses.append(loss.item())
  print('epoch',epoch+1,'loss',np.mean(losses),flush=True)
 model.eval(); head.eval()
 with torch.no_grad(): pred=head(model.encode(list(xt),convert_to_tensor=True)).argmax(1).numpy()
 out=Path('artifacts/models/intent'); out.mkdir(parents=True,exist_ok=True); model.save(str(out/'encoder')); torch.save(head.state_dict(),out/'head.pt'); (out/'labels.json').write_text(json.dumps(labels))
 results={}
 for name,p in [('tfidf_logistic',baseline.predict(xt)),('finetuned_minilm',pred)]:
  results[name]={'accuracy':accuracy_score(yt,p),'macro_f1':f1_score(yt,p,average='macro'),'report':classification_report(yt,p,target_names=labels,output_dict=True,zero_division=0)}
 results['design']={'train_count':len(train),'test_count':len(test),'train_topics':train_topics,'test_topics':test_topics,'limitation':'Synthetic templates shared across splits; held-out topics, not independent natural queries.'}; Path('reports/results').mkdir(parents=True,exist_ok=True); Path('reports/results/intent.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2))
if __name__=='__main__': main()
