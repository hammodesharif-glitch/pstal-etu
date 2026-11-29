import argparse
import sys, os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from conllulib import CoNLLUReader, Util
import torch
from model import GRUClassifier

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Predict POS tags with a trained GRU tagger")
  parser.add_argument("model", help="trained model file (.pt) created by train_postag.py")
  parser.add_argument("test", help="corpus to tag (.conllu)")
  parser.add_argument("output", help="output file (.conllu) with predicted POS")
  args = parser.parse_args()

  saved = torch.load(args.model, weights_only=False)
  vocab, hp = saved["vocab"], saved["hp"]
  model = GRUClassifier(hp["d_embed"], hp["d_hidden"], len(vocab["form"]), len(vocab["upos"]))
  model.load_state_dict(saved["model"])
  model.eval()

  rev_tags = Util.rev_vocab(vocab["upos"])
  with open(args.test, encoding="utf-8") as f, open(args.output, "w", encoding="utf-8") as out:
    for sent in CoNLLUReader(f).readConllu():
      ids = [vocab["form"].get(tok["form"], vocab["form"]["<UNK>"]) for tok in sent]
      with torch.no_grad():
        y_scores = model(torch.LongTensor([ids]))
      y_scores[:, :, 0] = float("-inf")
      pred = torch.argmax(y_scores, dim=2)[0]
      for tok, t in zip(sent, pred):
        tok["upos"] = rev_tags[t.item()]
      out.write(sent.serialize())
  #print("model loaded:", hp, len(vocab["form"]), "words", len(vocab["upos"]), "tags")
  

  #python TP1/predict_postag.py TP1/model.pt sequoia/sequoia-ud.parseme.frsemcor.simple.small

  #python TP1/predict_postag.py TP1/model.pt sequoia/sequoia-ud.parseme.frsemcor.simple.dev TP1/dev.pred