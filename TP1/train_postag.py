import argparse
import sys, os
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
from conllulib import CoNLLUReader,Util
import torch
from model import GRUClassifier
import torch.nn as nn

def read_corpus(filename, vocab=None):
  """Reads a CoNLL-U file -> (word IDs, tag IDs, vocab).
  vocab=None (train): builds the vocab. Otherwise (dev/test): reuses it."""
  with open(filename, encoding="utf-8") as f:
    reader = CoNLLUReader(f)
    if vocab is None:
      ints, vocab = reader.to_int_and_vocab({"form": ["<PAD>", "<UNK>"], "upos": ["<PAD>"]})
    else:
      ints = reader.to_int_from_vocab(["form", "upos"], "<UNK>", vocab)
  return ints["form"], ints["upos"], vocab

def pad_tensor(X, max_len):
  """List of ID lists : LongTensor (nb_sentences x max_len), padded with 0 / truncated"""
  res = torch.full((len(X), max_len), 0)
  for i, row in enumerate(X):
    n = min(max_len, len(row))
    res[i, :n] = torch.LongTensor(row[:n])
  return res

def create_dataloader(words, tags, max_len, batch_size=32, shuffle=True):
  """Pads words and tags, then groups them into batches"""
  return Util.dataloader([pad_tensor(words, max_len)], [pad_tensor(tags, max_len)], batch_size, shuffle)

def perf(model, dev_loader, criterion):
  model.eval()
  total_loss = correct = total = 0                                   # my changes: total added
  for (X, y) in dev_loader:
    with torch.no_grad():
      y_scores = model(X)
      total_loss += criterion(y_scores.transpose(1, 2), y).item()     # transpose
      y_pred = torch.argmax(y_scores, dim=2)                          #  dim=2
      mask = (y != 0)                                                 # mask
      correct += torch.sum((y_pred == y) * mask).item()               #  * mask
      total += torch.sum(mask).item()                                 # count real words
  return total_loss / len(dev_loader), correct / total                # 


def fit(model, train_loader, dev_loader, epochs):
  criterion = nn.CrossEntropyLoss(ignore_index=0)
  optimizer = torch.optim.Adam(model.parameters())
  for epoch in range(epochs):
    model.train()
    total_loss = 0
    for X, y in train_loader:
      optimizer.zero_grad()
      y_scores = model(X)
      loss = criterion(y_scores.transpose(1, 2), y)
      loss.backward()
      optimizer.step()
      total_loss += loss.item()
    print(f"epoch {epoch+1}: train_loss = {total_loss / len(train_loader):.4f}")
    print("dev_loss = {:.4f} dev_acc = {:.4f}".format(*perf(model, dev_loader, criterion)))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Train a GRU POS tagger on a CoNLL-U corpus")
  parser.add_argument("train", help="training corpus (.conllu)")
  parser.add_argument("dev", help="development corpus (.conllu)")
  parser.add_argument("--model", default="model.pt", help="file where the trained model is saved")
  parser.add_argument("--max-len", type=int, default=100, help="max sentence length (longer ones are cut)")

  parser.add_argument("--epochs", type=int, default=5, help="number of training epochs")
  parser.add_argument("--d-embed", type=int, default=100, help="word embedding size")
  parser.add_argument("--d-hidden", type=int, default=100, help="GRU hidden state size")
  args = parser.parse_args()

  train_w, train_t, vocab = read_corpus(args.train)
  dev_w, dev_t, _ = read_corpus(args.dev, vocab)
  print(len(train_w), "train sentences |", len(dev_w), "dev sentences")
  print(len(vocab["form"]), "words |", len(vocab["upos"]), "tags")
  # print(train_w[0][:6], train_t[0][:6])          # test: read_corpus

  train_loader = create_dataloader(train_w, train_t, args.max_len)
  # X, y = next(iter(train_loader))                 # test: first batch
  # print(X.shape, y.shape)                         # test: create_dataloader -> (32, max_len)

  model = GRUClassifier(args.d_embed, args.d_hidden, len(vocab["form"]), len(vocab["upos"]))
  # print(model(X).shape)                           # test: model -> (32, max_len, 17)

 

  dev_loader = create_dataloader(dev_w, dev_t, args.max_len, shuffle=False)
  fit(model, train_loader, dev_loader, args.epochs)


  hp = {"d_embed": args.d_embed, "d_hidden": args.d_hidden}
  torch.save({"model": model.state_dict(), "vocab": vocab, "hp": hp}, args.model)
  print("model saved to", args.model)

  #python tp1/train_postag.py sequoia/sequoia-ud.parseme.frsemcor.simple.train sequoia/sequoia-ud.parseme.frsemcor.simple.dev