import torch.nn as nn

class GRUClassifier(nn.Module):
  """
  Sentence classifier based on a Gated Recurrent Unit (GRU). Encodes sequence of 
  word embeddings using a GRU. Last hidden state summarizes the sentence and is 
  given to linear layer for classification.
  """
  
  def __init__(self, d_embed, d_hidden, d_in, d_out,dropout=0.1):
    """
    Initialises the model.
    
    ## Parameters    
    d_embed : int --Size of the word embeddings (embedding dimension).
    d_hidden : int -- Dimension of the GRU hidden state.
    d_in : int -- Vocabulary size (number of distinct token IDs).
    d_out : int -- Number of output classes.
    """
    super().__init__() 
    self.embed = nn.Embedding(d_in, d_embed, padding_idx=0)
    self.gru = nn.GRU(d_embed, d_hidden, batch_first=True, bias=False)    
    self.dropout = nn.Dropout(dropout)
    self.decision = nn.Linear(d_hidden, d_out)      
    
  def forward(self, idx_words):
    """
    Computes the forward pass of the model.
    
    ## Parameters
    idx_words : torch.LongTensor of shape (batch_size, seq_len)
    Tensor containing token indices for each sentence in the batch.

    ## Returns : torch.Tensor of shape (batch_size, seq_len, d_out)
     Unnormalized tag scores (logits) for each word of each sentence.
    """
    embedded = self.embed(idx_words)    
    hidden = self.gru(embedded)[0]     
    return self.decision(self.dropout(hidden)) 


