from data import *
import torch
import torch.nn as nn
import numpy as np


hidden_size = 512
d_ffn = 2048
n_heads = 8
d_k=d_v=hidden_size // n_heads
n_layers = 6   # 编码器和解码器的层数


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):  # dropout是原文的0.1，max_len原文没找到
        '''max_len是假设的一个句子最多包含5000个token,即max_seq_len'''
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        # 开始位置编码部分,先生成一个max_len * d_model 的tensor，即5000 * 512
        # 5000是一个句子中最多的token数，512是一个token用多长的向量来表示，5000*512这个矩阵用于表示一个句子的信息
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) # pos的shape为[max_len,1],即[5000,1]
        # 先把括号内的分式求出来,pos是[5000,1],分母是[256],通过广播机制相乘后是[5000,256]
        div_term = pos / pow(10000.0, torch.arange(0, d_model, 2).float() / d_model)
        # 再取正余弦
        pe[:, 0::2] = torch.sin(div_term)
        pe[:, 1::2] = torch.cos(div_term)
        # 一个句子要做一次pe，一个batch中会有多个句子，所以增加一维来用和输入的一个batch的数据相加时做广播
        pe = pe.unsqueeze(0) # [5000,512] -> [1,5000,512]
        # 将pe作为固定参数保存到缓冲区，不会被更新
        self.register_buffer('pe', pe)

    def forward(self, x):
        ''' x: [batch_size, seq_len, d_model] '''
        # 5000是我们预定义的最大的seq_len，就是说我们把最多的情况pe都算好了，用的时候用多少就取多少
        x = x + self.pe[:, :x.size(1), :] # 加的时候应该也广播了，第一维 1 -> batch_size
        return self.dropout(x) # return: [batch_size, seq_len, d_model], 和输入的形状相同


# attention矩阵的特殊 token pad标志位(input_id=0) 的mask矩阵
def get_attn_pad_mask(seq_q, seq_k):
   batch_size,len_q = seq_q.size()
   batch_size,len_k = seq_k.size()
   pad_attn_mask =seq_k.data.eq(0).unsqueeze(1)
   res = pad_attn_mask.expand(batch_size,len_q,len_k)
   return res

# 解码器未来帧mask
def get_attn_subsequence_mask(seq):
    attn_shape = [seq.size(0),seq.size(1),seq.size(1)]
    subsequence_mask = np.triu(np.ones(attn_shape),k=1)
    subsequence_mask =  torch.from_numpy(subsequence_mask).byte()
    return subsequence_mask

# 计算注意力分数输出QK^T*V
class ScaledDotProductionAttention(nn.Module):
    def _init_(self):
        super(ScaledDotProductionAttention,self).__init__()
    """
    Q,K,V:                    [batch_size,n_heads,     seq_len,      hidden_size // n_heads] 
    K转置:K.transpose(-1,-2): [batch_size,n_heads,     hidden_size // n_heads,    seq_len]
    Q*K^T:  attn = [batch_size,n_heads, seq_len,seq_len]
    Q*(K^T)*V: [batch_size,n_heads, seq_len,seq_len]*[batch_size,n_heads,seq_len,hidden_size // n_heads]
               =  [batch_size,n_heads,seq_len,hidden_size // n_heads]
    """
    def forward(self,Q,K,V,attn_mask):
        scores = torch.matmul(Q,K.transpose(-1,-2))/np.sqrt(d_k)
        scores.masked_fill_(attn_mask,-1e9)
        attn = nn.Softmax(dim=-1)(scores)
        context = torch.matmul(attn,V)
        return context

class MultiHeadAttention(nn.Module):
    def _init_(self):
        super(MultiHeadAttention,self).__init__()
        self.W_Q = nn.Linear(hidden_size,hidden_size)
        self.W_K = nn.Linear(hidden_size,hidden_size)
        self.W_V = nn.Linear(hidden_size,hidden_size)
        self.concat = nn.Linear(hidden_size,hidden_size) # 维度和W_Q,K,V的关系

    def forward(self,input_Q,input_K,input_V,attn_mask):
        residual,batch_size = input_Q,input_Q.size(0)  # 为何有0(0)
        """
        seq_len: token数量。
        input_Q,input_K,input_V: [batch_size,seq_len,hidden_size]
        1. self.W_X(input_X)后维度不变：[batch_size,seq_len,hidden_size]
        2. 对于view(batch_size,-1,n_heads,d_k)
        由于d_k=d_v=hidden_size // n_heads
        因此shape变为: [batch_size,seq_len,n_heads,hidden_size // n_heads]   
        3.transpose(1,2)
        变为：  [batch_size,n_heads,seq_len,hidden_size // n_heads]    
        
        """
        Q = self.W_Q(input_Q).view(batch_size,-1,n_heads,d_k).transpose(1,2)
        K = self.W_K(input_K).view(batch_size,-1,n_heads,d_k).transpose(1,2)
        V = self.W_V(input_V).view(batch_size,-1,n_heads,d_v).transpose(1,2)

        attn_mask = attn_mask.unsqueeze(1).repeat(1,n_heads,1,1)
        # 返回形状： context = [batch_size,n_heads,seq_len,hidden_size // n_heads]
        context = ScaledDotProductionAttention()(Q,K,V,attn_mask)
        # 遍历n_heads i=0~7,在-1 hidden_size维度进行拼接： 
        #  [batch_size,seq_len,hidden_size // n_heads*n_heads]  
        #  =[batch_size,seq_len,hidden_size]  
        context = torch.cat([context[:,i,:,:] for i in range(context.size(1))], dim=-1)
        """
         # 为何还要一个投影?
        
        """
        output = self.concat(context) 
        return nn.LayerNorm(hidden_size).cuda()(output + residual)
    
# FFN
class PositionwiseFeedForward(nn.Modlue):
    def _init_(self):
        super(PositionwiseFeedForward,self)._init_()
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size,d_ffn),
            nn.ReLU(),
            nn.Linear(d_ffn,hidden_size)
        )
    def forward(self,inputs):
        residual = inputs
        output = self.ffn(inputs)
        return nn.LayerNorm(hidden_size).cuda()(output + residual)

class EncoderLayer(nn.Module):
    def _init_(self):
        super(EncoderLayer,self)._init_()
        self.enc_self_attn = MultiHeadAttention()
        self.pos_ffn = PositionwiseFeedForward() # 为何enc_self_attn_mask不放在这里初始化
    # enc_input: 句子序列
    def forward(self,enc_inputs,enc_self_attn_mask):
        enc_outputs = self.enc_self_attn(enc_inputs,enc_inputs,enc_inputs,enc_self_attn_mask)
        enc_outputs = self.pos_ffn(enc_outputs)
        return enc_outputs

class Encoder(nn.Module):
    def _init_(self):
        super(Encoder,self)._init_()
        # src_vocab_size在哪里定义
        self.src_emb = nn.Embedding(src_vocab_size,hidden_size)
        self.pos_emb = PositionalEncoding(hidden_size)
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(n_layers)])
    
    def forward(self,enc_inputs):
        enc_emb_ouputs = self.src_emb(enc_inputs)
        enc_ouputs = self.pos_emb(enc_emb_ouputs)
        enc_self_attn_mask = get_attn_pad_mask(enc_inputs,enc_inputs)
        for layer in self.layers:
            enc_ouputs = layer(enc_ouputs,enc_self_attn_mask)
        return enc_ouputs

class DecoderLayer(nn.Module):
    def _init_(self):
        super(DecoderLayer,self)._init_()
        self.dec_self_attn = MultiHeadAttention()
        # 交叉注意力
        self.dec_enc_attn = MultiHeadAttention()
        self.pos_ffn = PositionwiseFeedForward()
    def forward(self,dec_inputs,enc_inputs,dec_self_attn_mask,dec_enc_attn_mask):
        # 入参： input_Q,input_K,input_V
        """
        自注意力
        """
        dec_outputs = self.dec_self_attn(dec_inputs,dec_inputs,dec_inputs,dec_self_attn_mask)
        """
        交叉注意力
        """
        dec_outputs = self.dec_enc_attn(dec_outputs,enc_inputs,enc_inputs,dec_enc_attn_mask)
        dec_outputs = self.pos_ffn(dec_outputs)
        return dec_outputs

class Decoder(nn.Module):
    def _init_(self):
        super(Decoder,self)._init_()
        self.tgt_emb = nn.Embedding(tgt_vocab_size,hidden_size)
        self.pos_emb = PositionalEncoding(hidden_size)
        self.layers = nn.ModuleList([DecoderLayer() for _ in range(n_layers)])
    """
    dec_inputs: 作为 input_Q
    enc_outputs: 作为input_K,input_V
    enc_inputs: 用于计算交叉注意力的padding mask
    
    """
    def forward(self,dec_inputs,enc_inputs,enc_outputs):
        dec_outputs = self.tgt_emb(dec_inputs)
        dec_outputs = self.pos_emb(dec_outputs).cuda()
        dec_self_attn_pad_mask = get_attn_pad_mask(dec_inputs,dec_inputs).cuda()
        dec_self_attn_subsequence_mask = get_attn_pad_mask(dec_inputs).cuda()
        dec_self_attn_mask = torch.gt((dec_self_attn_pad_mask +
                                       dec_self_attn_subsequence_mask), 0).cuda()
        # 计算交叉注意力的padding mask
        dec_enc_attn_mask = get_attn_pad_mask(dec_inputs, enc_inputs)
        for layer in self.layers:
            dec_outputs = layer(dec_outputs,enc_outputs,dec_self_attn_mask,dec_enc_attn_mask)
        
        return dec_outputs

class Transformer(nn.Module):
    def _init_(self):
        super(Transformer,self)._init_()
        self.encoder = Encoder().cuda()
        self.decoder = Decoder().cuda()
        self.projection = nn.Linear(hidden_size,tgt_vocab_size).cuda()
    
    def forward(self,enc_inputs,dec_inpputs):
        enc_ouputs = self.encoder(enc_inputs)
        dec_outputs =self.decoder(dec_inpputs,enc_inputs,enc_ouputs)
        dec_logits = self.projection(dec_outputs)
        return dec_logits.view(-1, dec_logits.size(-1))
        


