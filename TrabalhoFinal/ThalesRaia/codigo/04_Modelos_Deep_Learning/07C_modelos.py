"""Arquiteturas candidatas GENESYS. Teste autonomo com tensores sinteticos."""
import json
import time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

SHAPE = (1, 64, 2398)
N_CLASSES = 5

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(64*2398, 32),
                                 nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                                 nn.Linear(32, N_CLASSES))
    def forward(self, x):
        return self.net(x)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, (3, 5), stride=(2, 2), padding=(1, 2)), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 75)), nn.Flatten(),
            nn.Linear(24*8*75, 64), nn.ReLU())
    def forward(self, x):
        return self.net(x)

class CNN(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, N_CLASSES))
    def forward(self, x):
        return self.head(self.encoder(x))

class Autoencoder(nn.Module):
    def __init__(self, encoder=None):
        super().__init__()
        self.encoder = Encoder() if encoder is None else encoder
        self.expand = nn.Linear(64, 24*8*75)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(24, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(8, 4, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(4, 1, (1,4), stride=(1,4)))
    def forward(self, x):
        z = self.encoder(x)
        y = self.decoder(self.expand(z).reshape(-1,24,8,75))
        return y[..., :x.shape[-1]]

# M4 tem a mesma arquitetura supervisionada de M2; difere pelo pretreino.
def criar_modelo(nome):
    if nome == 'M1': return MLP()
    if nome in ('M2','M4'): return CNN()
    if nome == 'M3': return CNN(dropout=0.3)
    raise ValueError(f'Modelo desconhecido: {nome}')

def criar_autoencoder(modelo=None):
    return Autoencoder(None if modelo is None else modelo.encoder)

def weight_decay(nome):
    return 1e-4 if nome == 'M3' else 0.0

def parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)

def testar(modelo, x, y, reconstrucao=False):
    modelo.train()
    start = time.perf_counter()
    out = modelo(x)
    assert out.shape == (x.shape if reconstrucao else (len(x), N_CLASSES))
    loss = F.mse_loss(out,x) if reconstrucao else F.cross_entropy(out,y)
    loss.backward()
    assert torch.isfinite(out).all() and torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in modelo.parameters())
    elapsed = time.perf_counter()-start
    modelo.eval()
    with torch.no_grad():
        a,b = modelo(x),modelo(x)
        assert torch.allclose(a,b)
    return dict(parametros=parametros(modelo),saida=list(out.shape),perda=float(loss.detach()),forward_backward_s=elapsed)

def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    x = torch.randn(8,*SHAPE)*0.15
    y = torch.arange(8)%N_CLASSES
    report = dict(status='OK',entrada=list(x.shape),threads=torch.get_num_threads(),dados='sinteticos',modelos={})
    for nome in ('M1','M2','M3','M4'):
        torch.manual_seed(42)
        m = criar_modelo(nome)
        if nome == 'M4':
            ae = criar_autoencoder(m)
            assert ae.encoder is m.encoder
            report['autoencoder'] = testar(ae,x,y,True)
            m.zero_grad(set_to_none=True)
        report['modelos'][nome] = testar(m,x,y)
        report['modelos'][nome]['weight_decay_proposto'] = weight_decay(nome)
    assert report['modelos']['M2']['parametros']==report['modelos']['M3']['parametros']==report['modelos']['M4']['parametros']
    out = Path(__file__).resolve().parents[1]/'06_Resultados'/'07C_modelos'
    out.mkdir(parents=True,exist_ok=True)
    (out/'validacao.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); print('Resultados:',out)

if __name__=='__main__': main()
