import os
import json
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
try:
    import timm  # não é necessário para a CNN customizada, só entraria se este gerenciador somasse um modelo do timm
except ImportError:
    timm = None
from tqdm import tqdm
from multiprocessing import freeze_support
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, average_precision_score, matthews_corrcoef,
                              confusion_matrix, roc_curve, precision_recall_curve)
import matplotlib
matplotlib.use("module://mplcairo.base")
import matplotlib.pyplot as plt

torch.backends.cudnn.benchmark = True
# ============================================
# CONFIGURAÇÕES
# ============================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
IMAGE_SIZE = 224
NUM_CLASSES = 2
DATA_DIR = "/home/hlopez/ufrj/_imagens_vit"
N_FOLDS = 5
RANDOM_STATE = 42
USE_AMP = True
NUM_WORKERS = 4
PIN_MEMORY = True
CLASSES = ['BEN', 'MAL']  # ordem alfabética do ImageFolder: 0=BEN, 1=MAL
# ============================================
# VARIÁVEIS DO MODELO
# ============================================
NOME_MODELO = "cnn"  # sem NOME_MODELO_COMPLETO: a CNN não vem do timm, usa model_factory
DIRETORIO_GRAFICA = "/home/hlopez/ufrj/_codigo_deep_learning_comparison/_graficas"
DIRETORIO_RESULTADOS = "/home/hlopez/ufrj/_codigo_deep_learning_comparison/_resultados"
os.makedirs(DIRETORIO_GRAFICA, exist_ok=True)
os.makedirs(os.path.join(DIRETORIO_GRAFICA, "comparativos"), exist_ok=True)
os.makedirs(DIRETORIO_RESULTADOS, exist_ok=True)
DIRETORIO_MODELOS = "/home/hlopez/ufrj/_codigo_deep_learning_comparison/_modelos"  # finais/ guarda os modelos finais; folds/, os checkpoints temporários da validação cruzada
os.makedirs(os.path.join(DIRETORIO_MODELOS, "folds"), exist_ok=True)


def print_mensagem(mensagem):
    print("-"*50)  # separador visual usado em todo o log de execução
    print(mensagem)
    print("-"*50)


def _serializavel(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()  # numpy não é serializável em JSON, convertemos para tipo nativo
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Tipo não serializável: {type(obj)}")


def salvar_modelo_final(modelo, nome, experimento, epocas):
    """Grava o modelo final em _modelos/finais/<nome>_<experimento>.pth, com metadados para o gradcam.py e o retreino."""
    pasta = os.path.join(DIRETORIO_MODELOS, 'finais')
    os.makedirs(pasta, exist_ok=True)
    caminho = os.path.join(pasta, f'{nome}_{experimento}.pth')
    torch.save({'state_dict': modelo.state_dict(), 'nome': nome, 'experimento': experimento, 'epocas': epocas}, caminho)
    print(f"   💾 Modelo final {nome} {experimento} salvo em {caminho}")


# ============================================
# TRANSFORMAÇÕES
# ============================================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ============================================
# EARLY STOPPING
# ============================================
class EarlyStopping:
    """Interrompe o treino quando a perda de validação para de melhorar, guardando sempre o melhor checkpoint."""
    def __init__(self, patience=5, verbose=True, delta=0, path='best_model.pth'):
        self.patience = patience  # nº de épocas sem melhora toleradas antes de parar
        self.verbose = verbose
        self.delta = delta
        self.path = path
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'   ⚠️ EarlyStopping: {self.counter}/{self.patience} sem melhora')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f'   ✅ Perda de validação caiu ({self.val_loss_min:.6f} → {val_loss:.6f}). Salvando modelo...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss


# ============================================
# MÉTRICAS (Seção 5 do documento de metodologia)
# ============================================
class Metricas:
    """Reúne o conjunto de métricas robustas ao desbalanceio exigidas pela metodologia."""
    @staticmethod
    def calcular(y_true, y_pred, y_prob):
        y_true, y_pred, y_prob = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_prob)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        especificidade = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # taxa de acerto na classe BEN
        tem_as_duas_classes = len(set(y_true)) > 1  # AUC não existe se só há uma classe presente no lote
        return {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
            'precision_mal': float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
            'recall_mal': float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
            'specificity_ben': float(especificidade),
            'f1_mal': float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
            'auc_roc': float(roc_auc_score(y_true, y_prob)) if tem_as_duas_classes else float('nan'),
            'auc_pr': float(average_precision_score(y_true, y_prob)) if tem_as_duas_classes else float('nan'),
            'mcc': float(matthews_corrcoef(y_true, y_pred))
        }


# ============================================
# CNN CUSTOMIZADA (réplica em PyTorch da CNN original em Keras)
# ============================================
def _dim_apos_bloco_conv(tamanho):
    tamanho = tamanho - 3 + 1  # convolução 3x3 sem padding, igual ao 'valid' do Keras
    return tamanho // 2  # max pooling 2x2, stride 2


class CNNCustom(nn.Module):
    """Mesma CNN do script original (dois blocos conv + densa), sem pesos pré-treinados, agora em 224x224."""
    def __init__(self, num_classes=NUM_CLASSES, tamanho_entrada=IMAGE_SIZE):
        super().__init__()
        self.bloco1 = nn.Sequential(nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25))
        self.bloco2 = nn.Sequential(nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25))
        dim_final = _dim_apos_bloco_conv(_dim_apos_bloco_conv(tamanho_entrada))  # tamanho do mapa de features após os dois blocos
        self.oculta = nn.Linear(64 * dim_final * dim_final, 128)
        self.dropout_denso = nn.Dropout(0.45)
        self.saida = nn.Linear(128, num_classes)  # logits crus — o softmax é aplicado fora do modelo, não aqui dentro

    def forward(self, x):
        x = self.bloco1(x)
        x = self.bloco2(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.oculta(x))
        x = self.dropout_denso(x)
        return self.saida(x)


def criar_cnn_customizada():
    return CNNCustom()  # fábrica usada pelo ModelExperiment no lugar do timm.create_model


# ============================================
# LeNet-5 (LeCun et al., 1998), adaptada a entrada RGB 224x224
# ============================================
def _dim_apos_bloco_lenet(tamanho):
    tamanho = tamanho - 5 + 1  # convolução 5x5 sem padding
    return tamanho // 2  # average pooling 2x2, stride 2


class LeNet5(nn.Module):
    """LeNet-5 clássica (LeCun et al., 1998) com entrada RGB 224x224 e C5 como camada densa, treinada do zero."""
    def __init__(self, num_classes=NUM_CLASSES, tamanho_entrada=IMAGE_SIZE):
        super().__init__()
        self.bloco1 = nn.Sequential(nn.Conv2d(3, 6, 5), nn.Tanh(), nn.AvgPool2d(2))
        self.bloco2 = nn.Sequential(nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2))
        dim_final = _dim_apos_bloco_lenet(_dim_apos_bloco_lenet(tamanho_entrada))  # 224 -> 110 -> 53
        self.oculta1 = nn.Linear(16 * dim_final * dim_final, 120)
        self.oculta2 = nn.Linear(120, 84)
        self.saida = nn.Linear(84, num_classes)  # logits crus, como na CNN customizada

    def forward(self, x):
        x = self.bloco1(x)
        x = self.bloco2(x)
        x = torch.flatten(x, 1)
        x = torch.tanh(self.oculta1(x))
        x = torch.tanh(self.oculta2(x))
        return self.saida(x)


def criar_lenet5():
    return LeNet5()  # fábrica usada pelo ModelExperiment no lugar do timm.create_model


# ============================================
# EXPERIMENTO DE UM MODELO (arquitetura única)
# ============================================
class ModelExperiment:
    """Encapsula uma arquitetura e todo o seu ciclo de treino/avaliação, para poder ser somada a outras no mesmo gerenciador de CV."""
    def __init__(self, nome, model_name_timm=None, model_factory=None):
        self.nome = nome  # identificador curto usado nos arquivos de saída
        self.model_name_timm = model_name_timm  # nome reconhecido pelo timm.create_model (ResNet, ViT, Swin)
        self.model_factory = model_factory  # usado por arquiteturas sem timm, como a CNN customizada

    def criar_modelo(self):
        if self.model_factory is not None:
            modelo = self.model_factory()  # arquitetura customizada, treinada do zero (sem pesos pré-treinados)
        else:
            modelo = timm.create_model(self.model_name_timm, pretrained=True, num_classes=NUM_CLASSES)
        return modelo.to(DEVICE)

    def contar_parametros(self, modelo):
        return int(sum(p.numel() for p in modelo.parameters() if p.requires_grad))  # custo estrutural do modelo

    def calcular_pesos_classe(self, labels):
        n_ben, n_mal = labels.count(0), labels.count(1)  # contagem sobre o conjunto de desenvolvimento
        peso_mal = n_ben / n_mal  # ponderação inversa à frequência (Seção 1 do documento)
        print(f"   ⚖️ Peso de classe calculado sobre o desenvolvimento: BEN=1.0, MAL={peso_mal:.4f}")
        return torch.tensor([1.0, peso_mal]).to(DEVICE)

    def _rodar_epoca(self, modelo, loader, criterion, optimizer=None, scaler=None):
        treinando = optimizer is not None
        modelo.train() if treinando else modelo.eval()
        total_loss, y_true, y_pred, y_prob = 0.0, [], [], []
        with torch.set_grad_enabled(treinando):
            loop = tqdm(loader, desc=f"{self.nome} [{'treino' if treinando else 'avaliação'}]", leave=False)
            for images, labels in loop:
                images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
                if treinando:
                    optimizer.zero_grad()
                if USE_AMP and DEVICE.type == 'cuda':
                    with torch.amp.autocast('cuda'):
                        outputs = modelo(images)
                        loss = criterion(outputs, labels)
                    if treinando:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                else:
                    outputs = modelo(images)
                    loss = criterion(outputs, labels)
                    if treinando:
                        loss.backward()
                        optimizer.step()
                total_loss += loss.item()
                y_prob.extend(torch.softmax(outputs, dim=1)[:, 1].detach().cpu().numpy())  # probabilidade da classe MAL
                y_pred.extend(outputs.argmax(1).detach().cpu().numpy())
                y_true.extend(labels.cpu().numpy())
                loop.set_postfix(loss=loss.item())
        metricas = Metricas.calcular(y_true, y_pred, y_prob)
        return total_loss / len(loader), metricas, np.array(y_true), np.array(y_pred), np.array(y_prob)

    def treinar_fold(self, train_loader, val_loader, fold, experimento, class_weights=None):
        print_mensagem(f"🔄 {self.nome} [{experimento}] - Fold {fold+1}/{N_FOLDS}")
        modelo = self.criar_modelo()
        criterion = nn.CrossEntropyLoss(weight=class_weights)  # os pesos só entram no experimento E2
        optimizer = torch.optim.AdamW(modelo.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-7)
        scaler = torch.amp.GradScaler('cuda') if USE_AMP and DEVICE.type == 'cuda' else None
        caminho_checkpoint = os.path.join(DIRETORIO_MODELOS, 'folds', f'best_{self.nome}_{experimento}_fold_{fold+1}.pth')
        parada = EarlyStopping(patience=5, verbose=True, path=caminho_checkpoint)
        history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        for epoch in range(EPOCHS):
            train_loss, train_metrics, *_ = self._rodar_epoca(modelo, train_loader, criterion, optimizer, scaler)
            val_loss, val_metrics, *_ = self._rodar_epoca(modelo, val_loader, criterion)
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_metrics['accuracy'])
            history['val_acc'].append(val_metrics['accuracy'])
            print(f"   📊 Época {epoch+1}: perda treino={train_loss:.4f} | perda val (ponderada)={val_loss:.4f} | acc val={val_metrics['accuracy']:.4f}")
            scheduler.step(val_loss)
            parada(val_loss, modelo)
            if parada.early_stop:
                print(f"   ⛔ Early stopping ativado na época {epoch+1}")
                break
        modelo.load_state_dict(torch.load(caminho_checkpoint))  # sempre avalia o melhor checkpoint, não a última época
        _, metrics_final, y_true_val, _, y_prob_val = self._rodar_epoca(modelo, val_loader, criterion)
        return {'history': history, 'metrics': metrics_final, 'epoca_parada': len(history['val_loss']),
                'oof_true': y_true_val.tolist(), 'oof_prob': y_prob_val.tolist()}

    def treinar_modelo_final(self, train_loader_full, epocas_fixas, class_weights=None):
        print_mensagem(f"🔄 {self.nome} - modelo final com 100% do desenvolvimento ({epocas_fixas} épocas)")
        modelo = self.criar_modelo()
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(modelo.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = CosineAnnealingLR(optimizer, T_max=epocas_fixas)  # sem fold de validação, o LR segue um cronograma fixo
        scaler = torch.amp.GradScaler('cuda') if USE_AMP and DEVICE.type == 'cuda' else None
        history = {'train_loss': [], 'train_acc': []}
        tempos_epoca = []
        for epoch in range(epocas_fixas):
            inicio = time.time()
            train_loss, train_metrics, *_ = self._rodar_epoca(modelo, train_loader_full, criterion, optimizer, scaler)
            tempos_epoca.append(time.time() - inicio)
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_metrics['accuracy'])
            scheduler.step()
            print(f"   📊 Época {epoch+1}/{epocas_fixas}: perda treino={train_loss:.4f}, acc treino={train_metrics['accuracy']:.4f}")
        return modelo, history, float(np.mean(tempos_epoca))

    @staticmethod
    def otimizar_limiar(y_true, y_prob):
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)  # varre limiares candidatos sobre a validação interna
        melhor = float(thresholds[np.argmax(tpr - fpr)])  # estatística J de Youden (Seção 3.1)
        print(f"   🎯 Limiar ótimo (Youden's J), fora do fold: {melhor:.4f}")
        return melhor

    def avaliar_teste(self, modelo, test_loader, limiar=0.5):
        _, _, y_true, _, y_prob = self._rodar_epoca(modelo, test_loader, nn.CrossEntropyLoss())
        y_pred = (y_prob >= limiar).astype(int)  # reaplica o limiar escolhido em E3, ou 0.5 em E1/E2
        return Metricas.calcular(y_true, y_pred, y_prob), y_true, y_pred, y_prob

    def medir_tempo_inferencia(self, modelo, loader):
        modelo.eval()
        n_imagens, tempo_total = 0, 0.0
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(DEVICE, non_blocking=True)
                inicio = time.time()
                modelo(images)
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()  # sem isso o tempo medido não reflete o processamento real da GPU
                tempo_total += time.time() - inicio
                n_imagens += images.size(0)
        return (tempo_total / n_imagens) * 1000  # milissegundos por imagem

    def medir_vram_pico(self):
        return torch.cuda.max_memory_allocated() / 1024**3 if DEVICE.type == 'cuda' else 0.0  # em GB


# ============================================
# GERENCIADOR DE VALIDAÇÃO CRUZADA (permite somar outros modelos)
# ============================================
class GerenciadorValidacaoCruzada:
    """Roda E1/E2/E3 para um ou mais modelos sobre os mesmos folds. A comparação entre arquiteturas fica em comparar_modelos.py."""
    def __init__(self, full_dataset, test_dataset, resultados_dir):
        self.full_dataset = full_dataset
        self.test_dataset = test_dataset
        self.resultados_dir = resultados_dir
        self.modelos = []  # aqui entram os ModelExperiment desta e de outras arquiteturas
        self.labels_full = [label for _, label in full_dataset]
        self.folds = self._carregar_ou_criar_folds()

    def adicionar_modelo(self, model_experiment):
        self.modelos.append(model_experiment)  # outro script pode importar esta classe e somar seu próprio modelo aqui

    def _carregar_ou_criar_folds(self):
        caminho = os.path.join(self.resultados_dir, 'folds.pkl')
        if os.path.exists(caminho):
            print("   📁 Reaproveitando os folds já salvos por outro modelo (garante o mesmo split para todos)")
            with open(caminho, 'rb') as f:
                return pickle.load(f)
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        folds = list(skf.split(np.zeros(len(self.labels_full)), self.labels_full))
        with open(caminho, 'wb') as f:
            pickle.dump(folds, f)
        return folds

    def _loaders_fold(self, train_idx, val_idx):
        train_loader = DataLoader(Subset(self.full_dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True,
                                   num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, persistent_workers=True)
        val_loader = DataLoader(Subset(self.full_dataset, val_idx), batch_size=BATCH_SIZE, shuffle=False,
                                 num_workers=NUM_WORKERS // 2, pin_memory=PIN_MEMORY, persistent_workers=True)
        return train_loader, val_loader

    def rodar(self):
        test_loader = DataLoader(self.test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=NUM_WORKERS // 2, pin_memory=PIN_MEMORY, persistent_workers=True)
        train_loader_full = DataLoader(self.full_dataset, batch_size=BATCH_SIZE, shuffle=True,
                                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, persistent_workers=True)
        for modelo_exp in self.modelos:
            pesos_classe = modelo_exp.calcular_pesos_classe(self.labels_full)
            cv_e1, cv_e2, oof_true_e2, oof_prob_e2 = [], [], [], []
            for fold, (train_idx, val_idx) in enumerate(self.folds):
                train_loader, val_loader = self._loaders_fold(train_idx, val_idx)
                cv_e1.append(modelo_exp.treinar_fold(train_loader, val_loader, fold, 'E1', class_weights=None))
                r_e2 = modelo_exp.treinar_fold(train_loader, val_loader, fold, 'E2', class_weights=pesos_classe)
                cv_e2.append(r_e2)
                oof_true_e2.extend(r_e2['oof_true'])
                oof_prob_e2.extend(r_e2['oof_prob'])
            epocas_e1 = int(np.median([f['epoca_parada'] for f in cv_e1]))  # orçamento fixo, derivado da própria CV
            epocas_e2 = int(np.median([f['epoca_parada'] for f in cv_e2]))
            print(f"   🧮 Épocas do modelo final: E1={epocas_e1}, E2={epocas_e2} (mediana dos 5 folds)")
            if DEVICE.type == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            modelo_e1, hist_e1, _ = modelo_exp.treinar_modelo_final(train_loader_full, epocas_e1, class_weights=None)
            modelo_e2, hist_e2, tempo_epoca = modelo_exp.treinar_modelo_final(train_loader_full, epocas_e2, class_weights=pesos_classe)
            salvar_modelo_final(modelo_e1, modelo_exp.nome, 'E1', epocas_e1)
            salvar_modelo_final(modelo_e2, modelo_exp.nome, 'E2', epocas_e2)
            limiar_e3 = modelo_exp.otimizar_limiar(np.array(oof_true_e2), np.array(oof_prob_e2))  # nunca usa o teste
            metrics_e1, y_true_teste, y_pred_e1, y_prob_e1 = modelo_exp.avaliar_teste(modelo_e1, test_loader, limiar=0.5)
            metrics_e2, _, y_pred_e2, y_prob_e2 = modelo_exp.avaliar_teste(modelo_e2, test_loader, limiar=0.5)
            metrics_e3, _, y_pred_e3, _ = modelo_exp.avaliar_teste(modelo_e2, test_loader, limiar=limiar_e3)  # mesmo modelo de E2, só muda o limiar
            resultado = {
                'nome': modelo_exp.nome,
                'peso_mal': float(pesos_classe[1].item()),
                'epocas_finais': {'E1': epocas_e1, 'E2': epocas_e2},
                'limiar_e3': limiar_e3,
                'custo': {'n_parametros': modelo_exp.contar_parametros(modelo_e2), 'tempo_epoca_seg': tempo_epoca,
                          'tempo_inferencia_ms': modelo_exp.medir_tempo_inferencia(modelo_e2, test_loader),
                          'vram_pico_gb': modelo_exp.medir_vram_pico()},
                'cv': {'E1': [f['metrics'] for f in cv_e1], 'E2': [f['metrics'] for f in cv_e2]},
                'history_cv_e2': [f['history'] for f in cv_e2],
                'history_final': {'E1': hist_e1, 'E2': hist_e2},
                'teste': {'E1': {'metrics': metrics_e1},
                          'E2': {'metrics': metrics_e2, 'y_true': y_true_teste.tolist(), 'y_pred': y_pred_e2.tolist(), 'y_prob': y_prob_e2.tolist()},
                          'E3': {'metrics': metrics_e3, 'y_pred': y_pred_e3.tolist(), 'limiar': limiar_e3}}
            }
            self._salvar_resultado(modelo_exp.nome, resultado)
            self._graficos_individuais(modelo_exp.nome, resultado)
            self._salvar_tabela_resumo(modelo_exp.nome, resultado)

    def _salvar_resultado(self, nome, resultado):
        caminho = os.path.join(self.resultados_dir, f'{nome}_resultados.json')
        with open(caminho, 'w') as f:
            json.dump(resultado, f, default=_serializavel, indent=2)
        print(f"   💾 Resultados de {nome} salvos em {caminho}")

    def _salvar_tabela_resumo(self, nome, r):
        linhas = [f"Resumo do modelo: {nome}", f"Peso de classe (MAL): {r['peso_mal']:.4f}",
                  f"Épocas do modelo final: E1={r['epocas_finais']['E1']}  E2={r['epocas_finais']['E2']}",
                  f"Limiar ótimo E3 (Youden's J): {r['limiar_e3']:.4f}",
                  f"Parâmetros: {r['custo']['n_parametros']:,}  |  Tempo/época: {r['custo']['tempo_epoca_seg']:.2f}s  |  "
                  f"Inferência: {r['custo']['tempo_inferencia_ms']:.3f}ms/img  |  VRAM pico: {r['custo']['vram_pico_gb']:.2f}GB", ""]
        for exp in ['E1', 'E2', 'E3']:
            m = r['teste'][exp]['metrics']
            linhas.append(f"[Teste {exp}] " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
        linhas.append("")
        for exp in ['E1', 'E2']:
            valores = np.array([[f[k] for k in ['f1_mal', 'recall_mal', 'auc_pr', 'mcc']] for f in r['cv'][exp]])
            media, desvio = valores.mean(axis=0), valores.std(axis=0)
            ic = 1.96 * desvio / np.sqrt(len(valores))
            linhas.append(f"[CV {exp}] F1/Recall/AUC-PR/MCC = " +
                          "  ".join(f"{m:.4f}±{s:.4f} (IC95% ±{i:.4f})" for m, s, i in zip(media, desvio, ic)))
        with open(os.path.join(self.resultados_dir, f'{nome}_resumo.txt'), 'w') as f:
            f.write("\n".join(linhas))

    def _graficos_individuais(self, nome, r):
        pasta = DIRETORIO_GRAFICA
        plot_curva_aprendizado(r['history_final']['E2'], f"{nome} - Modelo Final (E2)", os.path.join(pasta, f"{nome}_curva_aprendizado.png"))
        plot_matriz_confusao(r['teste']['E2']['y_true'], r['teste']['E2']['y_pred'], f"{nome} - Matriz de Confusão (teste, E2)",
                             os.path.join(pasta, f"{nome}_matriz_confusao.png"))
        plot_roc_individual(r['teste']['E2']['y_true'], r['teste']['E2']['y_prob'], nome, os.path.join(pasta, f"{nome}_roc.png"))
        plot_pr_individual(r['teste']['E2']['y_true'], r['teste']['E2']['y_prob'], nome, os.path.join(pasta, f"{nome}_pr.png"))

# ============================================
# GRÁFICOS INDIVIDUAIS (Seção 6.1)
# ============================================
def plot_curva_aprendizado(history, titulo, caminho):
    epochs = np.arange(1, len(history['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, history['train_loss'], 'o-', color='blue', label='Perda Treino')
    if 'val_loss' in history:
        ax1.plot(epochs, history['val_loss'], 's-', color='orange', label='Perda Validação')
    ax1.set_xlabel('Época'), ax1.set_ylabel('Perda'), ax1.set_title('Perda'), ax1.legend(), ax1.grid(alpha=0.3)
    ax2.plot(epochs, history['train_acc'], 'o-', color='blue', label='Acurácia Treino')
    if 'val_acc' in history:
        ax2.plot(epochs, history['val_acc'], 's-', color='orange', label='Acurácia Validação')
    ax2.set_xlabel('Época'), ax2.set_ylabel('Acurácia'), ax2.set_ylim([0, 1.02]), ax2.legend(), ax2.grid(alpha=0.3)
    plt.suptitle(titulo, fontweight='bold')
    plt.tight_layout()
    plt.savefig(caminho, dpi=600, bbox_inches='tight')
    plt.close()


def plot_matriz_confusao(y_true, y_pred, titulo, caminho):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1], normalize='true')  # normalizada por linha, como pede o documento
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:.2%}", ha='center', va='center', color='black' if cm[i, j] < 0.6 else 'white')
    ax.set_xticks([0, 1]), ax.set_xticklabels(CLASSES), ax.set_yticks([0, 1]), ax.set_yticklabels(CLASSES)
    ax.set_xlabel('Predito'), ax.set_ylabel('Real'), ax.set_title(titulo)
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(caminho, dpi=600, bbox_inches='tight')
    plt.close()


def plot_roc_individual(y_true, y_prob, nome, caminho):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='#3498DB', label=f'{nome} (AUC={auc:.3f})')
    plt.plot([0, 1], [0, 1], '--', color='gray')
    plt.xlabel('Falso Positivo'), plt.ylabel('Verdadeiro Positivo'), plt.title(f'Curva ROC - {nome}'), plt.legend()
    plt.tight_layout()
    plt.savefig(caminho, dpi=600, bbox_inches='tight')
    plt.close()


def plot_pr_individual(y_true, y_prob, nome, caminho):
    precisao, recall, _ = precision_recall_curve(y_true, y_prob)
    auc_pr = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precisao, color='#E74C3C', label=f'{nome} (AUC-PR={auc_pr:.3f})')
    plt.xlabel('Recall'), plt.ylabel('Precisão'), plt.title(f'Curva Precision-Recall - {nome}'), plt.legend()
    plt.tight_layout()
    plt.savefig(caminho, dpi=600, bbox_inches='tight')
    plt.close()


# ============================================
# FUNÇÃO PRINCIPAL
# ============================================
def main():
    print("🚀 Iniciando validação cruzada — CNN customizada e LeNet-5, mesma base de imagens dos demais modelos")
    print(f"✅ Dispositivo: {DEVICE}")
    if DEVICE.type == 'cuda':
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    full_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/train', transform=train_transform)  # mesmo desenvolvimento dos outros 4 modelos
    test_dataset = datasets.ImageFolder(root=f'{DATA_DIR}/test', transform=test_transform)  # mesmo teste held-out dos outros 4 modelos
    print(f"✅ Classes: {full_dataset.classes}  |  Desenvolvimento: {len(full_dataset)}  |  Teste: {len(test_dataset)}")
    gerenciador = GerenciadorValidacaoCruzada(full_dataset, test_dataset, DIRETORIO_RESULTADOS)
    gerenciador.adicionar_modelo(ModelExperiment(NOME_MODELO, model_factory=criar_cnn_customizada))
    gerenciador.adicionar_modelo(ModelExperiment('LeNet-5', model_factory=criar_lenet5))  # mesmo LR (1e-3) e protocolo da CNN
    # ResNet50 e ViTs rodam em modelo_transformer.py (mesmos folds); a comparação entre modelos fica só em comparar_modelos.py
    gerenciador.rodar()
    print_mensagem("📊 EXECUÇÃO CONCLUÍDA — resultados e gráficos individuais salvos; rode comparar_modelos.py para a comparação")


if __name__ == '__main__':
    freeze_support()
    main()
