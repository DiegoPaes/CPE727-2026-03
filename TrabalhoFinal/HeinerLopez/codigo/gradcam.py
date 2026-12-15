"""Grad-CAM dos cinco modelos sobre as mesmas imagens do teste, com o modelo final ou o checkpoint de um fold."""
import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import timm
from torchvision import datasets
import matplotlib.pyplot as plt
import modelo_cnn as mc  # reutiliza as arquiteturas, a transformação do teste e os caminhos dos scripts de treino

MODELOS = ['cnn', 'LeNet-5', 'ResNet50', 'ViT-16', 'ViT-32']  # ordem das tabelas do artigo
NOMES_TIMM = {'ResNet50': 'resnet50', 'ViT-16': 'vit_base_patch16_224', 'ViT-32': 'vit_base_patch32_224'}
NOMES_EXIBICAO = {'cnn': 'CNN'}
MEDIA, DESVIO = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])  # a normalização do ImageNet usada no treino
SEMENTE = 42  # a mesma semente escolhe sempre as mesmas imagens
DEVICE = mc.DEVICE


def criar_arquitetura(nome):
    if nome == 'cnn':
        modelo = mc.criar_cnn_customizada()
    elif nome == 'LeNet-5':
        modelo = mc.criar_lenet5()
    else:
        modelo = timm.create_model(NOMES_TIMM[nome], pretrained=False, num_classes=mc.NUM_CLASSES)  # os pesos vêm do arquivo salvo
    return modelo.to(DEVICE).eval()


def caminho_pesos(nome, experimento, origem, fold):
    base = mc.DIRETORIO_MODELOS
    if origem == 'final':
        return os.path.join(base, 'finais', f'{nome}_{experimento}.pth')
    arquivo = f'best_{nome}_{experimento}_fold_{fold}.pth'
    novo = os.path.join(base, 'folds', arquivo)
    antigo = os.path.join(os.path.dirname(base), arquivo)  # checkpoints gravados na pasta dos scripts por execuções antigas
    return novo if os.path.exists(novo) else antigo


def carregar_pesos(modelo, caminho):
    if not os.path.exists(caminho):
        raise SystemExit(f"   ❌ {caminho} não existe. Para o modelo final rode retreinar_modelo_final.py; para um fold use --origem fold.")
    estado = torch.load(caminho, map_location=DEVICE)
    if isinstance(estado, dict) and 'state_dict' in estado:
        estado = estado['state_dict']  # modelo final salvo com metadados
    modelo.load_state_dict(estado)  # checkpoint de fold: state_dict puro


def camada_alvo(modelo, nome):
    if nome in ('cnn', 'LeNet-5'):
        return modelo.bloco2[1]  # ativação logo após a segunda convolução
    if nome == 'ResNet50':
        return modelo.layer4[-1]  # último bloco residual
    return modelo.blocks[-1].norm1  # ViT: entrada do último bloco de atenção


def _tokens_para_grade(x, modelo):
    """(B, tokens, C) -> (B, C, H, W): descarta o token de classe e reorganiza os tokens de patches em grade."""
    x = x[:, modelo.num_prefix_tokens:, :]
    lado = int(round(x.shape[1] ** 0.5))
    return x.reshape(x.shape[0], lado, lado, x.shape[2]).permute(0, 3, 1, 2)


def gradcam(modelo, nome, x, classe_fixa):
    """Devolve (mapas 224x224 em [0,1], P(MAL)). classe_fixa = 1 explica sempre MAL; None explica a classe prevista."""
    guardado = {}
    gancho = camada_alvo(modelo, nome).register_forward_hook(lambda _m, _e, saida: guardado.__setitem__('a', saida))
    try:
        modelo.zero_grad(set_to_none=True)
        logits = modelo(x)
        alvo = torch.full((x.shape[0],), classe_fixa, device=x.device) if classe_fixa is not None else logits.argmax(1)
        ativ = guardado['a']
        grad = torch.autograd.grad(logits.gather(1, alvo[:, None]).sum(), ativ)[0]
    finally:
        gancho.remove()
    if nome.startswith('ViT'):
        ativ, grad = _tokens_para_grade(ativ, modelo), _tokens_para_grade(grad, modelo)
    pesos = grad.mean(dim=(2, 3), keepdim=True)
    mapa = torch.relu((pesos * ativ).sum(dim=1, keepdim=True))
    mapa = F.interpolate(mapa, size=(mc.IMAGE_SIZE, mc.IMAGE_SIZE), mode='bilinear', align_corners=False)[:, 0]
    minimo = mapa.amin(dim=(1, 2), keepdim=True)
    maximo = mapa.amax(dim=(1, 2), keepdim=True)
    mapa = (mapa - minimo) / (maximo - minimo + 1e-8)  # normalização por imagem: o mapa mostra onde, não quanto
    return mapa.detach().cpu().numpy(), torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()


def _normalizar_mapa(mapa_grade):
    """(B, P) de patches -> (B, 224, 224) em [0, 1], normalizado por imagem."""
    lado = int(round(mapa_grade.shape[1] ** 0.5))
    mapa = mapa_grade.reshape(-1, 1, lado, lado)
    mapa = F.interpolate(mapa, size=(mc.IMAGE_SIZE, mc.IMAGE_SIZE), mode='bilinear', align_corners=False)[:, 0]
    minimo = mapa.amin(dim=(1, 2), keepdim=True)
    maximo = mapa.amax(dim=(1, 2), keepdim=True)
    return ((mapa - minimo) / (maximo - minimo + 1e-8)).detach().cpu().numpy()


def atencao_vit(modelo, x, classe_fixa):
    """Devolve (rollout, grad-rollout), mapas 224x224 em [0,1]: propagação de atenção (Abnar e Zuidema, 2020) e a variante ponderada por gradiente (Chefer et al., 2021)."""
    blocos = list(modelo.blocks)
    if not all(hasattr(b.attn, 'fused_attn') for b in blocos):
        raise SystemExit("   ❌ Esta versão do timm não expõe attn.fused_attn; não é possível extrair as matrizes de atenção.")
    atencoes, ganchos, fused_original = [], [], [b.attn.fused_attn for b in blocos]
    try:
        for b in blocos:
            b.attn.fused_attn = False  # sem a atenção fundida, a matriz softmax existe e pode ser capturada
            ganchos.append(b.attn.attn_drop.register_forward_hook(lambda _m, _e, saida: atencoes.append(saida)))
        modelo.zero_grad(set_to_none=True)
        logits = modelo(x)
        alvo = torch.full((x.shape[0],), classe_fixa, device=x.device) if classe_fixa is not None else logits.argmax(1)
        grads = torch.autograd.grad(logits.gather(1, alvo[:, None]).sum(), atencoes)
    finally:
        for g in ganchos:
            g.remove()
        for b, valor in zip(blocos, fused_original):
            b.attn.fused_attn = valor
    n = atencoes[0].shape[-1]
    identidade = torch.eye(n, device=x.device)
    rollout = identidade.expand(x.shape[0], n, n).clone()
    grad_rollout = rollout.clone()
    for a, g in zip(atencoes, grads):
        a = a.detach()
        medio = a.mean(dim=1)  # média das cabeças
        medio = (medio + identidade) / 2  # conexão residual: 0,5 A + 0,5 I; as linhas continuam somando 1
        rollout = medio @ rollout
        ponderado = (g * a).clamp(min=0).mean(dim=1)  # só contribuições positivas para a classe explicada
        ponderado = (ponderado + identidade) / 2
        ponderado = ponderado / ponderado.sum(dim=-1, keepdim=True)
        grad_rollout = ponderado @ grad_rollout
    prefixo = modelo.num_prefix_tokens
    return _normalizar_mapa(rollout[:, 0, prefixo:]), _normalizar_mapa(grad_rollout[:, 0, prefixo:])  # linha do token de classe -> patches


def escolher_imagens(dataset, n_por_classe):
    """Sorteia, com semente fixa, n imagens de cada classe; sem escolher acertos nem erros, e as mesmas para todos os modelos."""
    rng = np.random.default_rng(SEMENTE)
    alvos = np.array(dataset.targets)
    indices = []
    for classe in range(len(dataset.classes)):
        candidatos = np.where(alvos == classe)[0]
        indices += sorted(rng.choice(candidatos, size=n_por_classe, replace=False).tolist())
    return indices


def _imagem_para_exibir(tensor):
    return np.clip(tensor.numpy().transpose(1, 2, 0) * DESVIO + MEDIA, 0, 1)  # desfaz a normalização do ImageNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modelos', nargs='+', choices=MODELOS, default=MODELOS)
    parser.add_argument('--origem', choices=['final', 'fold'], default='final', help="modelo final (padrão) ou checkpoint de um fold")
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1, help="número do fold, se --origem fold")
    parser.add_argument('--experimento', choices=['E1', 'E2'], default='E2', help="E2 por padrão (o LeNet-5 E1 prevê só BEN)")
    parser.add_argument('--n-por-classe', type=int, default=4, help="imagens sorteadas de cada classe")
    parser.add_argument('--classe', choices=['mal', 'pred'], default='mal', help="classe explicada: MAL (padrão, comparável) ou a prevista")
    parser.add_argument('--sem-atencao', action='store_true', help="não gera a figura extra com rollout e grad-rollout dos ViT")
    parser.add_argument('--saida', default=os.path.join(mc.DIRETORIO_GRAFICA, 'gradcam'))
    args = parser.parse_args()
    os.makedirs(args.saida, exist_ok=True)

    teste = datasets.ImageFolder(root=f'{mc.DATA_DIR}/test', transform=mc.test_transform)
    indices = escolher_imagens(teste, args.n_por_classe)
    lote = torch.stack([teste[i][0] for i in indices])
    verdadeiras = [teste.classes[teste.targets[i]] for i in indices]
    classe_fixa = 1 if args.classe == 'mal' else None
    rotulo_origem = 'final' if args.origem == 'final' else f'fold{args.fold}'

    mapas, probs, atencao = {}, {}, {}
    for nome in args.modelos:
        modelo = criar_arquitetura(nome)
        caminho = caminho_pesos(nome, args.experimento, args.origem, args.fold)
        carregar_pesos(modelo, caminho)
        print(f"   ✅ {nome}: pesos de {caminho}")
        mapas[nome], probs[nome] = gradcam(modelo, nome, lote.to(DEVICE), classe_fixa)
        if nome.startswith('ViT') and not args.sem_atencao:
            atencao[nome] = atencao_vit(modelo, lote.to(DEVICE), classe_fixa)
        del modelo
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    colunas = 1 + len(args.modelos)
    fig, eixos = plt.subplots(len(indices), colunas, figsize=(2.3 * colunas, 2.3 * len(indices)), squeeze=False)
    for linha, i in enumerate(indices):
        eixos[linha][0].imshow(_imagem_para_exibir(lote[linha]))
        eixos[linha][0].set_ylabel(verdadeiras[linha], fontsize=10)
        for coluna, nome in enumerate(args.modelos, start=1):
            eixo = eixos[linha][coluna]
            eixo.imshow(_imagem_para_exibir(lote[linha]))
            eixo.imshow(mapas[nome][linha], cmap='jet', alpha=0.45, vmin=0, vmax=1)
            eixo.set_xlabel(f"P(MAL) = {probs[nome][linha]:.2f}", fontsize=8)
    for eixo in eixos.ravel():
        eixo.set_xticks([])
        eixo.set_yticks([])
    eixos[0][0].set_title('Original', fontsize=10)
    for coluna, nome in enumerate(args.modelos, start=1):
        eixos[0][coluna].set_title(NOMES_EXIBICAO.get(nome, nome), fontsize=10)
    fig.tight_layout()
    base = f"gradcam_{args.experimento}_{rotulo_origem}"
    fig.savefig(os.path.join(args.saida, base + '.png'), dpi=200)
    plt.close(fig)

    if atencao:
        vits = [n for n in args.modelos if n in atencao]
        colunas = 1 + 3 * len(vits)
        fig, eixos = plt.subplots(len(indices), colunas, figsize=(2.3 * colunas, 2.3 * len(indices)), squeeze=False)
        for linha in range(len(indices)):
            eixos[linha][0].imshow(_imagem_para_exibir(lote[linha]))
            eixos[linha][0].set_ylabel(verdadeiras[linha], fontsize=10)
            coluna = 1
            for nome in vits:
                for mapa in (mapas[nome][linha], atencao[nome][0][linha], atencao[nome][1][linha]):
                    eixos[linha][coluna].imshow(_imagem_para_exibir(lote[linha]))
                    eixos[linha][coluna].imshow(mapa, cmap='jet', alpha=0.45, vmin=0, vmax=1)
                    coluna += 1
        for eixo in eixos.ravel():
            eixo.set_xticks([])
            eixo.set_yticks([])
        eixos[0][0].set_title('Original', fontsize=10)
        coluna = 1
        for nome in vits:
            for metodo in ('Grad-CAM', 'Rollout', 'Grad-rollout'):
                eixos[0][coluna].set_title(f"{nome}\n{metodo}", fontsize=9)
                coluna += 1
        fig.tight_layout()
        fig.savefig(os.path.join(args.saida, base + '_vit_atencao.png'), dpi=200)
        plt.close(fig)

    with open(os.path.join(args.saida, base + '_imagens.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Imagens do teste usadas (semente {SEMENTE}, {args.n_por_classe} por classe); classe explicada: {args.classe}\n")
        f.write(f"Pesos: {args.experimento}, origem {rotulo_origem}\n\n")
        f.write(f"{'imagem':<40}{'classe':<8}" + "".join(f"{NOMES_EXIBICAO.get(n, n):>10}" for n in args.modelos) + "\n")
        for linha, i in enumerate(indices):
            f.write(f"{os.path.basename(teste.samples[i][0]):<40}{verdadeiras[linha]:<8}"
                    + "".join(f"{probs[n][linha]:>10.3f}" for n in args.modelos) + "\n")
    print(f"   🖼️ Figura e lista de imagens salvas em {args.saida}")


if __name__ == '__main__':
    main()
