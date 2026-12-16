# Trabalhos Finais — CPE727 Aprendizado Profundo (2026/03)

Esta pasta reúne os trabalhos finais da disciplina **CPE727 – Aprendizado Profundo/2026/03** (PEE/COPPE/UFRJ). Cada aluno deve criar **uma pasta própria** aqui dentro, seguindo exatamente a estrutura e os nomes descritos abaixo.

---

## 1. Nome da pasta do aluno

A pasta deve se chamar `NomeSobrenome`:

- primeiro nome com a primeira letra maiúscula;
- sobrenome com a primeira letra maiúscula;
- tudo junto, **sem espaços**, sem acentos e sem caracteres especiais.

| Aluno            | Nome da pasta    |
|------------------|------------------|
| João Silva       | `JoaoSilva`      |
| Ana Beatriz Souza | `AnaSouza`      |
| Pedro Conceição  | `PedroConceicao` |
| Matheus Sotero   | `MatheusSotero`  |

---

## 2. Estrutura obrigatória

```
TrabalhosFinais/
└── NomeSobrenome/
    ├── artigo.pdf            # artigo desenvolvido durante a disciplina
    ├── apresentacao.pdf      # slides apresentados no trabalho final
    └── codigo/
        ├── README.md         # instruções para execução do código
        ├── Dockerfile        # ambiente necessário para executar o código
        └── ...               # códigos-fonte, scripts, notebooks, configs
```

### Descrição dos itens

| Item | Obrigatório | Descrição |
|------|:-----------:|-----------|
| `artigo.pdf` | ✅ | Versão final do artigo desenvolvido ao longo da disciplina. |
| `apresentacao.pdf` | ✅ | Slides utilizados na apresentação do trabalho final, em PDF. |
| `codigo/` | ✅ | Subpasta com todos os códigos utilizados no desenvolvimento do trabalho. |
| `codigo/Dockerfile` | ✅ | Arquivo com a configuração do ambiente (imagem base, dependências, etc.) necessária para executar os códigos. |
| `codigo/README.md` | ✅ | Instruções de como construir a imagem e executar os códigos. |

> **Atenção:** os nomes dos arquivos devem ser exatamente `artigo.pdf`, `apresentacao.pdf` e `Dockerfile` (minúsculas, sem acentos). Trabalhos fora do padrão podem não ser avaliados corretamente.

---

## 3. O que o `README.md` do código deve conter

O `codigo/README.md` deve permitir que qualquer pessoa reproduza os resultados do artigo. Inclua, no mínimo:

1. **Descrição** — breve resumo do que o código faz e como se relaciona com o artigo.
2. **Organização dos arquivos** — o que há em cada arquivo/subpasta.
3. **Dados** — de onde vêm os dados, como obtê-los e onde colocá-los (não envie bases grandes ao repositório; veja a seção 5).
4. **Construção da imagem Docker** — comando para construir a imagem.
5. **Execução** — comandos para treinar, avaliar e gerar as figuras/tabelas do artigo.
6. **Requisitos de hardware** — por exemplo, se é necessária GPU, memória mínima, tempo aproximado de execução.
7. **Resultados esperados** — onde os resultados são salvos e o que deve ser obtido.

### Exemplo mínimo de `codigo/README.md`

````markdown
# Código — <Título do trabalho>

## Construção da imagem
```bash
docker build -t cpe727-nomesobrenome .
```

## Execução
```bash
docker run --rm -v $(pwd)/dados:/app/dados -v $(pwd)/resultados:/app/resultados cpe727-nomesobrenome python treinar.py
```

Para usar GPU (requer NVIDIA Container Toolkit):
```bash
docker run --rm --gpus all -v $(pwd)/dados:/app/dados cpe727-nomesobrenome python treinar.py
```

## Resultados
As métricas e figuras são salvas em `resultados/`.
````

### Exemplo mínimo de `Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "main.py"]
```

> Fixe as versões das bibliotecas no `requirements.txt` (ex.: `torch==2.5.1`) para garantir a reprodutibilidade.

---

## 4. Como submeter o trabalho

1. Faça um **fork** deste repositório.
2. Crie sua pasta em `TrabalhosFinais/NomeSobrenome/` com a estrutura acima.
3. Verifique se a imagem Docker é construída e se o código executa seguindo o seu próprio `README.md`.
4. Faça o commit e abra um **Pull Request** para este repositório com o título:
   `Trabalho Final - Nome Sobrenome`.
5. Altere **apenas** arquivos dentro da sua própria pasta.

---

## 5. Boas práticas

- **Não envie** bases de dados grandes, checkpoints de modelos pesados ou arquivos binários desnecessários. Disponibilize-os por link (Google Drive, Zenodo, Hugging Face, etc.) e explique como baixá-los no `README.md`.
- Não inclua senhas, tokens ou chaves de API no código.
- Use caminhos relativos no código, nunca caminhos absolutos da sua máquina.
- Fixe sementes aleatórias (`seed`) para que os resultados sejam reproduzíveis.
- Adicione um `.gitignore` na sua pasta, se necessário (ex.: `__pycache__/`, `.ipynb_checkpoints/`, `*.pt`).

---

## 6. Checklist antes do Pull Request

- [ ] Pasta nomeada no formato `NomeSobrenome`
- [ ] `artigo.pdf` presente
- [ ] `apresentacao.pdf` presente
- [ ] Subpasta `codigo/` com todos os códigos
- [ ] `codigo/Dockerfile` presente e funcional
- [ ] `codigo/README.md` com instruções completas de execução
- [ ] Nenhum arquivo grande ou sensível incluído
- [ ] Alterações restritas à minha pasta
