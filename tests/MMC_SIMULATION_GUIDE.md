# Simulacao externa do MMC full bridge

O modulo `src/MMC_equations.py` implementa as equacoes de estado e de saida do MMC. A logica de chaveamento pode ficar em outro arquivo: a cada passo de simulacao, o controlador externo calcula os estados das chaves, atualiza `MMC_equations.switch_states` e chama o integrador `RK4` com `MMC_equations.dxdt`.

O arquivo `tests/mmc_simulation_example.py` demonstra esse fluxo usando a mesma logica de PWM por deslocamento de fase do bloco `if __name__ == "__main__"` em `MMC_equations.py`. Neste exemplo, a amplitude do indice de modulacao e `0.66667`.

## Executar o exemplo

Na raiz do repositorio, execute:

```powershell
python tests/mmc_simulation_example.py
```

O script executa 0,1 s de simulacao com passo de 1 us, mostra o progresso e abre graficos das correntes e tensoes calculadas.

## Contrato de `switch_states`

`MMC_equations.switch_states` e um vetor NumPy unidimensional com `2 * phases * N` elementos. Para os valores atuais (`phases = 3` e `N = 3`), ele tem 18 elementos. Cada elemento representa o estado de um submodulo: `+1`, `0` ou `-1`, conforme a convencao usada pelas equacoes do modulo.

A ordem e a mesma produzida por:

```python
states.shape == (phases, 2, N)
switch_states = states.reshape(-1)
```

As dimensoes representam, nesta ordem, fase, braco (`0` superior e `1` inferior) e submodulo. Portanto, os estados da fase 0 ocupam os primeiros `2 * N` elementos, seguidos pelos da fase 1 e da fase 2.

## Usar uma logica de chaveamento propria

O modulo nao exige uma estrategia de PWM especifica. Uma rotina externa pode calcular qualquer vetor de estados que respeite o formato acima. A cada passo, atualize o vetor antes de integrar:

```python
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import MMC_equations as mmc
from runge_kutta import RK4

state = mmc.x.copy()
time = 0.0
dt = 1e-6

for step in range(number_of_steps):
    states = switching_logic(step, state)
    mmc.switch_states = np.asarray(states).reshape(-1)
    time, state = RK4(mmc.dxdt, time, state, dt)
```

O exemplo e ilustrativo: `switching_logic` deve ser substituida pela estrategia do usuario e deve devolver exatamente `2 * mmc.phases * mmc.N` estados. Para manter a integracao correta, o valor atribuido a `mmc.switch_states` fica constante durante as quatro avaliacoes de derivada realizadas por RK4 em cada passo, assim como ocorre no bloco principal de `MMC_equations.py`.

`dxdt` recebe o vetor de estado como argumento, mas le os chaveamentos de `mmc.switch_states`; assim, nao se passa esse vetor diretamente como argumento de entrada do `RK4`. A funcao `mmc.y_out(None, state)` tambem usa os chaveamentos atuais, portanto chame-a depois de atualizar o estado e antes de trocar `switch_states` para o proximo passo, caso queira registrar as saidas associadas ao passo concluido.

O estado inicial pode ser copiado de `mmc.x` para evitar alterar o vetor inicial definido no modulo. Os parametros eletricos (`Vdc`, `C`, `Rarm`, `Larm`, `Rf` e `Lf`) e o valor de `vgrid` permanecem conforme implementados em `MMC_equations.py`; personalize-os no proprio modulo se o modelo da simulacao precisar de outros valores.
