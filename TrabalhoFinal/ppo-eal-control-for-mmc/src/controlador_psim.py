"""Simulação trifásica do MMC com o controle tradicional montado no PSIM.
 Os gráficos, um resumo em texto e os dados ficam em ``tests/resultados_simulacao_psim/``.
"""

import argparse
import math
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

PASTA_TESTES = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA_TESTES.parent / "src"))

import MMC_equations as mmc  # noqa: E402

# ============================================================================
# Planta: mesmos valores do main.py. Só o número de fases muda (1 -> 3).
# ============================================================================
NUM_PHASES = 3
NUM_SUBMODULES_PER_ARM = 10
DC_LINK_VOLTAGE = 8e3
CAPACITANCE = 1e-2
ARM_RESISTANCE = 0.01
ARM_INDUCTANCE = 5e-3
FILTER_RESISTANCE = 20.0
FILTER_INDUCTANCE = FILTER_RESISTANCE * 1e-3
FREQUENCIA_REDE = 60.0  # Hz, frequência do theta (dente de serra do PSIM)

# ============================================================================
# Simulação
# ============================================================================
PASSO = 1e-6  # s, passo fixo, igual ao Time Step do PSIM
TEMPO_TOTAL = 0.6  # s, igual ao Total Time do PSIM
GRAVAR_A_CADA = 5  # grava 1 ponto a cada 5 passos (5 µs) para os gráficos
JANELA_REGIME = 0.1  # s, trecho final usado nas métricas de regime
PASTA_RESULTADOS = PASTA_TESTES / "resultados_simulacao_psim"
SALVAR_DADOS = True  # salva os sinais gravados em um arquivo .npz

# ============================================================================
# Bases pu (iguais às do arquivo de parâmetros do PSIM)
# ============================================================================
I_BASE = 100.0  # A de pico; ganho dos sensores de corrente = 1/I_BASE
V_BASE = DC_LINK_VOLTAGE / 2  # V de pico de fase = 4000 V
VC_BASE = DC_LINK_VOLTAGE / NUM_SUBMODULES_PER_ARM  # V = 800 V

# ============================================================================
# Controle da corrente de saída (PIs, desacoplamento e limitadores do PSIM)
# ============================================================================
GANHO_PI_CORRENTE = 2.5  # Gain dos PIs de i_d e i_q
TEMPO_PI_CORRENTE = 1.025e-3  # Time constant dos PIs de i_d e i_q, s
GANHO_DESACOPLAMENTO = 0.1932  # blocos K de omega*L (pu)
LIMITE_VS = 1.0  # limitadores de v_d* e v_q* (pu)

# Degraus das referências (fontes de degrau do PSIM), em pu de I_BASE
ID_REF_INICIAL = 1.30
ID_REF_FINAL = 1.70
T_DEGRAU_ID = 0.04  # s
IQ_REF_INICIAL = 0.0
IQ_REF_FINAL = 0.30
T_DEGRAU_IQ = 0.07  # s

# ============================================================================
# Controle da corrente circulante (CCSC)
# ============================================================================
GANHO_THETA_CIRCULANTE = -2.0  # bloco K de theta para 2theta
GANHO_CIRCULANTE = 0.5  # bloco K de (i_u + i_l): i_circ = (i_u + i_l)/2
GANHO_ERRO_CIRCULANTE = -1.0  # blocos K antes dos PIs: erro = 0 - i_circ
GANHO_PI_CIRCULANTE = 0.05  # Gain dos PIs do CCSC
TEMPO_PI_CIRCULANTE = 5e-3  # Time constant dos PIs do CCSC, s
LIMITE_VC = 0.1  # limitadores do CCSC (pu)

# Amortecimento de sequência zero do guia do PSIM de 10 SMs. No esquema atual
# a entrada o do bloco dqo-abc do CCSC está no terra, então fica desligado.
USA_AMORTECIMENTO_SEQ_ZERO = False
GANHO_AMORTECIMENTO = -0.05  # pu
CORTE_AMORTECIMENTO = 10.0  # Hz, passa-altas de 1ª ordem

# ============================================================================
# Moduladores (C Blocks MOD_*): NLC + PWM no SM extra, com sorting
# ============================================================================
FREQUENCIA_AMOSTRAGEM = 3000.0  # FS do C Block: novo nível a cada 333,3 µs
USA_CCSC = True  # False ignora Vacirc, Vbcirc e Vccirc (teste)
USA_SORTING = True  # False usa ordem fixa dos SMs (teste)

NOMES_FASES = ("a", "b", "c")
CORES_FASES = ("#257de0", "#f47230", "#00b894")


def angulo_theta(t, frequencia=FREQUENCIA_REDE):
    """
    Calcula o ângulo theta, um dente de serra de 0 a 2*pi como no PSIM.

    Args:
        t: Tempo da simulação, em segundos.
        frequencia: Frequência do dente de serra, em Hz.

    Returns:
        Ângulo em radianos, entre 0 e 2*pi.
    """
    return 2.0 * math.pi * ((frequencia * t) % 1.0)


def abc_para_dqo(a, b, c, theta):
    """
    Transformada abc-dqo com a convenção do bloco do PSIM (eixo q com +sen).

    x_d = 2/3 [x_a cos(theta) + x_b cos(theta - 2pi/3) + x_c cos(theta + 2pi/3)]
    x_q = 2/3 [x_a sen(theta) + x_b sen(theta - 2pi/3) + x_c sen(theta + 2pi/3)]
    x_o = (x_a + x_b + x_c)/3

    Args:
        a: Grandeza da fase a.
        b: Grandeza da fase b.
        c: Grandeza da fase c.
        theta: Ângulo da transformada, em radianos.

    Returns:
        Tupla (d, q, o).
    """
    angulo_b = theta - 2.0 * math.pi / 3.0
    angulo_c = theta + 2.0 * math.pi / 3.0
    d = (2.0 / 3.0) * (
        a * math.cos(theta) + b * math.cos(angulo_b) + c * math.cos(angulo_c)
    )
    q = (2.0 / 3.0) * (
        a * math.sin(theta) + b * math.sin(angulo_b) + c * math.sin(angulo_c)
    )
    o = (a + b + c) / 3.0
    return d, q, o


def dqo_para_abc(d, q, o, theta):
    """
    Transformada inversa dqo-abc com a convenção do bloco do PSIM.

    x_a = x_d cos(theta) + x_q sen(theta) + x_o, e o mesmo para b e c com
    theta - 2pi/3 e theta + 2pi/3.

    Args:
        d: Componente de eixo direto.
        q: Componente de eixo em quadratura.
        o: Componente de sequência zero.
        theta: Ângulo da transformada, em radianos.

    Returns:
        Tupla (a, b, c).
    """
    angulo_b = theta - 2.0 * math.pi / 3.0
    angulo_c = theta + 2.0 * math.pi / 3.0
    a = d * math.cos(theta) + q * math.sin(theta) + o
    b = d * math.cos(angulo_b) + q * math.sin(angulo_b) + o
    c = d * math.cos(angulo_c) + q * math.sin(angulo_c) + o
    return a, b, c


def limitar(valor, limite):
    """
    Limita um valor ao intervalo [-limite, +limite], como o Limiter do PSIM.

    Args:
        valor: Valor de entrada.
        limite: Limite superior (o inferior é -limite).

    Returns:
        Valor limitado.
    """
    return max(-limite, min(limite, valor))


class ControladorPI:
    """
    Controlador PI do PSIM: G(s) = k (1 + sT)/(sT) = k + k/(sT).

    A parte integral é integrada pelo método de Euler com o passo da
    simulação. Assim como o bloco PI do PSIM, não tem anti-windup: o
    limitador fica depois, no esquema.
    """

    def __init__(self, ganho, constante_tempo, passo):
        """
        Cria o PI com integrador zerado.

        Args:
            ganho: Ganho k (Gain do bloco PI do PSIM).
            constante_tempo: Constante de tempo T, em segundos.
            passo: Passo de integração, em segundos.
        """
        self.ganho = ganho
        self.ganho_integral = ganho / constante_tempo
        self.passo = passo
        self.integral = 0.0

    def atualizar(self, erro):
        """
        Avança o PI um passo e devolve a saída.

        Args:
            erro: Entrada do PI (referência menos medição).

        Returns:
            Saída do PI.
        """
        self.integral += self.ganho_integral * erro * self.passo
        return self.ganho * erro + self.integral


class PassaAltasPrimeiraOrdem:
    """
    Filtro passa-altas de 1ª ordem, s/(s + wc), discretizado por Tustin.
    """

    def __init__(self, frequencia_corte, passo):
        """
        Calcula os coeficientes e zera os estados.

        Args:
            frequencia_corte: Frequência de corte, em Hz.
            passo: Período de amostragem, em segundos.
        """
        wc = 2.0 * math.pi * frequencia_corte
        alfa = 2.0 / passo
        self.b0 = alfa / (alfa + wc)
        self.a1 = (wc - alfa) / (alfa + wc)
        self.entrada_anterior = 0.0
        self.saida_anterior = 0.0

    def atualizar(self, entrada):
        """
        Filtra uma nova amostra.

        Args:
            entrada: Amostra de entrada.

        Returns:
            Amostra de saída.
        """
        saida = (
            self.b0 * (entrada - self.entrada_anterior) - self.a1 * self.saida_anterior
        )
        self.entrada_anterior = entrada
        self.saida_anterior = saida
        return saida


def referencias_corrente(t):
    """
    Gera as referências de i_d e i_q, como as fontes de degrau do PSIM.

    Args:
        t: Tempo da simulação, em segundos.

    Returns:
        Tupla (i_d*, i_q*) em pu de I_BASE.
    """
    id_ref = ID_REF_INICIAL if t < T_DEGRAU_ID else ID_REF_FINAL
    iq_ref = IQ_REF_INICIAL if t < T_DEGRAU_IQ else IQ_REF_FINAL
    return id_ref, iq_ref


class EstadoControle:
    """
    Estados internos dos controles (integradores dos PIs e filtro), que no
    PSIM ficam dentro dos blocos.
    """

    def __init__(self, passo):
        """
        Cria os PIs e o filtro do amortecimento com estados zerados.

        Args:
            passo: Passo da simulação, em segundos.
        """
        self.pi_id = ControladorPI(GANHO_PI_CORRENTE, TEMPO_PI_CORRENTE, passo)
        self.pi_iq = ControladorPI(GANHO_PI_CORRENTE, TEMPO_PI_CORRENTE, passo)
        self.pi_icd = ControladorPI(GANHO_PI_CIRCULANTE, TEMPO_PI_CIRCULANTE, passo)
        self.pi_icq = ControladorPI(GANHO_PI_CIRCULANTE, TEMPO_PI_CIRCULANTE, passo)
        self.passa_altas = PassaAltasPrimeiraOrdem(CORTE_AMORTECIMENTO, passo)


def controle_corrente_saida(estado, i_superior, i_inferior, theta, id_ref, iq_ref):
    """
    Controle da corrente de saída em dq, como na parte de cima do esquema do
    PSIM.

    Ia = ia_u - ia_l (o mesmo para b e c), transformada abc-dqo com theta,
    PIs com desacoplamento (v_d* = PI_d + X i_q e v_q* = PI_q - X i_d, com os
    sinais dos somadores do PSIM), limitadores e transformada dqo-abc com a
    entrada o no terra.

    Args:
        estado: EstadoControle com os PIs de i_d e i_q.
        i_superior: Correntes dos braços superiores das 3 fases, em pu.
        i_inferior: Correntes dos braços inferiores das 3 fases, em pu.
        theta: Ângulo theta, em radianos.
        id_ref: Referência de i_d, em pu.
        iq_ref: Referência de i_q, em pu.

    Returns:
        Tupla ((Va, Vb, Vc), (i_d, i_q, v_d*, v_q*)), tudo em pu.
    """
    ia = i_superior[0] - i_inferior[0]
    ib = i_superior[1] - i_inferior[1]
    ic = i_superior[2] - i_inferior[2]
    i_d, i_q, _ = abc_para_dqo(ia, ib, ic, theta)

    v_d = estado.pi_id.atualizar(id_ref - i_d) + GANHO_DESACOPLAMENTO * i_q
    v_q = estado.pi_iq.atualizar(iq_ref - i_q) - GANHO_DESACOPLAMENTO * i_d
    v_d = limitar(v_d, LIMITE_VS)
    v_q = limitar(v_q, LIMITE_VS)

    tensoes = dqo_para_abc(v_d, v_q, 0.0, theta)
    return tensoes, (i_d, i_q, v_d, v_q)


def controle_corrente_circulante(estado, i_superior, i_inferior, theta):
    """
    Controle da corrente circulante (CCSC), como na parte de baixo do esquema
    do PSIM.

    Iacirc = 0,5 (ia_u + ia_l) (o mesmo para b e c), transformada abc-dqo com
    2theta = -2 theta, ganho -1 (referência zero), PIs, limitadores e
    transformada dqo-abc com 2theta. A 2ª harmônica da corrente circulante
    é de sequência negativa, então vira constante nesse referencial e os PIs
    a levam a zero. A parte CC (sequência zero) não passa por esses PIs.

    Args:
        estado: EstadoControle com os PIs do CCSC e o passa-altas.
        i_superior: Correntes dos braços superiores das 3 fases, em pu.
        i_inferior: Correntes dos braços inferiores das 3 fases, em pu.
        theta: Ângulo theta, em radianos.

    Returns:
        Tupla ((Vacirc, Vbcirc, Vccirc), (i_circ_d, i_circ_q, i_circ_o)), em pu.
    """
    theta_2 = GANHO_THETA_CIRCULANTE * theta
    i_circ_a = GANHO_CIRCULANTE * (i_superior[0] + i_inferior[0])
    i_circ_b = GANHO_CIRCULANTE * (i_superior[1] + i_inferior[1])
    i_circ_c = GANHO_CIRCULANTE * (i_superior[2] + i_inferior[2])
    i_cd, i_cq, i_co = abc_para_dqo(i_circ_a, i_circ_b, i_circ_c, theta_2)

    v_cd = limitar(estado.pi_icd.atualizar(GANHO_ERRO_CIRCULANTE * i_cd), LIMITE_VC)
    v_cq = limitar(estado.pi_icq.atualizar(GANHO_ERRO_CIRCULANTE * i_cq), LIMITE_VC)
    v_co = 0.0
    if USA_AMORTECIMENTO_SEQ_ZERO:
        v_co = GANHO_AMORTECIMENTO * estado.passa_altas.atualizar(i_co)

    tensoes = dqo_para_abc(v_cd, v_cq, v_co, theta_2)
    return tensoes, (i_cd, i_cq, i_co)


class EstadoModulador:
    """
    Variáveis static de um C Block MOD_*: período de amostragem atual,
    número de SMs inseridos, razão cíclica do SM extra e fila do sorting.
    Cada braço tem o seu, como cada C Block no PSIM.
    """

    def __init__(self, num_submodulos=NUM_SUBMODULES_PER_ARM):
        """
        Inicia o estado como no começo da simulação do PSIM.

        Args:
            num_submodulos: Número de SMs do braço.
        """
        self.num_submodulos = num_submodulos
        self.k_amostra = -1
        self.t_inicio = 0.0
        self.n_base = 0
        self.duty = 0.0
        self.ordem = np.arange(num_submodulos)


def _nlc_pwm_sorting(
    estado,
    vcap_pu,
    i_braco,
    vs,
    vcirc,
    t,
    braco_superior,
    dc_link_voltage=DC_LINK_VOLTAGE,
    voltage_base=V_BASE,
    capacitor_voltage_base=VC_BASE,
    switching_frequency=FREQUENCIA_AMOSTRAGEM,
):
    """
    Núcleo comum dos dois moduladores: o mesmo código dos C Blocks.

    1) A cada 1/FREQUENCIA_AMOSTRAGEM (333,3 µs): referência do braço em pu de
       V_BASE (1 - vs - vcirc no superior, 1 + vs - vcirc no inferior),
       número de SMs nref = vref * V_BASE/VC_BASE, parte inteira n_base e
       fração duty, e ordenação dos SMs: corrente >= 0 carrega, então os de
       menor tensão vêm primeiro; corrente < 0 descarrega, então os de maior
       tensão vêm primeiro.
    2) A cada passo: os n_base primeiros da fila ficam inseridos; o próximo
       da fila (SM extra) fica inserido durante duty do período, no início
       do período no braço superior e no fim no inferior.

    Args:
        estado: EstadoModulador do braço.
        vcap_pu: Tensões dos capacitores do braço, em pu de VC_BASE.
        i_braco: Corrente do braço (só o sinal é usado).
        vs: Saída do controle de corrente da fase (Va, Vb ou Vc), em pu.
        vcirc: Saída do CCSC da fase (Vacirc, Vbcirc ou Vccirc), em pu.
        t: Tempo da simulação, em segundos.
        braco_superior: True para o braço superior, False para o inferior.
        dc_link_voltage: Tensão do elo CC, em volts.
        voltage_base: Base das tensões de saída, em volts.
        capacitor_voltage_base: Base das tensões dos capacitores, em volts.
        switching_frequency: Frequência de atualização do PWM, em hertz.

    Returns:
        Vetor de inteiros com o estado S de cada SM (0 ou 1).
    """
    n_sm = estado.num_submodulos
    k_atual = int(math.floor(t * switching_frequency + 1e-6))
    if k_atual != estado.k_amostra:
        estado.k_amostra = k_atual
        estado.t_inicio = k_atual / switching_frequency
        vc_usado = vcirc if USA_CCSC else 0.0
        meia_tensao_cc = dc_link_voltage / (2.0 * voltage_base)
        if braco_superior:
            vref = meia_tensao_cc - vs - vc_usado
        else:
            vref = meia_tensao_cc + vs - vc_usado
        nref = min(
            max(vref * (voltage_base / capacitor_voltage_base), 0.0),
            float(n_sm),
        )
        estado.n_base = int(math.floor(nref))
        estado.duty = nref - estado.n_base
        if estado.n_base >= n_sm:
            estado.n_base = n_sm
            estado.duty = 0.0
        if USA_SORTING:
            if i_braco >= 0.0:
                estado.ordem = np.argsort(vcap_pu, kind="stable")
            else:
                estado.ordem = np.argsort(-vcap_pu, kind="stable")
        else:
            estado.ordem = np.arange(n_sm)

    estados = np.zeros(n_sm, dtype=int)
    estados[estado.ordem[: estado.n_base]] = 1
    if estado.n_base < n_sm:
        tau = t - estado.t_inicio
        periodo = 1.0 / switching_frequency
        if braco_superior:
            extra = tau < estado.duty * periodo
        else:
            extra = tau >= (1.0 - estado.duty) * periodo
        if extra:
            estados[estado.ordem[estado.n_base]] = 1
    return estados


def nlc_pwm_sorting_braco_superior(estado, vcap_pu, i_braco, vs, vcirc, t):
    """
    Modulador dos SMs do braço superior (MOD_A_U, MOD_B_U, MOD_C_U).

    Equivale ao C Block com ``mod_braco_SUPERIOR_pu.c``: referência
    vref = 1 - vs - vcirc (Eq. 2.15 da dissertação) e SM extra no início
    do período.

    Args:
        estado: EstadoModulador do braço.
        vcap_pu: Tensões dos 10 capacitores do braço, em pu de VC_BASE.
        i_braco: Corrente do braço superior (de +Vdc/2 para o nó CA).
        vs: Saída do controle de corrente da fase, em pu.
        vcirc: Saída do CCSC da fase, em pu.
        t: Tempo da simulação, em segundos.

    Returns:
        Vetor com o estado S de cada SM (0 ou 1).
    """
    return _nlc_pwm_sorting(estado, vcap_pu, i_braco, vs, vcirc, t, True)


def nlc_pwm_sorting_braco_inferior(estado, vcap_pu, i_braco, vs, vcirc, t):
    """
    Modulador dos SMs do braço inferior (MOD_A_L, MOD_B_L, MOD_C_L).

    Equivale ao C Block com ``mod_braco_INFERIOR_pu.c``: referência
    vref = 1 + vs - vcirc (Eq. 2.16 da dissertação) e SM extra no fim do
    período.

    Args:
        estado: EstadoModulador do braço.
        vcap_pu: Tensões dos 10 capacitores do braço, em pu de VC_BASE.
        i_braco: Corrente do braço inferior (do nó CA para -Vdc/2).
        vs: Saída do controle de corrente da fase, em pu.
        vcirc: Saída do CCSC da fase, em pu.
        t: Tempo da simulação, em segundos.

    Returns:
        Vetor com o estado S de cada SM (0 ou 1).
    """
    return _nlc_pwm_sorting(estado, vcap_pu, i_braco, vs, vcirc, t, False)


class ControladorPSIM:
    """Adapt the PSIM PI, CCSC, and NLC controller to ``MMCEnv`` actions."""

    def __init__(self, env):
        """Initialize controller states using the environment's electrical bases.

        Args:
            env: Three-phase ``MMCEnv`` configured with a 1 us control step.

        Raises:
            ValueError: The environment does not match the PSIM phase count or
                control-step duration.
        """
        if env.num_phases != 3:
            raise ValueError("O controlador do PSIM requer exatamente três fases")
        if not math.isclose(env.control_interval, PASSO, rel_tol=0.0, abs_tol=1e-15):
            raise ValueError("O controlador do PSIM requer passo de controle de 1 us")

        self.num_phases = env.num_phases
        self.num_submodules = env.num_submodules_per_arm
        self.current_base = env.current_base
        self.dc_link_voltage = env.dc_link_voltage
        self.voltage_base = self.dc_link_voltage / 2.0
        self.capacitor_voltage_base = env.voltage_base
        self.control_state = EstadoControle(env.control_interval)
        self.modulators = [
            (EstadoModulador(self.num_submodules), EstadoModulador(self.num_submodules))
            for _ in range(self.num_phases)
        ]

    def act(self, measurements, current_reference, time):
        """Compute PSIM switching commands in the ``MMCEnv`` action format.

        The phase references are transformed to dq at the current PSIM angle;
        PI states advance at the environment's 1 us cadence, while the NLC
        extra-submodule PWM retains its 3 kHz update period.

        Args:
            measurements: Raw signals returned by ``MMCEnv.get_measurements``.
            current_reference: Instantaneous phase-current references in A.
            time: Current simulation time in seconds.

        Returns:
            Integer action array with values in ``{0, 1, 2}``.
        """
        reference_pu = np.asarray(current_reference, dtype=float) / self.current_base
        if reference_pu.shape != (self.num_phases,):
            raise ValueError("current_reference must contain one value per phase")

        theta = angulo_theta(time)
        id_reference, iq_reference, _ = abc_para_dqo(
            *reference_pu, theta
        )
        upper_currents = (
            np.asarray(measurements["upper_arm_currents"], dtype=float)
            / self.current_base
        )
        lower_currents = (
            np.asarray(measurements["lower_arm_currents"], dtype=float)
            / self.current_base
        )
        voltage_control, _ = controle_corrente_saida(
            self.control_state,
            upper_currents,
            lower_currents,
            theta,
            id_reference,
            iq_reference,
        )
        circulating_control, _ = controle_corrente_circulante(
            self.control_state, upper_currents, lower_currents, theta
        )

        capacitor_voltages = np.asarray(
            measurements["capacitor_voltages"], dtype=float
        )
        switching_states = np.zeros(
            2 * self.num_submodules * self.num_phases, dtype=np.int64
        )
        for phase in range(self.num_phases):
            arm_start = 2 * self.num_submodules * phase
            upper_slice = slice(arm_start, arm_start + self.num_submodules)
            lower_slice = slice(
                arm_start + self.num_submodules,
                arm_start + 2 * self.num_submodules,
            )
            modulators = self.modulators[phase]
            switching_states[upper_slice] = _nlc_pwm_sorting(
                modulators[0],
                capacitor_voltages[upper_slice] / self.capacitor_voltage_base,
                upper_currents[phase],
                voltage_control[phase],
                circulating_control[phase],
                time,
                True,
                dc_link_voltage=self.dc_link_voltage,
                voltage_base=self.voltage_base,
                capacitor_voltage_base=self.capacitor_voltage_base,
            )
            switching_states[lower_slice] = _nlc_pwm_sorting(
                modulators[1],
                capacitor_voltages[lower_slice] / self.capacitor_voltage_base,
                lower_currents[phase],
                voltage_control[phase],
                circulating_control[phase],
                time,
                False,
                dc_link_voltage=self.dc_link_voltage,
                voltage_base=self.voltage_base,
                capacitor_voltage_base=self.capacitor_voltage_base,
            )
        return switching_states + 1


class Gravador:
    """
    Guarda os sinais da simulação a cada GRAVAR_A_CADA passos, como as
    pontas de prova do PSIM.
    """

    CANAIS_POR_FASE = (
        "tensao_carga",  # tensão na carga (nó CA em relação ao ponto médio), V
        "tensao_conversor",  # (v_l - v_u)/2, tensão multinível do conversor, V
        "corrente_carga",  # A
        "corrente_circulante",  # A
        "corrente_superior",  # A
        "corrente_inferior",  # A
        "tensao_superior",  # V
        "tensao_inferior",  # V
        "vs_ref",  # saída do controle de corrente (Va, Vb, Vc), pu
        "vcirc_ref",  # saída do CCSC (Vacirc, Vbcirc, Vccirc), pu
    )
    CANAIS_ESCALARES = (
        "theta",
        "id",
        "iq",
        "id_ref",
        "iq_ref",
        "vd",
        "vq",
        "icirc_d",
        "icirc_q",
        "icirc_o",
    )

    def __init__(self, num_pontos, num_fases, num_capacitores):
        """
        Reserva a memória de todos os canais.

        Args:
            num_pontos: Número de pontos que serão gravados.
            num_fases: Número de fases.
            num_capacitores: Número total de capacitores.
        """
        self.indice = 0
        self.tempo = np.zeros(num_pontos)
        self.dados = {
            nome: np.zeros((num_pontos, num_fases), dtype=np.float32)
            for nome in self.CANAIS_POR_FASE
        }
        for nome in self.CANAIS_ESCALARES:
            self.dados[nome] = np.zeros(num_pontos, dtype=np.float32)
        self.dados["tensoes_capacitores"] = np.zeros(
            (num_pontos, num_capacitores), dtype=np.float32
        )

    def gravar(self, t, saidas, capacitores, vs, vcirc, escalares):
        """
        Grava um ponto.

        Args:
            t: Tempo, em segundos.
            saidas: Saídas da planta, forma (fases, 8), de ``MMC_equations``.
            capacitores: Tensões de todos os capacitores, em V.
            vs: Saídas do controle de corrente das 3 fases, em pu.
            vcirc: Saídas do CCSC das 3 fases, em pu.
            escalares: Dicionário com os canais de CANAIS_ESCALARES.
        """
        k = self.indice
        self.tempo[k] = t
        self.dados["tensao_carga"][k] = saidas[:, 0]
        self.dados["tensao_conversor"][k] = 0.5 * (saidas[:, 6] - saidas[:, 5])
        self.dados["corrente_carga"][k] = saidas[:, 2]
        self.dados["corrente_circulante"][k] = saidas[:, 1]
        self.dados["corrente_superior"][k] = saidas[:, 3]
        self.dados["corrente_inferior"][k] = saidas[:, 4]
        self.dados["tensao_superior"][k] = saidas[:, 5]
        self.dados["tensao_inferior"][k] = saidas[:, 6]
        self.dados["vs_ref"][k] = vs
        self.dados["vcirc_ref"][k] = vcirc
        self.dados["tensoes_capacitores"][k] = capacitores
        for nome, valor in escalares.items():
            self.dados[nome][k] = valor
        self.indice += 1

    def resultado(self):
        """
        Devolve os sinais gravados, cortados no número de pontos usados.

        Returns:
            Dicionário com "tempo" e todos os canais.
        """
        n = self.indice
        resultado = {"tempo": self.tempo[:n]}
        for nome, valores in self.dados.items():
            resultado[nome] = valores[:n]
        return resultado


def simular(tempo_total=TEMPO_TOTAL, passo=PASSO, gravar_a_cada=GRAVAR_A_CADA):
    """
    Função principal: roda planta e controle juntos com passo fixo.

    Em cada passo k (t = k * passo):
    1. lê as medições no instante t (correntes dos braços e tensões dos
       capacitores, convertidas para pu como pelos sensores do PSIM);
    2. calcula theta, as referências, o controle de corrente e o CCSC;
    3. roda os 6 moduladores e monta o vetor de estados dos 60 SMs;
    4. avança a planta de ``MMC_equations`` um passo RK4 com esses estados.

    Args:
        tempo_total: Duração da simulação, em segundos.
        passo: Passo fixo, em segundos.
        gravar_a_cada: Grava um ponto a cada este número de passos.

    Returns:
        Dicionário com os sinais gravados e algumas informações da execução.
    """
    n_fases = NUM_PHASES
    n_sm = NUM_SUBMODULES_PER_ARM
    mmc.reset_simulation(
        time_step=passo,
        control_substeps=1,
        num_phases=n_fases,
        dc_link_voltage=DC_LINK_VOLTAGE,
        capacitance=CAPACITANCE,
        arm_resistance=ARM_RESISTANCE,
        arm_inductance=ARM_INDUCTANCE,
        filter_resistance=FILTER_RESISTANCE,
        filter_inductance=FILTER_INDUCTANCE,
        submodules_per_arm=n_sm,
    )

    estado_controle = EstadoControle(passo)
    moduladores = [
        (EstadoModulador(n_sm), EstadoModulador(n_sm)) for _ in range(n_fases)
    ]
    comandos = np.zeros(2 * n_sm * n_fases, dtype=int)
    comandos_anteriores = comandos.copy()
    mudancas_de_estado = 0

    total_passos = int(round(tempo_total / passo))
    gravador = Gravador(total_passos // gravar_a_cada + 1, n_fases, 2 * n_sm * n_fases)
    saidas = mmc.y_out(None, mmc.x).reshape(n_fases, 8)
    intervalo_progresso = max(1, total_passos // 100)
    inicio = time.perf_counter()

    for k in range(total_passos):
        t = k * passo
        capacitores = mmc.x[: 2 * n_sm * n_fases]
        vcap_pu = capacitores / VC_BASE
        i_superior = saidas[:, 3] / I_BASE
        i_inferior = saidas[:, 4] / I_BASE

        theta = angulo_theta(t)
        id_ref, iq_ref = referencias_corrente(t)
        vs, sinais_corrente = controle_corrente_saida(
            estado_controle, i_superior, i_inferior, theta, id_ref, iq_ref
        )
        vcirc, sinais_circulante = controle_corrente_circulante(
            estado_controle, i_superior, i_inferior, theta
        )

        for fase in range(n_fases):
            inicio_sup = 2 * n_sm * fase
            inicio_inf = inicio_sup + n_sm
            comandos[inicio_sup:inicio_inf] = nlc_pwm_sorting_braco_superior(
                moduladores[fase][0],
                vcap_pu[inicio_sup:inicio_inf],
                i_superior[fase],
                vs[fase],
                vcirc[fase],
                t,
            )
            comandos[inicio_inf : inicio_inf + n_sm] = nlc_pwm_sorting_braco_inferior(
                moduladores[fase][1],
                vcap_pu[inicio_inf : inicio_inf + n_sm],
                i_inferior[fase],
                vs[fase],
                vcirc[fase],
                t,
            )

        if k % gravar_a_cada == 0:
            gravador.gravar(
                t,
                saidas,
                capacitores,
                vs,
                vcirc,
                {
                    "theta": theta,
                    "id": sinais_corrente[0],
                    "iq": sinais_corrente[1],
                    "id_ref": id_ref,
                    "iq_ref": iq_ref,
                    "vd": sinais_corrente[2],
                    "vq": sinais_corrente[3],
                    "icirc_d": sinais_circulante[0],
                    "icirc_q": sinais_circulante[1],
                    "icirc_o": sinais_circulante[2],
                },
            )

        mudancas_de_estado += int(np.count_nonzero(comandos != comandos_anteriores))
        comandos_anteriores[:] = comandos
        _, _, saidas = mmc.step_simulation(comandos)

        if (k + 1) % intervalo_progresso == 0 or k + 1 == total_passos:
            progresso = (k + 1) / total_passos
            decorrido = time.perf_counter() - inicio
            restante = decorrido / progresso - decorrido
            barra = "=" * int(40 * progresso)
            print(
                f"\rSimulação: [{barra:<40}] {progresso:4.0%}"
                f"  decorrido {decorrido:5.0f} s, faltam ~{restante:5.0f} s",
                end="",
                flush=True,
            )
    print()

    dados = gravador.resultado()
    dados["tempo_execucao"] = time.perf_counter() - inicio
    dados["tempo_total"] = total_passos * passo
    dados["mudancas_por_sm_por_segundo"] = mudancas_de_estado / (
        comandos.size * total_passos * passo
    )
    return dados


def _amplitude_harmonica(sinal, tempo, frequencia):
    """
    Amplitude de pico de uma componente de frequência, por projeção de Fourier
    sobre um número inteiro de ciclos.

    Args:
        sinal: Amostras do sinal.
        tempo: Instantes das amostras, em segundos.
        frequencia: Frequência da componente, em Hz.

    Returns:
        Amplitude de pico da componente.
    """
    w = 2.0 * math.pi * frequencia
    return 2.0 * abs(np.mean(sinal * np.exp(-1j * w * tempo)))


def _thd(sinal, tempo, frequencia, harmonicas=50):
    """
    Distorção harmônica total até a harmônica escolhida.

    Args:
        sinal: Amostras do sinal (número inteiro de ciclos).
        tempo: Instantes das amostras, em segundos.
        frequencia: Frequência fundamental, em Hz.
        harmonicas: Última harmônica incluída.

    Returns:
        THD em porcentagem.
    """
    fundamental = _amplitude_harmonica(sinal, tempo, frequencia)
    soma = sum(
        _amplitude_harmonica(sinal, tempo, h * frequencia) ** 2
        for h in range(2, harmonicas + 1)
    )
    return 100.0 * math.sqrt(soma) / fundamental


def resumir_resultados(dados):
    """
    Calcula as métricas de regime (trecho final de JANELA_REGIME segundos,
    com número inteiro de ciclos de 60 Hz).

    Args:
        dados: Dicionário devolvido por ``simular``.

    Returns:
        Texto com o resumo, pronto para imprimir ou salvar.
    """
    tempo = dados["tempo"]
    ciclos = max(1, int(round(JANELA_REGIME * FREQUENCIA_REDE)))
    janela = tempo >= tempo[-1] - ciclos / FREQUENCIA_REDE + 1e-9
    t_j = tempo[janela]
    f0 = FREQUENCIA_REDE
    linhas = [
        "Simulação trifásica do MMC com o controle tradicional do PSIM",
        f"Tempo simulado: {dados['tempo_total']:.3f} s, passo de {PASSO * 1e6:.0f} µs, "
        f"execução em {dados['tempo_execucao']:.0f} s",
        f"Regime: últimos {ciclos} ciclos ({t_j[0]:.3f} a {t_j[-1]:.3f} s)",
        "",
        "Corrente de saída (pu de 100 A)",
    ]
    for nome in ("id", "iq"):
        medido = dados[nome][janela]
        referencia = dados[nome + "_ref"][janela]
        erro_rms = np.sqrt(np.mean((medido - referencia) ** 2))
        linhas.append(
            f"  {nome}: média {np.mean(medido):.4f} (ref. {np.mean(referencia):.4f}), "
            f"erro RMS {erro_rms:.4f}, pico a pico {np.ptp(medido):.4f}"
        )
    linhas.append("")
    linhas.append("Por fase (regime)")
    for f, nome in enumerate(NOMES_FASES):
        i_carga = dados["corrente_carga"][janela, f]
        v_conv = dados["tensao_conversor"][janela, f]
        v_carga = dados["tensao_carga"][janela, f]
        i_circ = dados["corrente_circulante"][janela, f]
        pico_i = _amplitude_harmonica(i_carga, t_j, f0)
        pico_v_conv = _amplitude_harmonica(v_conv, t_j, f0)
        pico_v_carga = _amplitude_harmonica(v_carga, t_j, f0)
        segunda = _amplitude_harmonica(i_circ, t_j, 2 * f0)
        pico_sup = np.max(np.abs(dados["corrente_superior"][janela, f]))
        pico_inf = np.max(np.abs(dados["corrente_inferior"][janela, f]))
        linhas.append(
            f"  Fase {nome}: corrente {pico_i:.1f} A de pico "
            f"(THD {_thd(i_carga, t_j, f0):.2f}%), tensão do conversor "
            f"{pico_v_conv:.0f} V de pico (THD {_thd(v_conv, t_j, f0):.2f}%), "
            f"tensão na carga {pico_v_carga:.0f} V de pico"
        )
        linhas.append(
            f"    corrente circulante: CC {np.mean(i_circ):.2f} A, "
            f"2ª harmônica {segunda:.2f} A, mín {np.min(i_circ):.1f} A, "
            f"máx {np.max(i_circ):.1f} A; pico dos braços {pico_sup:.1f} / "
            f"{pico_inf:.1f} A"
        )
    linhas.append("")
    linhas.append("Tensões dos capacitores (V)")
    capacitores = dados["tensoes_capacitores"]
    n_sm = NUM_SUBMODULES_PER_ARM
    for f, nome in enumerate(NOMES_FASES):
        for b, braco in enumerate(("superior", "inferior")):
            inicio = 2 * n_sm * f + n_sm * b
            v = capacitores[janela, inicio : inicio + n_sm]
            dispersao = np.max(np.ptp(v, axis=1))
            linhas.append(
                f"  Fase {nome}, braço {braco}: {np.min(v):.1f} a {np.max(v):.1f} "
                f"(média {np.mean(v):.1f}; maior diferença entre SMs {dispersao:.1f})"
            )
    linhas.append(
        f"  Toda a simulação: {np.min(capacitores):.1f} a {np.max(capacitores):.1f}"
    )
    linhas.append("")
    mudancas = dados["mudancas_por_sm_por_segundo"]
    linhas.append(f"Mudanças de estado por SM: {mudancas:.0f} por segundo")
    return "\n".join(linhas)


def _estilizar_eixo(eixo, ylabel):
    """
    Aplica o estilo comum aos eixos: grade discreta e rótulo do eixo y.

    Args:
        eixo: Eixo do matplotlib.
        ylabel: Texto do eixo y.
    """
    eixo.set_ylabel(ylabel)
    eixo.grid(True, color="#e6e6e6", linewidth=0.6)
    eixo.spines["top"].set_visible(False)
    eixo.spines["right"].set_visible(False)


def _plotar_fases(eixo, tempo, valores, ylabel, mascara=None):
    """
    Plota uma grandeza das 3 fases em um eixo, com cores fixas por fase.

    Args:
        eixo: Eixo do matplotlib.
        tempo: Instantes, em segundos.
        valores: Matriz (pontos, fases).
        ylabel: Texto do eixo y.
        mascara: Seleção opcional de pontos.
    """
    if mascara is None:
        mascara = slice(None)
    for f, nome in enumerate(NOMES_FASES):
        eixo.plot(
            tempo[mascara] * 1e3,
            valores[mascara, f],
            color=CORES_FASES[f],
            linewidth=0.9,
            label=f"Fase {nome}",
        )
    _estilizar_eixo(eixo, ylabel)
    eixo.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=8,
        ncol=3,
        frameon=False,
        borderaxespad=0.2,
    )


def plotar_resultados(dados, pasta):
    """
    Monta e salva os gráficos da simulação (um arquivo PNG por figura).

    Args:
        dados: Dicionário devolvido por ``simular``.
        pasta: Pasta onde os PNG são salvos.

    Returns:
        Lista com os caminhos dos arquivos salvos.
    """
    pasta.mkdir(parents=True, exist_ok=True)
    tempo = dados["tempo"]
    t_ms = tempo * 1e3
    fim = tempo[-1]
    zoom = tempo >= fim - 2.0 / FREQUENCIA_REDE  # últimos 2 ciclos
    arquivos = []

    def salvar(figura, nome):
        figura.tight_layout()
        caminho = pasta / nome
        figura.savefig(caminho, dpi=130)
        arquivos.append(caminho)

    # 1. Tensões por fase
    fig, eixos = plt.subplots(3, 1, figsize=(11, 8.5))
    _plotar_fases(eixos[0], tempo, dados["tensao_conversor"], "(v_l − v_u)/2 (V)", zoom)
    eixos[0].set_title(
        "Tensão multinível do conversor por fase (últimos 2 ciclos)", loc="left"
    )
    _plotar_fases(eixos[1], tempo, dados["tensao_carga"], "Tensão na carga (V)", zoom)
    eixos[1].set_title("Tensão na carga por fase (últimos 2 ciclos)", loc="left")
    _plotar_fases(eixos[2], tempo, dados["tensao_carga"], "Tensão na carga (V)")
    eixos[2].set_title("Tensão na carga por fase, simulação inteira", loc="left")
    eixos[2].set_xlabel("Tempo (ms)")
    eixos[1].set_xlabel("Tempo (ms)")
    salvar(fig, "01_tensoes_por_fase.png")

    # 2. Correntes de saída e componentes dq
    fig, eixos = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    _plotar_fases(eixos[0], tempo, dados["corrente_carga"], "Corrente na carga (A)")
    eixos[0].set_title("Correntes de saída Ia, Ib, Ic", loc="left")
    for eixo, nome, cor in (
        (eixos[1], "id", CORES_FASES[0]),
        (eixos[2], "iq", CORES_FASES[1]),
    ):
        eixo.plot(t_ms, dados[nome], color=cor, linewidth=0.9, label=f"{nome} medido")
        eixo.plot(
            t_ms,
            dados[nome + "_ref"],
            color="#191919",
            linewidth=1.0,
            linestyle="--",
            label=f"{nome}* (referência)",
        )
        _estilizar_eixo(eixo, f"{nome} (pu de 100 A)")
        eixo.legend(loc="lower right", fontsize=8, frameon=False)
    eixos[1].set_title("Corrente de eixo d", loc="left")
    eixos[2].set_title("Corrente de eixo q", loc="left")
    eixos[2].set_xlabel("Tempo (ms)")
    salvar(fig, "02_correntes_saida_dq.png")

    # 3. Corrente circulante
    fig, eixos = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    _plotar_fases(eixos[0], tempo, dados["corrente_circulante"], "i_circ (A)")
    eixos[0].set_title("Corrente circulante por fase, (i_u + i_l)/2", loc="left")
    for nome, cor, rotulo in (
        ("icirc_d", CORES_FASES[0], "d"),
        ("icirc_q", CORES_FASES[1], "q"),
    ):
        eixos[1].plot(
            t_ms, dados[nome], color=cor, linewidth=0.9, label=f"Componente {rotulo}"
        )
    _estilizar_eixo(eixos[1], "pu de 100 A")
    eixos[1].set_title(
        "Componentes d e q a −2θ (a 2ª harmônica que o CCSC leva a zero)", loc="left"
    )
    eixos[1].legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=8,
        ncol=2,
        frameon=False,
        borderaxespad=0.2,
    )
    eixos[2].plot(t_ms, dados["icirc_o"] * I_BASE, color=CORES_FASES[0], linewidth=0.9)
    _estilizar_eixo(eixos[2], "A")
    eixos[2].set_title(
        "Componente de sequência zero (parte CC que traz a potência do elo CC)",
        loc="left",
    )
    eixos[2].set_xlabel("Tempo (ms)")
    salvar(fig, "03_corrente_circulante.png")

    # 4. Tensões dos capacitores, um painel por braço
    n_sm = NUM_SUBMODULES_PER_ARM
    tons = plt.get_cmap("Blues")(np.linspace(0.45, 0.95, n_sm))
    fig, eixos = plt.subplots(3, 2, figsize=(12, 9), sharex=True, sharey=True)
    for f, nome in enumerate(NOMES_FASES):
        for b, braco in enumerate(("superior", "inferior")):
            eixo = eixos[f, b]
            inicio = 2 * n_sm * f + n_sm * b
            for j in range(n_sm):
                eixo.plot(
                    t_ms,
                    dados["tensoes_capacitores"][:, inicio + j],
                    color=tons[j],
                    linewidth=0.6,
                )
            eixo.axhline(VC_BASE, color="#666666", linewidth=0.8, linestyle="--")
            _estilizar_eixo(eixo, "v_C (V)")
            eixo.set_title(f"Fase {nome}, braço {braco} (10 SMs)", loc="left")
    eixos[2, 0].set_xlabel("Tempo (ms)")
    eixos[2, 1].set_xlabel("Tempo (ms)")
    salvar(fig, "04_tensoes_capacitores.png")

    # 5. Tensões e correntes dos braços
    fig, eixos = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    _plotar_fases(eixos[0], tempo, dados["tensao_superior"], "v_u (V)", zoom)
    eixos[0].set_title("Tensão dos braços superiores (últimos 2 ciclos)", loc="left")
    _plotar_fases(eixos[1], tempo, dados["tensao_inferior"], "v_l (V)", zoom)
    eixos[1].set_title("Tensão dos braços inferiores (últimos 2 ciclos)", loc="left")
    _plotar_fases(eixos[2], tempo, dados["corrente_superior"], "i_u (A)", zoom)
    eixos[2].set_title("Corrente dos braços superiores (últimos 2 ciclos)", loc="left")
    _plotar_fases(eixos[3], tempo, dados["corrente_inferior"], "i_l (A)", zoom)
    eixos[3].set_title("Corrente dos braços inferiores (últimos 2 ciclos)", loc="left")
    eixos[3].set_xlabel("Tempo (ms)")
    salvar(fig, "05_bracos.png")

    # 6. Sinais de controle
    fig, eixos = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    _plotar_fases(eixos[0], tempo, dados["vs_ref"], "pu de 4000 V")
    eixos[0].set_title("Saídas do controle de corrente Va, Vb, Vc", loc="left")
    _plotar_fases(eixos[1], tempo, dados["vcirc_ref"], "pu de 4000 V")
    eixos[1].set_title("Saídas do CCSC Vacirc, Vbcirc, Vccirc", loc="left")
    eixos[2].plot(t_ms, dados["vd"], color=CORES_FASES[0], linewidth=0.9, label="v_d*")
    eixos[2].plot(t_ms, dados["vq"], color=CORES_FASES[1], linewidth=0.9, label="v_q*")
    _estilizar_eixo(eixos[2], "pu de 4000 V")
    eixos[2].set_title(
        f"Saídas dos PIs de corrente depois dos limitadores (±{LIMITE_VS:g} pu)",
        loc="left",
    )
    eixos[2].legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=8,
        ncol=2,
        frameon=False,
        borderaxespad=0.2,
    )
    eixos[2].set_xlabel("Tempo (ms)")
    salvar(fig, "06_sinais_controle.png")

    return arquivos


def ler_argumentos():
    """
    Lê as opções da linha de comando.

    Returns:
        Objeto com os atributos ``tempo`` e ``sem_janelas``.
    """
    parser = argparse.ArgumentParser(
        description="Simulação trifásica do MMC com o controle tradicional do PSIM."
    )
    parser.add_argument(
        "--tempo",
        type=float,
        default=TEMPO_TOTAL,
        help=f"tempo total simulado em segundos (padrão {TEMPO_TOTAL})",
    )
    parser.add_argument(
        "--sem-janelas",
        action="store_true",
        help="só salva os gráficos, sem abrir as janelas",
    )
    return parser.parse_args()


def main():
    """
    Roda a simulação, imprime e salva o resumo, salva os dados e os gráficos.
    """
    argumentos = ler_argumentos()
    print(
        f"MMC trifásico: {NUM_SUBMODULES_PER_ARM} SMs por braço, Vdc = {DC_LINK_VOLTAGE:.0f} V, "
        f"C = {CAPACITANCE * 1e3:g} mF, L_arm = {ARM_INDUCTANCE * 1e3:g} mH, "
        f"carga {FILTER_RESISTANCE:g} Ω + {FILTER_INDUCTANCE * 1e3:g} mH por fase"
    )
    print(f"Simulando {argumentos.tempo:g} s com passo de {PASSO * 1e6:g} µs...")
    dados = simular(tempo_total=argumentos.tempo)

    resumo = resumir_resultados(dados)
    print()
    print(resumo)

    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    (PASTA_RESULTADOS / "resumo.txt").write_text(resumo + "\n", encoding="utf-8")
    if SALVAR_DADOS:
        sinais = {
            nome: valor
            for nome, valor in dados.items()
            if isinstance(valor, np.ndarray)
        }
        np.savez_compressed(PASTA_RESULTADOS / "sinais.npz", **sinais)
    arquivos = plotar_resultados(dados, PASTA_RESULTADOS)
    print()
    print(f"Resultados salvos em {PASTA_RESULTADOS}:")
    for caminho in arquivos:
        print(f"  {caminho.name}")

    if not argumentos.sem_janelas:
        plt.show()


if __name__ == "__main__":
    main()
