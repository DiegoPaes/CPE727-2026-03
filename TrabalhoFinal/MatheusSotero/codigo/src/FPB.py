import math


class FiltroPassaBanda120Hz:
    # Variáveis de classe (parâmetros padrão)
    B = 150.8  # Largura de banda em rad/s (Q = 5 para f0 = 120 Hz)
    Ts = 1e-6  # Período de amostragem em segundos (10 kHz)

    def __init__(self, f0: float = 120.0):
        # Frequência central em rad/s
        self.w0 = 2.0 * math.pi * f0

        # Cálculo dos coeficientes de Tustin usando as variáveis de classe
        w0_Ts_sq = (self.w0 * self.Ts) ** 2
        two_B_Ts = 2.0 * self.B * self.Ts
        alpha = 4.0 + two_B_Ts + w0_Ts_sq

        self.b0 = two_B_Ts / alpha
        self.b2 = -self.b0
        self.a1 = (2.0 * w0_Ts_sq - 8.0) / alpha
        self.a2 = (4.0 - two_B_Ts + w0_Ts_sq) / alpha

        # Inicialização dos estados passados (x[k-1], x[k-2], y[k-1], y[k-2])
        self.x_1 = 0.0
        self.x_2 = 0.0
        self.y_1 = 0.0
        self.y_2 = 0.0

    def atualizar(self, x_k: float) -> float:
        """Recebe a amostra atual x[k], calcula y[k] e avança os estados de k para k+1."""
        # Equação a diferenças: y[k] = b0*x[k] + b2*x[k-2] - a1*y[k-1] - a2*y[k-2]
        y_k = (
            (self.b0 * x_k)
            + (self.b2 * self.x_2)
            - (self.a1 * self.y_1)
            - (self.a2 * self.y_2)
        )

        # Avanço no tempo discreto (k -> k+1)
        self.x_2 = self.x_1
        self.x_1 = x_k

        self.y_2 = self.y_1
        self.y_1 = y_k

        return y_k

    def resetar(self):
        """Zera o histórico do filtro para reiniciar uma simulação."""
        self.x_1 = 0.0
        self.x_2 = 0.0
        self.y_1 = 0.0
        self.y_2 = 0.0


# --- Exemplo de Uso na Simulação do MMC ---
if __name__ == "__main__":
    # Se precisar alterar B ou Ts globalmente antes de instanciar:
    FiltroPassaBanda120Hz.B = 150.8
    FiltroPassaBanda120Hz.Ts = 1e-4

    # Instancia um filtro independente para cada fase do MMC
    filtro_fase_a = FiltroPassaBanda120Hz()
    filtro_fase_b = FiltroPassaBanda120Hz()
    filtro_fase_c = FiltroPassaBanda120Hz()

    # Simulação de 500 passos de tempo (50 ms)
    for k in range(500):
        t = k * FiltroPassaBanda120Hz.Ts

        # Sinal sintético na Fase A: 50A CC + 10A em 60Hz + 15A em 120Hz (2º harmônico)
        i_circ_a = (
            50.0
            + 10.0 * math.sin(2 * math.pi * 60 * t)
            + 15.0 * math.sin(2 * math.pi * 120 * t)
        )

        # Avança o filtro de k para k+1
        i_2h_a = filtro_fase_a.atualizar(i_circ_a)

        # Exibe os valores no final da simulação (regime permanente)
        if k >= 495:
            referencia_real = 15.0 * math.sin(2 * math.pi * 120 * t)
            print(
                f"Passo {k} | Extraído: {i_2h_a:6.2f} A | Real 120Hz: {referencia_real:6.2f} A"
            )
