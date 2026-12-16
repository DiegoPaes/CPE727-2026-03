"""Interactive Streamlit interface for the FrozenLake reinforcement-learning examples."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.figure import Figure

from dqn import DQNConfig, DQNResult, run_dqn
from q_learning import QLearningConfig, QLearningResult, run_q_learning
from rl_utils import policy_grid
from value_iteration import ValueIterationConfig, ValueIterationResult, run_value_iteration
from visualization import plot_learning_curves, plot_loss_curve, plot_policy, plot_state_values

type AlgorithmResult = ValueIterationResult | QLearningResult | DQNResult
ALGORITHMS = ("Value Iteration", "Q-Learning", "DQN")


def _run_algorithm(
    name: str,
    seed: int,
    episode_count: int,
    discount_factor: float,
    slippery: bool,
) -> AlgorithmResult:
    """Run one algorithm with settings chosen in the sidebar.

    Args:
        name: One of the labels in ``ALGORITHMS``.
        seed: Seed shared by training and evaluation.
        episode_count: Training episodes for Q-Learning or DQN.
        discount_factor: Discount applied to future rewards.
        slippery: Whether actions can drift to a neighboring direction.

    Returns:
        A typed result object for the selected algorithm.

    Raises:
        ValueError: If ``name`` does not identify a supported algorithm.
    """
    if name == "Value Iteration":
        config = ValueIterationConfig(discount_factor=discount_factor)
        return run_value_iteration(seed=seed, config=config, slippery=slippery)
    if name == "Q-Learning":
        config = QLearningConfig(episode_count=episode_count, discount_factor=discount_factor)
        return run_q_learning(seed=seed, config=config, slippery=slippery)
    if name == "DQN":
        config = DQNConfig(episode_count=episode_count, discount_factor=discount_factor)
        return run_dqn(seed=seed, config=config, slippery=slippery)
    raise ValueError(f"Unknown algorithm: {name}")


def _show_figure(figure: Figure) -> None:
    """Render and close one Matplotlib figure to keep memory bounded.

    Args:
        figure: Figure created by a function in ``visualization.py``.
    """
    try:
        st.pyplot(figure, use_container_width=True)
    finally:
        plt.close(figure)


def _render_result(name: str, result: AlgorithmResult, slippery: bool) -> None:
    """Render evaluation metrics, the learned policy, and algorithm plots.

    Args:
        name: Human-readable algorithm label.
        result: Algorithm output whose fields determine the displayed charts.
        slippery: Whether actions could drift during training and evaluation.
    """
    st.subheader(f"Resultado \u00b7 {name}")
    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "Chegou ao objetivo",
        f"{result.evaluation.success_rate:.1%}",
        help=(
            "Percentual dos epis\u00f3dios de avalia\u00e7\u00e3o em que o agente "
            "alcan\u00e7ou a chegada."
        ),
    )
    metric_columns[1].metric("Retorno m\u00e9dio", f"{result.evaluation.mean_return:.3f}")
    metric_columns[2].metric(
        "Passos m\u00e9dios por epis\u00f3dio",
        f"{result.evaluation.mean_episode_length:.1f}",
    )

    st.caption(f"Tempo de execu\u00e7\u00e3o: {result.elapsed_seconds:.2f} s")
    st.caption(f"Ambiente: {'escorregadio' if slippery else 'determin\u00edstico'}")
    if isinstance(result, ValueIterationResult) and not result.converged:
        st.warning("Value Iteration atingiu o limite de itera\u00e7\u00f5es antes de convergir.")

    policy_column, chart_column = st.columns(2, gap="large")
    with policy_column:
        st.markdown("#### Pol\u00edtica aprendida")
        _show_figure(plot_policy(result.policy))

    with chart_column:
        if isinstance(result, ValueIterationResult):
            st.markdown("#### Valores dos estados")
            _show_figure(plot_state_values(result.state_values))
        else:
            st.markdown("#### Progresso do treinamento")
            _show_figure(plot_learning_curves(result.episode_returns, result.episode_successes))
            st.caption(
                "A curva inclui a explora\u00e7\u00e3o epsilon-greedy. A taxa acima avalia "
                "a pol\u00edtica "
                "gulosa em epis\u00f3dios novos."
            )

    if isinstance(result, (DQNResult, QLearningResult)):
        st.caption(f"Epsilon final: {result.final_epsilon:.3f}")
    if isinstance(result, DQNResult):
        loss_column, _ = st.columns(2, gap="large")
        with loss_column:
            st.markdown("#### Erro de treinamento")
            _show_figure(plot_loss_curve(result.mean_losses))

    if isinstance(result, ValueIterationResult):
        st.dataframe(result.state_values.reshape(4, 4), hide_index=True, use_container_width=True)

    with st.expander("Pol\u00edtica em setas"):
        policy_rows = policy_grid(result.policy)
        st.code("\n".join(" ".join(row) for row in policy_rows))


def main() -> None:
    """Render the application and process a requested training run."""
    st.set_page_config(
        page_title="FrozenLake \u00b7 Aprendizado por Refor\u00e7o",
        page_icon="\U0001f9ca",
        layout="wide",
    )
    st.title("Aprendizado por Refor\u00e7o \u00b7 FrozenLake")
    st.write(
        "Compare planejamento com modelo, Q-Learning tabular e Deep Q-Networks "
        "no FrozenLake 4\u00d74. Ative os escorreg\u00f5es para simular "
        "transi\u00e7\u00f5es estoc\u00e1sticas."
    )

    with st.sidebar:
        st.header("Configura\u00e7\u00e3o do experimento")
        algorithm_name = st.selectbox("Algoritmo", ALGORITHMS)
        slippery = st.checkbox(
            "Movimentos escorregadios",
            value=False,
            help=(
                "Quando ativo, o agente pode deslizar para uma dire\u00e7\u00e3o vizinha. "
                "Nesse modo estoc\u00e1stico, nem a pol\u00edtica \u00f3tima vence "
                "todos os epis\u00f3dios."
            ),
        )
        if slippery:
            st.caption("Modo estoc\u00e1stico: escorreg\u00f5es tornam o sucesso menor que 100%.")
        else:
            st.caption(
                "Modo determin\u00edstico: o caminho \u00f3timo chega ao objetivo "
                "em todos os epis\u00f3dios."
            )
        seed = int(
            st.number_input(
                "Semente aleat\u00f3ria",
                min_value=0,
                max_value=2_147_483_647,
                value=7,
            )
        )
        discount_factor = st.slider(
            "Fator de desconto (\u03b3)",
            min_value=0.0,
            max_value=1.0,
            value=0.99,
            step=0.01,
        )
        if algorithm_name == "Value Iteration":
            episode_count = 1_000
            st.caption("Calcula a pol\u00edtica usando o modelo de transi\u00e7\u00e3o conhecido.")
        else:
            if algorithm_name == "Q-Learning":
                default_episode_count = 12_000
            else:
                default_episode_count = 5_000 if slippery else 1_500
            episode_count = int(
                st.number_input(
                    "Epis\u00f3dios de treinamento",
                    min_value=100,
                    max_value=20_000,
                    value=default_episode_count,
                    step=100,
                )
            )
        run_requested = st.button(
            "Executar experimento",
            type="primary",
            use_container_width=True,
        )

    if run_requested:
        try:
            with st.spinner(f"Executando {algorithm_name}\u2026"):
                result = _run_algorithm(
                    algorithm_name,
                    seed,
                    episode_count,
                    discount_factor,
                    slippery,
                )
            st.session_state["experiment_result"] = (algorithm_name, result, slippery)
        except Exception as error:  # Display configuration and runtime errors in the app.
            st.exception(error)

    saved_result = st.session_state.get("experiment_result")
    if saved_result is None:
        st.info("Escolha um algoritmo na barra lateral e clique em **Executar experimento**.")
    else:
        _render_result(*saved_result)


if __name__ == "__main__":
    main()
