"""Demostración local de pronóstico por ventanas para Series de tiempo."""

import numpy as np
import streamlit as st
import torch
from torch import nn

WINDOW = 1000
HORIZON = 200
BLOCK = 25
ROLLOUT_STEPS = 5
EPOCHS = 30
SEED = 42

SIGNALS = ("Coseno", "Demanda eléctrica simulada")
RECURRENT_LAYERS = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
MODEL_NAMES = ("DNN", *RECURRENT_LAYERS)


class RecurrentForecast(nn.Module):
    """Procesa bloques consecutivos y proyecta el último estado al horizonte."""

    def __init__(self, recurrent_layer):
        super().__init__()
        self.recurrent = recurrent_layer(BLOCK, 24, batch_first=True)
        self.output = nn.Linear(24, HORIZON)

    def forward(self, windows):
        sequence = windows.reshape(-1, WINDOW // BLOCK, BLOCK)
        states, _ = self.recurrent(sequence)
        return self.output(states[:, -1])


def generate_signal(name):
    sample = np.arange(16000)
    daily_cycle = np.cos(2 * np.pi * sample / 850)
    if name == "Coseno":
        return daily_cycle.astype(np.float32)

    rng = np.random.default_rng(SEED)
    slower_cycle = np.sin(2 * np.pi * sample / 3900)
    peaks = np.maximum(daily_cycle, 0) ** 2
    demand = 55 + 8 * daily_cycle + 12 * peaks + 3 * slower_cycle
    return (demand + rng.normal(0, 0.8, len(sample))).astype(np.float32)


def make_windows(segment):
    """Forma pares pasado-futuro íntegramente dentro de un tramo."""
    windows = np.lib.stride_tricks.sliding_window_view(segment, WINDOW + HORIZON)
    windows = windows[::HORIZON]
    return (
        torch.from_numpy(windows[:, :WINDOW].copy()),
        torch.from_numpy(windows[:, WINDOW:].copy()),
    )


@st.cache_data(show_spinner=False, max_entries=len(SIGNALS))
def compare_forecasters(signal_name):
    signal = generate_signal(signal_name)
    split = int(0.8 * len(signal))
    train, test = signal[:split], signal[split:]
    center, scale = float(train.mean()), float(train.std())
    x_train, y_train = make_windows((train - center) / scale)
    x_test, y_test = make_windows((test - center) / scale)

    rollout_size = ROLLOUT_STEPS * HORIZON
    rollout_start = len(test) - WINDOW - rollout_size
    rollout_data = (test[rollout_start:] - center) / scale
    rollout_context = torch.from_numpy(rollout_data[:WINDOW].copy()).reshape(1, -1)
    rollout_actual = test[-rollout_size:]
    direct, recursive, errors = {}, {}, []

    for name in MODEL_NAMES:
        initializer = torch.Generator().manual_seed(SEED)
        shuffle = torch.Generator().manual_seed(SEED)
        if name == "DNN":
            model = nn.Sequential(nn.Linear(WINDOW, 48), nn.ReLU(), nn.Linear(48, HORIZON))
        else:
            model = RecurrentForecast(RECURRENT_LAYERS[name])
        for parameter in model.parameters():
            nn.init.uniform_(parameter, -0.1, 0.1, generator=initializer)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
        loss_function = nn.MSELoss()
        for _ in range(EPOCHS):
            batches = torch.randperm(len(x_train), generator=shuffle).split(16)
            for batch in batches:
                optimizer.zero_grad()
                loss = loss_function(model(x_train[batch]), y_train[batch])
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.inference_mode():
            predictions = model(x_test)
            test_mae = (predictions - y_test).abs().mean().item() * scale
            direct[name] = predictions[0].numpy() * scale + center

            window = rollout_context
            blocks = []
            for _ in range(ROLLOUT_STEPS):
                forecast = model(window)
                blocks.append(forecast[0].numpy() * scale + center)
                window = torch.cat((window[:, HORIZON:], forecast), dim=1)
            recursive[name] = np.concatenate(blocks)
            recursive_mae = float(np.abs(recursive[name] - rollout_actual).mean())

        errors.append({
            "Modelo": name,
            "Error directo": test_mae,
            "Error acumulativo": recursive_mae,
        })

    return {
        "errors": errors,
        "split": split,
        "train_windows": len(x_train),
        "test_windows": len(x_test),
        "direct_start": split,
        "direct_actual": test[:WINDOW + HORIZON],
        "direct": direct,
        "recursive_start": split + rollout_start,
        "recursive_actual": test[rollout_start:],
        "recursive": recursive,
    }


def render_forecast_chart(start, actual, forecasts, units, alt):
    chart = {
        "Muestra": np.arange(start, start + len(actual)),
        "Señal real": actual,
        **{
            name: np.concatenate((np.full(WINDOW - 1, np.nan), actual[WINDOW - 1:WINDOW], forecast))
            for name, forecast in forecasts.items()
        },
    }
    st.line_chart(
        chart, x="Muestra", y=["Señal real", *MODEL_NAMES], y_label=units, alt=alt
    )


def render_timeseries_tab():
    st.header("Series de tiempo")
    st.write(
        "Una ventana contiene las últimas 1.000 muestras de una señal. "
        "Los modelos miran esa ventana y pronostican las 200 muestras siguientes."
    )
    with st.form("timeseries_experiment"):
        signal = st.selectbox("Señal de ejemplo", SIGNALS)
        submitted = st.form_submit_button("Comparar los cuatro modelos")
    if submitted:
        with st.spinner(f"Entrenando y evaluando los modelos con {signal.lower()}…"):
            result = compare_forecasters(signal)
        st.session_state["timeseries_result"] = (signal, result)

    if "timeseries_result" not in st.session_state:
        return
    signal, result = st.session_state["timeseries_result"]
    units = "Amplitud" if signal == "Coseno" else "Demanda (kW simulados)"
    st.subheader(signal)

    direct, recursive = st.columns(2)
    with direct:
        st.markdown("**Pronóstico directo**")
        st.caption("Parte de 1.000 muestras reales de prueba y predice las 200 siguientes.")
        render_forecast_chart(
            result["direct_start"], result["direct_actual"], result["direct"], units,
            "Señal real y pronóstico directo de los cuatro modelos.",
        )
    with recursive:
        st.markdown("**Pronóstico acumulativo**")
        st.caption("Parte de la última ventana con futuro disponible y vuelve a usar cada bloque pronosticado para avanzar.")
        render_forecast_chart(
            result["recursive_start"], result["recursive_actual"], result["recursive"], units,
            "Señal real y cinco bloques de pronóstico acumulativo de los cuatro modelos.",
        )

    st.subheader("Error en datos de prueba")
    st.caption(
        f"Menor es mejor. El error directo promedia la desviación absoluta en "
        f"{result['test_windows']} ventanas de prueba. El acumulativo mide la desviación "
        "durante los cinco bloques de la segunda gráfica."
    )
    st.table([
        {**row, "Error directo": f"{row['Error directo']:.3f}",
         "Error acumulativo": f"{row['Error acumulativo']:.3f}"}
        for row in result["errors"]
    ])
    best_direct = min(result["errors"], key=lambda row: row["Error directo"])
    best_recursive = min(result["errors"], key=lambda row: row["Error acumulativo"])
    st.write(
        f"En esta señal, **{best_direct['Modelo']}** obtuvo el menor error directo y "
        f"**{best_recursive['Modelo']}** el menor error acumulativo."
    )

    with st.expander("Cómo se hizo la comparación"):
        st.write(
            f"Las primeras {result['split']:,} muestras se reservaron para entrenar "
            f"y las siguientes para prueba. Los cuatro modelos recibieron las mismas "
            f"{result['train_windows']} ventanas de entrenamiento, el mismo horizonte "
            f"y {EPOCHS} épocas. La normalización se calculó con el tramo de entrenamiento."
        )
        st.write(
            "La DNN procesa las 1.000 muestras juntas. RNN, LSTM y GRU las procesan "
            "en secuencia como 40 grupos de 25 muestras. Todos devuelven 200 valores."
        )
