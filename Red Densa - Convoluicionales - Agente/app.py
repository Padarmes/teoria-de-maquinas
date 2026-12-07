# -*- coding: utf-8 -*-
"""
Sistema de reconocimiento de dígitos MNIST: MLP + CNN
Aplicación local con Streamlit y PyTorch.

Alcance:
- Reconoce un solo dígito manuscrito (0-9).
- Dos arquitecturas independientes: red densa y convolucional.
- Validación cruzada estratificada de 5 particiones.
- Test oficial reservado para evaluación final.
- Inferencia desde pesos guardados: no reentrena al cargar cada imagen.
- Preprocesamiento de imágenes externas con corrección automática de polaridad.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from pdf_agent import render_pdf_agent_tab
from time_series import render_timeseries_tab


# =============================================================================
# 1. CONFIGURACIÓN GENERAL
# =============================================================================

st.set_page_config(
    page_title="Teoría de Máquinas",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "resultados"

DENSE_DIR = MODEL_DIR / "red_densa"
CNN_DIR = MODEL_DIR / "convolucional"
DENSE_RESULTS_DIR = RESULTS_DIR / "red_densa"
CNN_RESULTS_DIR = RESULTS_DIR / "convolucional"
COMPARISON_DIR = RESULTS_DIR / "comparacion"

for folder in (
    DATA_DIR, DENSE_DIR, CNN_DIR,
    DENSE_RESULTS_DIR, CNN_RESULTS_DIR, COMPARISON_DIR
):
    folder.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
N_SPLITS = 5
NUM_CLASSES = 10
IMAGE_SIZE = 28

MODEL_PATHS = {
    "dense": DENSE_DIR / "mejor_modelo.pth",
    "cnn": CNN_DIR / "mejor_modelo.pth",
}
METRIC_PATHS = {
    "dense": DENSE_RESULTS_DIR / "validacion_cruzada.json",
    "cnn": CNN_RESULTS_DIR / "validacion_cruzada.json",
}
TEST_LOCK_PATH = COMPARISON_DIR / "evaluacion_test_final.json"
LEGACY_DENSE_PATH = MODEL_DIR / "mejor_modelo_mnist.pth"

MODEL_LABELS = {
    "dense": "Red densa (MLP)",
    "cnn": "Red convolucional (CNN)",
}


def set_seed(seed: int = SEED) -> None:
    """Fija semillas para facilitar la reproducibilidad."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()


# =============================================================================
# 2. ARQUITECTURAS
# =============================================================================

class DenseMLP(nn.Module):
    """
    Arquitectura densa conservada del ejercicio original:
    784 -> 64 -> 1024 -> 10.
    """

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 64),
            nn.ReLU(),
            nn.Linear(64, 1024),
            nn.ReLU(),
            nn.Linear(1024, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 28, 28):
            raise ValueError(
                f"MLP espera [lote, 1, 28, 28], recibió {tuple(x.shape)}"
            )
        return self.network(x)


class ConvNet(nn.Module):
    """
    CNN propuesta a partir de la práctica:
    Conv(32, 3x3) -> ReLU -> MaxPool(2)
    Conv(64, 3x3) -> ReLU -> MaxPool(2)
    Flatten(3136) -> 10 clases.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(64 * 7 * 7, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 28, 28):
            raise ValueError(
                f"CNN espera [lote, 1, 28, 28], recibió {tuple(x.shape)}"
            )
        x = self.pool(self.relu(self.conv1(x)))   # 1x28x28 -> 32x14x14
        x = self.pool(self.relu(self.conv2(x)))   # 32x14x14 -> 64x7x7
        x = self.flatten(x)                       # 64*7*7 = 3136
        return self.classifier(x)


def create_model(model_key: str) -> nn.Module:
    if model_key == "dense":
        return DenseMLP()
    if model_key == "cnn":
        return ConvNet()
    raise ValueError(f"Modelo desconocido: {model_key}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 3. DATOS Y TRANSFORMACIONES
# =============================================================================

def get_train_transforms(augment: bool = True):
    """Aumentación moderada solo para los datos usados en entrenamiento."""
    operations = []
    if augment:
        operations.append(
            transforms.RandomAffine(
                degrees=10,
                translate=(0.10, 0.10),
                scale=(0.90, 1.10),
                fill=0,
            )
        )
    operations.append(transforms.ToTensor())
    return transforms.Compose(operations)


def load_mnist_datasets(download: bool = True):
    """
    Devuelve datasets separados.
    El test oficial se carga aparte y nunca entra en la validación cruzada.
    """
    train_aug = datasets.MNIST(
        root=str(DATA_DIR),
        train=True,
        download=download,
        transform=get_train_transforms(augment=True),
    )
    train_clean = datasets.MNIST(
        root=str(DATA_DIR),
        train=True,
        download=download,
        transform=get_train_transforms(augment=False),
    )
    test_clean = datasets.MNIST(
        root=str(DATA_DIR),
        train=False,
        download=download,
        transform=transforms.ToTensor(),
    )
    return train_aug, train_clean, test_clean


def make_loader(dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # Compatibilidad con Windows.
        pin_memory=(DEVICE.type == "cuda"),
    )


# =============================================================================
# 4. ENTRENAMIENTO Y EVALUACIÓN
# =============================================================================

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size

    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": 100.0 * total_correct / max(total_samples, 1),
    }


def save_checkpoint(
    model_key: str,
    model: nn.Module,
    metadata: dict[str, Any],
) -> None:
    path = MODEL_PATHS[model_key]
    payload = {
        "model_key": model_key,
        "model_state_dict": model.state_dict(),
        "metadata": metadata,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    torch.save(payload, path)


def train_cross_validation(
    model_key: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    progress_callback=None,
) -> dict[str, Any]:
    """
    5-Fold estratificado sobre las 60.000 imágenes de desarrollo.
    Tras seleccionar épocas mediante validación, ajusta un modelo final
    con las 60.000 imágenes. El test oficial no se consulta aquí.
    """
    set_seed()
    start_total = time.perf_counter()
    train_aug, train_clean, _ = load_mnist_datasets(download=True)

    targets = np.asarray(train_clean.targets)
    splitter = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=SEED
    )

    fold_records: list[dict[str, Any]] = []
    epoch_records: list[dict[str, float]] = []

    for fold_number, (train_idx, valid_idx) in enumerate(
        splitter.split(np.zeros(len(targets)), targets), start=1
    ):
        model = create_model(model_key).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        train_loader = make_loader(
            Subset(train_aug, train_idx.tolist()), batch_size, True
        )
        valid_loader = make_loader(
            Subset(train_clean, valid_idx.tolist()), batch_size, False
        )

        best_fold_accuracy = -1.0
        best_fold_epoch = 1

        for epoch in range(1, epochs + 1):
            train_metrics = run_epoch(
                model, train_loader, criterion, optimizer
            )
            valid_metrics = run_epoch(model, valid_loader, criterion)

            epoch_records.append({
                "fold": fold_number,
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "valid_loss": valid_metrics["loss"],
                "valid_accuracy": valid_metrics["accuracy"],
            })

            if valid_metrics["accuracy"] > best_fold_accuracy:
                best_fold_accuracy = valid_metrics["accuracy"]
                best_fold_epoch = epoch

            if progress_callback:
                progress_callback(
                    fold_number, epoch, epochs,
                    train_metrics, valid_metrics
                )

        fold_records.append({
            "fold": fold_number,
            "best_valid_accuracy": best_fold_accuracy,
            "best_epoch": best_fold_epoch,
            "train_samples": len(train_idx),
            "valid_samples": len(valid_idx),
        })

        del model, optimizer, train_loader, valid_loader
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # Selección global del número de épocas a partir del promedio de validación.
    mean_by_epoch = []
    for epoch in range(1, epochs + 1):
        rows = [r for r in epoch_records if r["epoch"] == epoch]
        mean_by_epoch.append({
            "epoch": epoch,
            "mean_valid_accuracy": float(
                np.mean([r["valid_accuracy"] for r in rows])
            ),
            "std_valid_accuracy": float(
                np.std([r["valid_accuracy"] for r in rows], ddof=1)
            ),
            "mean_train_accuracy": float(
                np.mean([r["train_accuracy"] for r in rows])
            ),
            "mean_valid_loss": float(
                np.mean([r["valid_loss"] for r in rows])
            ),
            "mean_train_loss": float(
                np.mean([r["train_loss"] for r in rows])
            ),
        })

    best_epoch_row = max(
        mean_by_epoch, key=lambda item: item["mean_valid_accuracy"]
    )
    selected_epochs = int(best_epoch_row["epoch"])

    # Entrenamiento final con todas las 60.000 imágenes de desarrollo.
    final_start = time.perf_counter()
    final_model = create_model(model_key).to(DEVICE)
    final_optimizer = torch.optim.Adam(
        final_model.parameters(), lr=learning_rate
    )
    criterion = nn.CrossEntropyLoss()
    full_train_loader = make_loader(train_aug, batch_size, True)

    final_history = []
    for epoch in range(1, selected_epochs + 1):
        metrics = run_epoch(
            final_model, full_train_loader, criterion, final_optimizer
        )
        final_history.append({"epoch": epoch, **metrics})

    final_training_seconds = time.perf_counter() - final_start
    total_seconds = time.perf_counter() - start_total

    metadata = {
        "architecture": MODEL_LABELS[model_key],
        "selected_epochs": selected_epochs,
        "requested_epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "n_splits": N_SPLITS,
        "seed": SEED,
        "device": str(DEVICE),
        "cv_mean_best_accuracy": float(np.mean(
            [f["best_valid_accuracy"] for f in fold_records]
        )),
        "cv_std_best_accuracy": float(np.std(
            [f["best_valid_accuracy"] for f in fold_records], ddof=1
        )),
        "parameters": count_parameters(final_model),
        "final_training_seconds": final_training_seconds,
        "total_training_seconds": total_seconds,
    }
    save_checkpoint(model_key, final_model, metadata)

    result = {
        "model_key": model_key,
        "metadata": metadata,
        "folds": fold_records,
        "epochs": mean_by_epoch,
        "epoch_records": epoch_records,
        "final_history": final_history,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_evaluated": False,
    }

    with open(METRIC_PATHS[model_key], "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    return result


def evaluate_model_on_test(model_key: str, model: nn.Module) -> dict[str, Any]:
    """Evaluación final del test oficial. Llamar solo al cierre experimental."""
    _, _, test_dataset = load_mnist_datasets(download=True)
    test_loader = make_loader(test_dataset, batch_size=512, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    metrics = run_epoch(model, test_loader, criterion)

    all_predictions = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(DEVICE))
            all_predictions.extend(logits.argmax(1).cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    matrix = np.zeros((10, 10), dtype=int)
    for true_label, predicted_label in zip(all_labels, all_predictions):
        matrix[true_label, predicted_label] += 1

    return {
        "accuracy": metrics["accuracy"],
        "loss": metrics["loss"],
        "confusion_matrix": matrix.tolist(),
        "samples": len(test_dataset),
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


# =============================================================================
# 5. CARGA DE PESOS E INFERENCIA
# =============================================================================

def _read_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        if "model_state_dict" in payload:
            return payload["model_state_dict"]
        if "state_dict" in payload:
            return payload["state_dict"]
        # También permite checkpoints antiguos que contienen directamente
        # el state_dict de PyTorch.
        if payload and all(torch.is_tensor(v) for v in payload.values()):
            return payload
    raise ValueError("El archivo no contiene un state_dict compatible.")


def load_model_from_disk(model_key: str) -> tuple[nn.Module | None, str | None]:
    path = MODEL_PATHS[model_key]

    # Compatibilidad opcional con el checkpoint denso de la versión anterior.
    if model_key == "dense" and not path.exists() and LEGACY_DENSE_PATH.exists():
        path = LEGACY_DENSE_PATH

    if not path.exists():
        return None, None

    try:
        payload = torch.load(path, map_location=DEVICE, weights_only=False)
        model = create_model(model_key).to(DEVICE)
        state_dict = _read_state_dict(payload)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model, str(path)
    except Exception as error:
        return None, f"Error al cargar pesos: {error}"


@st.cache_resource(show_spinner=False)
def cached_model(model_key: str, modified_time: float):
    # modified_time fuerza una recarga de caché cuando se guarda un modelo nuevo.
    return load_model_from_disk(model_key)


def get_model(model_key: str):
    path = MODEL_PATHS[model_key]
    if model_key == "dense" and not path.exists() and LEGACY_DENSE_PATH.exists():
        path = LEGACY_DENSE_PATH
    modified_time = path.stat().st_mtime if path.exists() else 0.0
    return cached_model(model_key, modified_time)


# =============================================================================
# 6. PREPROCESAMIENTO DE IMÁGENES EXTERNAS
# =============================================================================

def otsu_threshold(values: np.ndarray) -> float:
    """Calcula umbral de Otsu sobre un arreglo de intensidades."""
    values = np.asarray(values, dtype=np.uint8)
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = values.size
    if total == 0:
        return 0.0

    sum_total = np.dot(np.arange(256), hist)
    sum_background = 0.0
    weight_background = 0.0
    best_variance = -1.0
    threshold = 0.0

    for t in range(256):
        weight_background += hist[t]
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_background += t * hist[t]
        mean_background = sum_background / weight_background
        mean_foreground = (
            sum_total - sum_background
        ) / weight_foreground
        variance = (
            weight_background * weight_foreground
            * (mean_background - mean_foreground) ** 2
        )
        if variance > best_variance:
            best_variance = variance
            threshold = float(t)

    return threshold


def _border_pixels(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    thickness = max(1, min(h, w) // 20)
    top = rgb[:thickness, :, :].reshape(-1, 3)
    bottom = rgb[-thickness:, :, :].reshape(-1, 3)
    left = rgb[:, :thickness, :].reshape(-1, 3)
    right = rgb[:, -thickness:, :].reshape(-1, 3)
    return np.concatenate([top, bottom, left, right], axis=0)


def preprocess_external_image(image: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Convierte una imagen externa al dominio MNIST:
    fondo negro, trazo claro, 28x28 y valores [0,1].

    Estima el color de fondo a partir de los bordes y usa distancia RGB,
    por lo que puede manejar tinta de color sobre fondos de otro color
    siempre que exista contraste suficiente.
    """
    rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    rgb = np.asarray(rgb_image, dtype=np.uint8)

    if min(rgb.shape[0], rgb.shape[1]) < 8:
        raise ValueError("La imagen es demasiado pequeña para procesarla.")

    border = _border_pixels(rgb)
    background_color = np.median(border, axis=0)
    distance = np.sqrt(
        np.sum((rgb.astype(np.float32) - background_color) ** 2, axis=2)
    )

    max_distance = float(np.percentile(distance, 99.8))
    if max_distance < 8:
        raise ValueError(
            "No se detectó suficiente contraste entre el dígito y el fondo."
        )

    distance_u8 = np.clip(
        distance / max_distance * 255.0, 0, 255
    ).astype(np.uint8)
    threshold = otsu_threshold(distance_u8)

    # Umbral mínimo para evitar que el ruido leve se interprete como tinta.
    threshold = max(threshold, 18.0)
    mask = distance_u8 > threshold

    # Elimina componentes diminutos sin descartar los trazos principales.
    labels, number_components = ndimage.label(mask)
    if number_components == 0:
        raise ValueError(
            "No se pudo separar el dígito del fondo. Prueba con más contraste."
        )

    component_sizes = np.bincount(labels.ravel())
    component_sizes[0] = 0
    largest = int(component_sizes.max())
    min_component_size = max(3, int(largest * 0.015))
    keep = np.zeros_like(mask, dtype=bool)

    significant_components = []
    for component_id in range(1, len(component_sizes)):
        size = int(component_sizes[component_id])
        if size >= min_component_size:
            keep |= labels == component_id
            significant_components.append((component_id, size))

    if not keep.any():
        keep = labels == int(np.argmax(component_sizes))

    ys, xs = np.where(keep)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Señal de advertencia si hay varios componentes grandes y separados.
    possible_multiple = False
    if len(significant_components) >= 2:
        centers = []
        for component_id, size in significant_components:
            cy, cx = ndimage.center_of_mass(labels == component_id)
            centers.append((float(cx), float(cy), size))
        centers.sort(key=lambda item: item[0])
        bbox_width = max(1, x1 - x0)
        for left, right in zip(centers[:-1], centers[1:]):
            if (right[0] - left[0]) > 0.32 * bbox_width:
                possible_multiple = True
                break

    # Intensidad continua basada en contraste; el fondo queda en cero.
    ink = distance_u8.astype(np.float32) / 255.0
    ink *= keep.astype(np.float32)
    crop = ink[y0:y1, x0:x1]

    # Mantiene proporción: encaja el dígito en una caja de 20x20.
    crop_h, crop_w = crop.shape
    side = max(crop_h, crop_w)
    padding = max(2, int(round(side * 0.12)))
    square_side = side + 2 * padding
    square = np.zeros((square_side, square_side), dtype=np.float32)
    top = (square_side - crop_h) // 2
    left = (square_side - crop_w) // 2
    square[top:top + crop_h, left:left + crop_w] = crop

    resized = Image.fromarray(
        np.clip(square * 255, 0, 255).astype(np.uint8)
    ).resize((20, 20), Image.Resampling.LANCZOS)

    canvas = np.zeros((28, 28), dtype=np.float32)
    resized_array = np.asarray(resized, dtype=np.float32) / 255.0
    canvas[4:24, 4:24] = resized_array

    # Centrado aproximado por centro de masa.
    mass = float(canvas.sum())
    if mass > 0:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_y = int(round(13.5 - cy))
        shift_x = int(round(13.5 - cx))
        canvas = ndimage.shift(
            canvas, shift=(shift_y, shift_x),
            order=1, mode="constant", cval=0.0
        )

    canvas = np.clip(canvas, 0.0, 1.0).astype(np.float32)
    info = {
        "background_rgb_estimated": [
            int(round(v)) for v in background_color
        ],
        "threshold": float(threshold),
        "components": len(significant_components),
        "possible_multiple_digits": possible_multiple,
        "original_size": [int(rgb.shape[1]), int(rgb.shape[0])],
        "processed_size": [28, 28],
    }
    return canvas, info


def predict_with_model(
    model: nn.Module,
    processed_image: np.ndarray,
) -> tuple[int, float, np.ndarray]:
    tensor = torch.from_numpy(processed_image).float()
    tensor = tensor.unsqueeze(0).unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit] * 100.0)
    return predicted_digit, confidence, probabilities


def get_cnn_visuals(model: ConvNet, processed_image: np.ndarray):
    """Devuelve mapas de características de las dos capas convolucionales."""
    tensor = torch.from_numpy(processed_image).float()[None, None].to(DEVICE)
    with torch.inference_mode():
        first = model.conv1(tensor)
        second = model.conv2(model.pool(model.relu(first)))
    return {"conv1": first.cpu(), "conv2": second.cpu()}


# =============================================================================
# 7. UTILIDADES DE INTERFAZ
# =============================================================================

def model_is_available(model_key: str) -> bool:
    model, error = get_model(model_key)
    return model is not None


def load_json(path: Path):
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


def show_model_status(model_key: str):
    model, error = get_model(model_key)
    if model is not None:
        st.success(f"Modelo disponible: {MODEL_LABELS[model_key]}")
        return model
    if error:
        st.error(error)
    else:
        st.warning(
            "Todavía no hay pesos guardados para este modelo. "
            "Ejecuta su entrenamiento una vez antes de usar el reconocimiento."
        )
    return None


def show_prediction_panel(model_key: str, uploaded_file, show_features=False):
    model, error = get_model(model_key)
    if model is None:
        if error:
            st.error(error)
        else:
            st.info(
                "Primero debes entrenar y guardar este modelo. "
                "Después podrás reconocer imágenes sin repetir el entrenamiento."
            )
        return

    try:
        image = Image.open(uploaded_file)
        processed, info = preprocess_external_image(image)
        prediction, confidence, probabilities = predict_with_model(
            model, processed
        )

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Imagen original", use_container_width=True)
        with col2:
            st.image(
                processed,
                caption="Entrada procesada: 28 × 28, fondo negro y trazo claro",
                clamp=True,
                use_container_width=True,
            )

        if info["possible_multiple_digits"]:
            st.warning(
                "Se detectaron varios componentes separados. "
                "Verifica que la imagen contenga un solo dígito."
            )

        st.markdown("### Resultado de la predicción")
        result_col, confidence_col = st.columns(2)
        result_col.metric("Dígito reconocido", str(prediction))
        confidence_col.metric("Confianza estimada", f"{confidence:.2f}%")
        st.caption(
            "La confianza es la probabilidad estimada por la red; "
            "no garantiza que la predicción sea correcta."
        )

        st.markdown("### Probabilidades por clase")
        probability_rows = [
            {"Dígito": str(i), "Probabilidad (%)": round(
                float(probabilities[i] * 100), 3
            )}
            for i in range(10)
        ]
        st.bar_chart(
            {
                "Dígito": [row["Dígito"] for row in probability_rows],
                "Probabilidad (%)": [
                    row["Probabilidad (%)"] for row in probability_rows
                ],
            },
            x="Dígito",
            y="Probabilidad (%)",
        )
        st.dataframe(probability_rows, use_container_width=True, hide_index=True)

        with st.expander("Detalles del preprocesamiento"):
            st.json(info)

        if show_features and model_key == "cnn" and isinstance(model, ConvNet):
            st.markdown("### Mapas de características CNN")
            render_cnn_feature_grid(model, processed)

    except Exception as error:
        st.error(f"No se pudo procesar la imagen: {error}")


def render_training_section(model_key: str):
    st.subheader(f"Entrenamiento: {MODEL_LABELS[model_key]}")
    st.write(
        "El entrenamiento ejecuta cinco particiones estratificadas, "
        "selecciona las épocas usando validación y finalmente ajusta "
        "un modelo con las 60.000 imágenes de desarrollo."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        epochs = st.number_input(
            "Épocas máximas por partición",
            min_value=1, max_value=20, value=3, step=1,
            key=f"{model_key}_epochs",
        )
    with col2:
        batch_size = st.selectbox(
            "Batch size",
            options=[64, 128, 256],
            index=1,
            key=f"{model_key}_batch",
        )
    with col3:
        learning_rate = st.selectbox(
            "Learning rate",
            options=[0.0001, 0.0005, 0.001],
            index=2,
            format_func=lambda x: f"{x:g}",
            key=f"{model_key}_lr",
        )

    st.caption(
        "Para una comparación más justa, utiliza los mismos hiperparámetros "
        "en ambas arquitecturas. El entrenamiento puede tardar varios minutos "
        "en CPU."
    )

    if st.button(
        f"Iniciar entrenamiento de {MODEL_LABELS[model_key]}",
        type="primary",
        use_container_width=True,
        key=f"train_{model_key}",
    ):
        progress = st.progress(0)
        status = st.empty()
        live_metrics = st.empty()

        total_steps = int(epochs) * N_SPLITS

        def update_progress(fold, epoch, max_epochs, train_metrics, valid_metrics):
            completed = (fold - 1) * max_epochs + epoch
            progress.progress(min(completed / total_steps, 1.0))
            status.info(
                f"Partición {fold}/{N_SPLITS} · Época {epoch}/{max_epochs}"
            )
            live_metrics.write({
                "Train accuracy": f"{train_metrics['accuracy']:.2f}%",
                "Valid accuracy": f"{valid_metrics['accuracy']:.2f}%",
                "Train loss": round(train_metrics["loss"], 4),
                "Valid loss": round(valid_metrics["loss"], 4),
            })

        try:
            with st.spinner(
                "Entrenando y validando. No cierres esta pestaña..."
            ):
                result = train_cross_validation(
                    model_key=model_key,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    learning_rate=float(learning_rate),
                    progress_callback=update_progress,
                )
            progress.progress(1.0)
            status.success("Entrenamiento finalizado y pesos guardados.")
            st.cache_resource.clear()
            st.rerun()
        except Exception as error:
            st.error(f"Error durante el entrenamiento: {error}")

    result = load_json(METRIC_PATHS[model_key])
    if result:
        st.markdown("#### Último entrenamiento guardado")
        metadata = result["metadata"]
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Accuracy media de validación",
            f"{metadata['cv_mean_best_accuracy']:.2f}%"
        )
        c2.metric(
            "Desviación estándar",
            f"{metadata['cv_std_best_accuracy']:.2f} pp"
        )
        c3.metric(
            "Tiempo total",
            f"{metadata['total_training_seconds'] / 60:.1f} min"
        )

        st.markdown("#### Resultados por partición")
        st.dataframe(result["folds"], use_container_width=True, hide_index=True)

        st.markdown("#### Curvas medias por época")
        accuracy_chart = [
            {
                "Época": row["epoch"],
                "Train accuracy (%)": row["mean_train_accuracy"],
                "Valid accuracy (%)": row["mean_valid_accuracy"],
            }
            for row in result["epochs"]
        ]
        loss_chart = [
            {
                "Época": row["epoch"],
                "Train loss": row["mean_train_loss"],
                "Valid loss": row["mean_valid_loss"],
            }
            for row in result["epochs"]
        ]
        st.line_chart(
            accuracy_chart,
            x="Época",
            y=["Train accuracy (%)", "Valid accuracy (%)"],
        )
        st.line_chart(
            loss_chart,
            x="Época",
            y=["Train loss", "Valid loss"],
        )


def show_general_prediction(uploaded_file, selected_model: str):
    """Reconoce una imagen con MLP, CNN o ambos usando pesos ya guardados."""
    try:
        image = Image.open(uploaded_file)
        processed, info = preprocess_external_image(image)

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Imagen original", use_container_width=True)
        with col2:
            st.image(
                processed,
                caption="Entrada procesada: 28 × 28, fondo negro y trazo claro",
                clamp=True,
                use_container_width=True,
            )

        if info["possible_multiple_digits"]:
            st.warning(
                "Se detectaron varios componentes separados. "
                "Verifica que la imagen contenga un solo dígito."
            )

        model_keys = ("dense", "cnn") if selected_model == "both" else (selected_model,)
        st.markdown("### Resultados del reconocimiento")
        result_columns = st.columns(len(model_keys))

        for column, model_key in zip(result_columns, model_keys):
            model, error = get_model(model_key)
            with column:
                st.markdown(f"**{MODEL_LABELS[model_key]}**")
                if model is None:
                    st.warning(
                        error or "No hay pesos guardados. Entrena este modelo "
                        "primero en su pestaña correspondiente."
                    )
                    continue

                prediction, confidence, probabilities = predict_with_model(
                    model, processed
                )
                st.metric("Dígito reconocido", str(prediction))
                st.metric("Confianza estimada", f"{confidence:.2f}%")
                st.caption(
                    "La confianza es la probabilidad estimada por la red; "
                    "no garantiza que la predicción sea correcta."
                )

                probability_rows = [
                    {
                        "Dígito": str(i),
                        "Probabilidad (%)": round(
                            float(probabilities[i] * 100), 3
                        ),
                    }
                    for i in range(10)
                ]
                st.bar_chart(
                    {
                        "Dígito": [row["Dígito"] for row in probability_rows],
                        "Probabilidad (%)": [
                            row["Probabilidad (%)"] for row in probability_rows
                        ],
                    },
                    x="Dígito",
                    y="Probabilidad (%)",
                )

                if model_key == "cnn" and isinstance(model, ConvNet):
                    with st.expander("Ver mapas de características CNN"):
                        render_cnn_feature_grid(model, processed)

        with st.expander("Detalles del preprocesamiento"):
            st.json(info)

    except Exception as error:
        st.error(f"No se pudo procesar la imagen: {error}")


def render_cnn_feature_grid(model: ConvNet, processed: np.ndarray, count: int = 5):
    features = get_cnn_visuals(model, processed)
    for layer_number, layer in enumerate((model.conv1, model.conv2), start=1):
        maps = features[f"conv{layer_number}"][0]
        weights = layer.weight.detach().cpu()
        visible = min(count, len(weights))
        st.subheader(f"Convolución {layer_number}")
        st.caption(f"{len(weights)} filtros · Mapas de {maps.shape[-2]} × {maps.shape[-1]} píxeles")
        st.markdown("**Filtros aprendidos**")
        cols = st.columns(visible)
        for index, col in enumerate(cols):
            kernels = weights[index]
            channel = int(kernels.square().sum(dim=(1, 2)).argmax())
            kernel = kernels[channel].numpy()
            magnitude = float(np.abs(kernel).max())
            display = 0.5 + 0.5 * kernel / magnitude if magnitude else np.full_like(kernel, 0.5)
            label = f"Filtro {index + 1}"
            if len(kernels) > 1:
                label += f" · Canal {channel + 1}"
            pixels = np.repeat(np.repeat(display, 24, axis=0), 24, axis=1)
            col.image(pixels, caption=label, alt=label, width="stretch", clamp=True)

        st.markdown("**Mapas de características**")
        cols = st.columns(visible)
        for index, col in enumerate(cols):
            feature = maps[index].clamp(min=0).numpy()
            maximum = float(feature.max())
            display = feature / maximum if maximum else feature
            label = f"Mapa {index + 1}"
            col.image(display, caption=label, alt=label, width="stretch", clamp=True)


def render_cnn_explorer():
    st.header("Filtros y mapas de la CNN")
    st.write(
        "Los filtros son los pesos aprendidos. Cada mapa muestra dónde se activa "
        "el filtro del mismo número con el dígito seleccionado."
    )
    model, error = get_model("cnn")
    if model is None:
        st.warning(f"Para explorar la CNN, primero guarda sus pesos. {error or ''}".strip())
        return

    upload = st.file_uploader(
        "Prueba con tu propia imagen (opcional)", type=["png", "jpg", "jpeg"],
        key="cnn_explorer_upload",
    )
    if upload is None:
        sample = Image.new("L", (28, 28))
        ImageDraw.Draw(sample).line([(6, 5), (21, 5), (12, 23)], fill=255, width=3)
        processed = np.asarray(sample, dtype=np.float32) / 255
        caption = "Dígito de ejemplo (7)"
    else:
        try:
            with Image.open(upload) as image:
                processed, _ = preprocess_external_image(image)
        except (OSError, ValueError) as exc:
            st.error(f"No se pudo abrir o procesar la imagen: {exc}")
            return
        caption = "Tu imagen procesada"
    st.image(processed, caption=caption, alt=caption, width=112, clamp=True)
    count = st.selectbox("Filtros y mapas por capa", (5, 8), key="cnn_explorer_count")
    st.caption(
        "En los filtros, gris es cero, claro es positivo y oscuro es negativo. "
        "En la segunda capa cada filtro tiene 32 canales de entrada. Se muestra su "
        "canal de mayor magnitud. Los mapas muestran la activación tras ReLU, antes del pooling."
    )
    render_cnn_feature_grid(model, processed, count)


def render_model_tab(model_key: str):
    """Pestaña dedicada exclusivamente al entrenamiento y sus métricas."""
    render_training_section(model_key)
    st.divider()
    st.info(
        "Esta pestaña se utiliza únicamente para entrenar y analizar esta "
        "arquitectura. Para reconocer fotografías con los pesos guardados, "
        "utiliza la pestaña «Reconocimiento general»."
    )


# =============================================================================
# 8. PESTAÑA DE COMPARACIÓN
# =============================================================================

def render_comparison_tab():
    st.header("Comparación de arquitecturas")
    st.write(
        "La comparación utiliza los resultados de validación cruzada "
        "y, cuando se autorice la evaluación final, el mismo conjunto oficial "
        "de test para ambas redes."
    )

    dense_result = load_json(METRIC_PATHS["dense"])
    cnn_result = load_json(METRIC_PATHS["cnn"])

    if dense_result is None or cnn_result is None:
        st.warning(
            "Para comparar las dos arquitecturas, primero debes entrenar "
            "y guardar ambos modelos."
        )
    else:
        dense_meta = dense_result["metadata"]
        cnn_meta = cnn_result["metadata"]

        st.subheader("Resultados de validación cruzada")
        comparison_rows = [
            {
                "Métrica": "Accuracy media de validación (%)",
                "Red densa": round(dense_meta["cv_mean_best_accuracy"], 3),
                "CNN": round(cnn_meta["cv_mean_best_accuracy"], 3),
            },
            {
                "Métrica": "Desviación estándar (puntos porcentuales)",
                "Red densa": round(dense_meta["cv_std_best_accuracy"], 3),
                "CNN": round(cnn_meta["cv_std_best_accuracy"], 3),
            },
            {
                "Métrica": "Parámetros entrenables",
                "Red densa": dense_meta["parameters"],
                "CNN": cnn_meta["parameters"],
            },
            {
                "Métrica": "Tiempo total (segundos)",
                "Red densa": round(dense_meta["total_training_seconds"], 2),
                "CNN": round(cnn_meta["total_training_seconds"], 2),
            },
        ]
        st.dataframe(comparison_rows, use_container_width=True, hide_index=True)

        st.bar_chart(
            {
                "Modelo": ["Red densa", "CNN"],
                "Accuracy validación (%)": [
                    dense_meta["cv_mean_best_accuracy"],
                    cnn_meta["cv_mean_best_accuracy"],
                ],
            },
            x="Modelo",
            y="Accuracy validación (%)",
        )

        st.info(
            "La comparación de fotografías se realiza en «Reconocimiento general». "
            "Esta pestaña se reserva para comparar métricas y resultados experimentales."
        )

    st.divider()
    st.subheader("Evaluación final con el test oficial MNIST")
    st.warning(
        "El test oficial debe permanecer reservado hasta que ambas "
        "arquitecturas estén entrenadas y sus configuraciones estén congeladas. "
        "Esta evaluación se debe realizar al final y no utilizarse para "
        "modificar los modelos."
    )

    test_lock = load_json(TEST_LOCK_PATH)
    if test_lock:
        st.success(
            "La evaluación final del test ya fue realizada. "
            "Se conservan los resultados registrados."
        )
        final_metrics = test_lock.get("results", {})
        if "dense" in final_metrics and "cnn" in final_metrics:
            dense_test = final_metrics["dense"]
            cnn_test = final_metrics["cnn"]
            test_cols = st.columns(2)
            test_cols[0].metric(
                "Red densa · Accuracy test",
                f"{dense_test['accuracy']:.2f}%"
            )
            test_cols[1].metric(
                "CNN · Accuracy test",
                f"{cnn_test['accuracy']:.2f}%"
            )
            st.dataframe(
                [
                    {
                        "Métrica": "Accuracy test (%)",
                        "Red densa": round(dense_test["accuracy"], 3),
                        "CNN": round(cnn_test["accuracy"], 3),
                    },
                    {
                        "Métrica": "Loss test",
                        "Red densa": round(dense_test["loss"], 5),
                        "CNN": round(cnn_test["loss"], 5),
                    },
                    {
                        "Métrica": "Imágenes evaluadas",
                        "Red densa": dense_test["samples"],
                        "CNN": cnn_test["samples"],
                    },
                ],
                use_container_width=True,
                hide_index=True,
            )
            with st.expander("Matrices de confusión del test"):
                matrix_cols = st.columns(2)
                matrix_cols[0].markdown("**Red densa**")
                matrix_cols[0].dataframe(
                    dense_test["confusion_matrix"],
                    use_container_width=True,
                )
                matrix_cols[1].markdown("**CNN**")
                matrix_cols[1].dataframe(
                    cnn_test["confusion_matrix"],
                    use_container_width=True,
                )
        else:
            st.json(test_lock)
    elif dense_result is not None and cnn_result is not None:
        if st.button(
            "Evaluar ambas arquitecturas una sola vez en el test oficial",
            type="primary",
            use_container_width=True,
        ):
            try:
                final_results = {}
                for key in ("dense", "cnn"):
                    model, error = get_model(key)
                    if model is None:
                        raise RuntimeError(
                            error or f"No se pudo cargar {MODEL_LABELS[key]}"
                        )
                    with st.spinner(f"Evaluando {MODEL_LABELS[key]}..."):
                        final_results[key] = evaluate_model_on_test(key, model)

                lock_payload = {
                    "warning": (
                        "Evaluación final registrada. No usar estos resultados "
                        "para ajustar hiperparámetros."
                    ),
                    "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "results": final_results,
                }
                with open(TEST_LOCK_PATH, "w", encoding="utf-8") as file:
                    json.dump(lock_payload, file, ensure_ascii=False, indent=2)
                st.success("Evaluación final completada y registrada.")
                st.rerun()
            except Exception as error:
                st.error(f"No se pudo completar la evaluación: {error}")
    else:
        st.info("Entrena primero los dos modelos para habilitar el test final.")


def render_regression_tab():
    """Demostración reproducible de calibración con datos simulados."""
    st.header("Regresión")
    st.write(
        "Calibra un sensor de temperatura. El modelo aprende la relación entre "
        "las lecturas del sensor y las temperaturas de un termómetro de referencia."
    )

    rng = np.random.default_rng(SEED)
    readings = np.linspace(200, 800, 100)
    reference = 8 + 0.035 * readings + rng.normal(0, 0.65, readings.size)
    train, test = np.split(rng.permutation(readings.size), [80])

    model = LinearRegression().fit(readings[train, None], reference[train])
    test_predictions = model.predict(readings[test, None])
    test_mae = np.mean(np.abs(reference[test] - test_predictions))

    reading = st.slider("Lectura del sensor (unidades del sensor)", 200, 800, 500,
                        key="regression_sensor_reading")
    prediction = model.predict([[reading]])[0]

    estimate, error = st.columns(2)
    estimate.metric("Temperatura estimada", f"{prediction:.2f} °C")
    error.metric("Error absoluto medio en prueba", f"{test_mae:.2f} °C")
    st.caption(
        f"En las 20 mediciones de prueba, la estimación se desvía en promedio "
        f"{test_mae:.2f} °C de la temperatura de referencia."
    )

    endpoints = readings[[0, -1]]
    line_predictions = model.predict(endpoints[:, None])
    measurements = [
        {"lectura": float(readings[i]), "temperatura": float(reference[i]), "serie": label}
        for label, indices in (("Entrenamiento", train), ("Prueba", test))
        for i in indices
    ]
    line = [
        {"lectura": float(x), "temperatura": float(y), "serie": "Recta ajustada"}
        for x, y in zip(endpoints, line_predictions)
    ]
    selected = [{"lectura": reading, "temperatura": prediction, "serie": "Tu estimación"}]

    st.vega_lite_chart(
        {
            "layer": [
                {"data": {"values": measurements}, "mark": {"type": "point", "filled": True, "opacity": 0.65}},
                {"data": {"values": line}, "mark": {"type": "line", "strokeWidth": 3}},
                {"data": {"values": selected}, "mark": {"type": "point", "filled": True, "shape": "diamond", "size": 180}},
            ],
            "encoding": {
                "x": {"field": "lectura", "type": "quantitative", "title": "Lectura del sensor", "scale": {"zero": False}},
                "y": {"field": "temperatura", "type": "quantitative", "title": "Temperatura (°C)", "scale": {"zero": False}},
                "color": {
                    "field": "serie", "type": "nominal", "title": None,
                    "scale": {
                        "domain": ["Entrenamiento", "Prueba", "Recta ajustada", "Tu estimación"],
                        "range": ["#5680b6", "#d47927", "#287e69", "#a63878"],
                    },
                },
                "tooltip": [
                    {"field": "serie", "title": "Serie"},
                    {"field": "lectura", "title": "Lectura", "format": ".1f"},
                    {"field": "temperatura", "title": "Temperatura (°C)", "format": ".2f"},
                ],
            },
            "height": 320,
        },
        alt="Mediciones simuladas de entrenamiento y prueba, recta ajustada y estimación seleccionada.",
    )

    with st.expander("Cómo se hizo la prueba"):
        st.write(
            "Se simularon 100 mediciones con pequeñas variaciones aleatorias. El modelo "
            "ajustó una recta con 80 pares de lectura y temperatura de referencia. "
            "Las 20 mediciones restantes se usaron para calcular el error. "
            "El control cambia la lectura que quieres consultar."
        )


# =============================================================================
# 9. INTERFAZ PRINCIPAL
# =============================================================================

st.title("Teoría de Máquinas")
st.caption(
    "Laboratorio de aprendizaje automático"
)

with st.sidebar:
    st.header("Estado de MNIST")
    st.write(f"**Dispositivo:** {DEVICE}")
    st.write(f"**Clases:** 0 al 9")
    st.write(f"**Validación:** {N_SPLITS}-Fold estratificado")
    st.write(f"**Dataset:** MNIST")
    st.divider()

    for key in ("dense", "cnn"):
        model, error = get_model(key)
        if model is not None:
            st.success(f"{MODEL_LABELS[key]}: disponible")
        else:
            st.warning(f"{MODEL_LABELS[key]}: sin pesos")

    st.caption(
        "Los modelos guardados se cargan para inferencia sin volver a entrenar."
    )

tabs = st.tabs([
    "Red densa",
    "Convolucional",
    "Regresión",
    "Series de tiempo",
    "Agente",
])

with tabs[0]:
    render_model_tab("dense")

with tabs[1]:
    training, explorer, comparison, recognition, information = st.tabs(
        ["Entrenamiento", "Filtros y mapas", "Comparación", "Reconocimiento general", "Información de MNIST"]
    )
    with training:
        render_model_tab("cnn")
    with explorer:
        render_cnn_explorer()
    with comparison:
        render_comparison_tab()

with recognition:
    st.header("Reconocimiento general")
    st.write(
        "Esta es la única pestaña destinada al reconocimiento de fotografías. "
        "Selecciona la red densa, la convolucional o ambas simultáneamente. "
        "Se utilizarán los pesos guardados; no se ejecutará entrenamiento."
    )
    selected_model = st.radio(
        "Arquitectura para reconocimiento",
        options=["dense", "cnn", "both"],
        format_func=lambda key: (
            "Ambos modelos simultáneamente" if key == "both"
            else MODEL_LABELS[key]
        ),
        horizontal=True,
    )
    general_upload = st.file_uploader(
        "Arrastra o selecciona una imagen",
        type=["png", "jpg", "jpeg"],
        key="general_upload",
    )
    if general_upload is not None:
        show_general_prediction(general_upload, selected_model)

with information:
    st.header("Información del proyecto")
    st.markdown(
        """
        **Objetivo:** clasificar imágenes que contienen un único dígito
        manuscrito entre 0 y 9.

        **Conjunto de datos:** MNIST, con 60.000 imágenes de desarrollo y
        10.000 imágenes oficiales de prueba.

        **Red densa (MLP):** 784 entradas, 64 neuronas, 1024 neuronas y
        10 salidas. Activación ReLU en las capas ocultas.

        **Red convolucional (CNN):** convolución de 32 filtros, pooling,
        convolución de 64 filtros, pooling, aplanamiento y 10 salidas.

        **Entrenamiento:** Adam, CrossEntropyLoss y validación cruzada
        estratificada de cinco particiones.

        **Prevención de fuga:** las particiones de validación no actualizan
        los pesos; el test oficial se reserva para la evaluación final.

        **Preprocesamiento externo:** estimación del fondo, segmentación
        por contraste, corrección de polaridad, recorte, centrado y conversión
        a 28 × 28 píxeles.

        **Alcance:** el sistema clasifica un dígito individual. No segmenta
        ni reconoce cadenas de varios dígitos.
        """
    )

    st.subheader("Autores")
    st.markdown("- Juan José García Trujillo\n- Phillip Santiago Adarmes Aldana")

    st.subheader("Archivos generados")
    st.code(
        "models/\n"
        "  red_densa/mejor_modelo.pth\n"
        "  convolucional/mejor_modelo.pth\n"
        "resultados/\n"
        "  red_densa/validacion_cruzada.json\n"
        "  convolucional/validacion_cruzada.json\n"
        "  comparacion/evaluacion_test_final.json"
    )

with tabs[2]:
    render_regression_tab()

with tabs[3]:
    render_timeseries_tab()

with tabs[4]:
    render_pdf_agent_tab()

st.divider()
st.caption(
    "Proyecto académico de Teoría de Máquinas · Ejecución local en el equipo."
)
