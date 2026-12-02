"""Point forecasters for aligned daily sales histories."""
from functools import lru_cache, partial


def neural(history, *, name, horizon, steps):
    import pandas as pd
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS, TFT

    context = min(4 * horizon, len(next(iter(history.values()))) - horizon)
    if context < 7:
        raise ValueError(f"{name} needs at least {horizon + 7} training days")
    training = pd.DataFrame(
        ((key, day, value) for key, values in history.items()
         for day, value in enumerate(values, start=1)),
        columns=["unique_id", "ds", "y"],
    )
    model_type = {"nhits": NHITS, "tft": TFT}[name]
    model = model_type(h=horizon, input_size=context, max_steps=steps, alias=name,
                       scaler_type="robust", random_seed=42, accelerator="cpu",
                       batch_size=16, windows_batch_size=64,
                       enable_progress_bar=False, logger=False)
    runner = NeuralForecast(models=[model], freq=1)
    runner.fit(df=training)
    result = runner.predict().sort_values(["unique_id", "ds"])
    return result.groupby("unique_id")[name].apply(list).to_dict()


@lru_cache(maxsize=1)
def chronos_pipeline():
    import torch
    from chronos import BaseChronosPipeline

    return BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-tiny", device_map="cpu", torch_dtype=torch.float32
    )


def chronos(history, *, horizon):
    import torch

    ids = list(history)
    result = {}
    for start in range(0, len(ids), 32):
        batch = ids[start:start + 32]
        inputs = torch.tensor([history[key] for key in batch], dtype=torch.float32)
        quantiles, _ = chronos_pipeline().predict_quantiles(
            inputs, prediction_length=horizon, quantile_levels=[0.5]
        )
        result.update(zip(batch, quantiles[:, :, 0].tolist(), strict=True))
    return result


@lru_cache(maxsize=1)
def timesfm_pipeline():
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    return TimesFM3Evaluator(ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch",
                                         device="cpu", per_core_batch_size=8))


def timesfm(history, *, horizon):
    import numpy as np

    inputs = [np.asarray(v, dtype=np.float32) for v in history.values()]
    outputs = timesfm_pipeline().predict_batch(inputs, horizon=horizon)
    return {key: result.forecast.tolist() for key, result in zip(history, outputs, strict=True)}


def build_models(names, baseline, horizon, steps):
    available = {
        "seasonal_naive": baseline,
        "nhits": partial(neural, name="nhits", horizon=horizon, steps=steps),
        "tft": partial(neural, name="tft", horizon=horizon, steps=steps),
        "chronos": partial(chronos, horizon=horizon),
        "timesfm": partial(timesfm, horizon=horizon),
    }
    return {name: available[name] for name in names}
