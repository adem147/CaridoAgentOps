import numpy as np

from models.transformer_cnn import AudioTransformerCNN


def test_transformer_cnn_trains_with_minibatches_and_predicts_odd_feature_count():
    rng = np.random.default_rng(42)
    features = rng.normal(size=(18, 21)).astype(np.float32)
    labels = np.array([0] * 12 + [1] * 6, dtype=np.int64)
    model = AudioTransformerCNN(
        input_dim=21,
        epochs=1,
        batch_size=5,
    )

    model.train(features, labels)
    predictions = model.predict(features[:4])

    assert predictions.shape == (4,)
    assert set(predictions.tolist()) <= {0, 1}
