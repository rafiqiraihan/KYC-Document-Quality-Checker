
import pytest

from app.model_loader import ModelLoader


@pytest.fixture
def model_loader():
    """
    Fixture to provide preloaded models.
    """
    return ModelLoader()


def test_model_loaded(model_loader):
    assert model_loader.model is not None
    assert model_loader.model.training is False


def test_class_mapping(model_loader):
    expected_classes = {"blur", "glare", "good", "low_light"}

    actual_classes = set(model_loader.class_to_idx.keys())

    assert actual_classes == expected_classes


def test_prediction_output(model_loader):
    import torch

    dummy_input = torch.randn(1, 3, 224, 224)

    result = model_loader.predict(dummy_input)

    assert "predicted_class" in result
    assert "confidence" in result

    assert result["predicted_class"] in model_loader.class_to_idx
    assert 0.0 <= result["confidence"] <= 1.0


def test_invalid_input(model_loader):
    import torch

    invalid_input = torch.randn(3, 224, 224)

    with pytest.raises(ValueError):
        model_loader.predict(invalid_input)