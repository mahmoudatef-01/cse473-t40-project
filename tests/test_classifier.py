import os
import tempfile
import torch
from src.classifier import DownstreamClassifier
from src.vae import ConvVAE, seed_everything


def test_downstream_classifier_regimes():
    seed_everything(42)
    x = torch.rand(6, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)

    # 1. Pretrained encoder weight loading round-trip
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = os.path.join(tmp, "dummy_vae.pt")
        vae = ConvVAE(latent_dim=128)
        torch.save({"model_state_dict": vae.state_dict(), "config": {"latent_dim": 128}}, ckpt_path)

        frozen_model = DownstreamClassifier(latent_dim=128, num_classes=10, freeze_encoder=True)
        frozen_model.load_pretrained_encoder(ckpt_path, torch.device("cpu"))
        for p1, p2 in zip(vae.encoder_conv.parameters(), frozen_model.encoder_conv.parameters()):
            assert torch.equal(p1, p2), "Loaded encoder weights must match saved VAE checkpoint"

    # 2. Frozen encoder regime: encoder weights & BatchNorm must stay frozen
    frozen_model.train()
    assert not frozen_model.encoder_conv.training, "Frozen encoder must keep BatchNorm in eval mode"
    assert not frozen_model.fc_mu.training, "Frozen fc_mu must stay in eval mode"

    logits = frozen_model(x)
    assert logits.shape == (6, 10)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()

    for p in frozen_model.encoder_conv.parameters():
        assert p.grad is None, "Frozen encoder conv weights must not accumulate gradients"
    for p in frozen_model.fc_mu.parameters():
        assert p.grad is None, "Frozen fc_mu weights must not accumulate gradients"
    for p in frozen_model.head.parameters():
        assert p.grad is not None, "Classifier head must receive gradients"

    # 3. Fine-tuned / Scratch regime: both encoder and head receive gradients
    ft_model = DownstreamClassifier(latent_dim=128, num_classes=10, freeze_encoder=False)
    ft_model.train()
    loss_ft = torch.nn.functional.cross_entropy(ft_model(x), y)
    loss_ft.backward()
    assert any(p.grad is not None for p in ft_model.encoder_conv.parameters())


if __name__ == "__main__":
    test_downstream_classifier_regimes()
    print("ALL CLASSIFIER UNIT TESTS PASSED!")