"""Lightning module that extracts the latents of a model."""

import lightning as l


class LatentExtractor(l.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model

        # inference-only
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        """
        Inference step: returns hidden latents.
        Lightning handles no_grad + device placement.
        """
        x = self.model(batch)
        return x.detach().cpu()


def main() -> None:
    """Placeholder entry point."""
    return


if __name__ == '__main__':
    main()
